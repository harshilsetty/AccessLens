import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import socket
import socketserver
import threading
from urllib.parse import parse_qs, urlparse


logger = logging.getLogger(__name__)
DEFAULT_MOBILE_HTML = Path(__file__).resolve().parents[1] / 'mobile.html'
MAX_CONTROL_BODY_BYTES = 65536


class _MJPEGServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self):
        # Skip socket.getfqdn() lookup inside HTTPServer.server_bind() to avoid ~1s DNS stalls on Windows.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


class MJPEGStreamServer:
    """In-process HTTP server for MJPEG streaming, REST control, health, metrics, and mobile PWA."""

    def __init__(
        self,
        host='127.0.0.1',
        port=0,
        state_provider=None,
        health_provider=None,
        metrics_provider=None,
        control_handler=None,
        mobile_html_path=None,
        mobile_ws_port=None,
        api_token=None,
    ):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_jpeg = None
        self._seq = 0
        self._running = True
        self.host = host
        self._state_provider = state_provider
        self._health_provider = health_provider
        self._metrics_provider = metrics_provider
        self._control_handler = control_handler
        self._mobile_html_path = Path(mobile_html_path) if mobile_html_path else DEFAULT_MOBILE_HTML
        self._mobile_ws_port = mobile_ws_port
        self._api_token = api_token
        self._server = _MJPEGServer((host, int(port)), self._make_handler())
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={'poll_interval': 0.1},
            name='AccessLens-HTTP',
            daemon=True,
        )
        self._thread.start()

    def set_mobile_ws_port(self, port):
        with self._lock:
            self._mobile_ws_port = int(port) if port is not None else None

    def _make_handler(self):
        parent = self

        class StreamHandler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def setup(self):
                super().setup()
                try:
                    self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

            def _send_cors_headers(self):
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
                self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')

            def _send_json(self, code, payload):
                body = json.dumps(payload, default=str).encode('utf-8')
                self.send_response(code)
                self._send_cors_headers()
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_text(self, code, text, content_type='text/plain; charset=utf-8'):
                body = text.encode('utf-8')
                self.send_response(code)
                self._send_cors_headers()
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self):
                self.send_response(204)
                self._send_cors_headers()
                self.send_header('Content-Length', '0')
                self.end_headers()

            def do_GET(self):
                parsed = urlparse(self.path)
                route = parsed.path
                query = parse_qs(parsed.query)

                if route == '/stream.mjpg':
                    self._handle_mjpeg()
                elif route == '/snapshot.jpg':
                    self._handle_snapshot()
                elif route == '/health':
                    self._handle_health()
                elif route == '/metrics':
                    self._handle_metrics(query)
                elif route == '/api/state':
                    self._handle_state()
                elif route in ('/', '/mobile', '/mobile.html'):
                    self._handle_mobile_html()
                else:
                    self._send_json(404, {'error': 'Not found'})

            def do_POST(self):
                parsed = urlparse(self.path)
                if parsed.path != '/api/control':
                    self._send_json(404, {'error': 'Not found'})
                    return
                self._handle_control()

            def _handle_mjpeg(self):
                self.close_connection = True
                self.send_response(200)
                self._send_cors_headers()
                self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
                self.send_header('Pragma', 'no-cache')
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        with parent._cond:
                            while parent._running and (parent._latest_jpeg is None or parent._seq == last_seq):
                                parent._cond.wait(timeout=0.5)
                            if not parent._running:
                                break
                            jpeg = parent._latest_jpeg
                            last_seq = parent._seq
                        header = (
                            b'--frame\r\n'
                            b'Content-Type: image/jpeg\r\n'
                            + f'Content-Length: {len(jpeg)}\r\n\r\n'.encode('ascii')
                        )
                        self.wfile.write(header + jpeg + b'\r\n')
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return

            def _handle_snapshot(self):
                with parent._lock:
                    jpeg = parent._latest_jpeg
                if jpeg is None:
                    self._send_json(503, {'error': 'No frame available yet'})
                    return
                self.send_response(200)
                self._send_cors_headers()
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)

            def _handle_health(self):
                if parent._health_provider is not None:
                    payload = dict(parent._health_provider())
                else:
                    with parent._lock:
                        payload = {
                            'status': 'ok' if parent._running else 'stopped',
                            'has_frame': parent._latest_jpeg is not None,
                            'seq': parent._seq,
                        }
                is_error = payload.get('status') == 'error' or payload.get('state') == 'error'
                self._send_json(503 if is_error else 200, payload)

            def _handle_metrics(self, query):
                fmt = (query.get('format') or ['prometheus'])[0].lower()
                if parent._metrics_provider is not None:
                    if fmt == 'json':
                        data = parent._metrics_provider(fmt='json')
                        self._send_json(200, data)
                        return
                    text = parent._metrics_provider(fmt='prometheus')
                    self._send_text(200, text, content_type='text/plain; version=0.0.4; charset=utf-8')
                    return

                with parent._lock:
                    seq = parent._seq
                if fmt == 'json':
                    self._send_json(200, {'frames_published': seq})
                else:
                    text = (
                        '# HELP accesslens_mjpeg_frames_published_total Frames published to MJPEG server.\n'
                        '# TYPE accesslens_mjpeg_frames_published_total counter\n'
                        f'accesslens_mjpeg_frames_published_total {seq}\n'
                    )
                    self._send_text(200, text, content_type='text/plain; version=0.0.4; charset=utf-8')

            def _handle_state(self):
                if parent._state_provider is None:
                    with parent._lock:
                        self._send_json(200, {'running': parent._running, 'seq': parent._seq})
                    return
                state = dict(parent._state_provider())
                state.pop('frame', None)
                self._send_json(200, state)

            def _handle_control(self):
                if parent._api_token:
                    auth_header = self.headers.get('Authorization', '')
                    expected = f'Bearer {parent._api_token}'
                    if not hmac.compare_digest(auth_header.encode('utf-8'), expected.encode('utf-8')):
                        self._send_json(401, {'error': 'Unauthorized'})
                        return

                if parent._control_handler is None:
                    self._send_json(501, {'error': 'Control endpoint not configured'})
                    return

                try:
                    content_length = int(self.headers.get('Content-Length', '0'))
                except ValueError:
                    self._send_json(400, {'error': 'Invalid Content-Length'})
                    return
                if content_length <= 0 or content_length > MAX_CONTROL_BODY_BYTES:
                    status = 413 if content_length > MAX_CONTROL_BODY_BYTES else 400
                    self._send_json(status, {'error': 'Request body missing or too large'})
                    return

                raw = self.rfile.read(content_length)
                try:
                    payload = json.loads(raw.decode('utf-8'))
                except Exception:
                    self._send_json(400, {'error': 'Invalid JSON payload'})
                    return
                if not isinstance(payload, dict):
                    self._send_json(400, {'error': 'Control payload must be a JSON object'})
                    return

                try:
                    result = parent._control_handler(payload)
                    self._send_json(200, result if isinstance(result, dict) else {'ok': True, 'result': result})
                except (ValueError, KeyError, TypeError) as exc:
                    self._send_json(400, {'error': str(exc)})
                except Exception as exc:
                    logger.exception('API control handler failed')
                    self._send_json(500, {'error': str(exc)})

            def _handle_mobile_html(self):
                html_path = parent._mobile_html_path
                if not html_path.is_file():
                    self._send_json(404, {'error': 'Mobile companion page not found'})
                    return
                html = html_path.read_text(encoding='utf-8')
                with parent._lock:
                    ws_port = parent._mobile_ws_port
                config_obj = {
                    'wsPort': ws_port if ws_port is not None else 8765,
                    'streamUrl': '/stream.mjpg',
                    'snapshotUrl': '/snapshot.jpg',
                    'stateUrl': '/api/state',
                    'controlUrl': '/api/control',
                }
                inject = f'<script>window.ACCESSLENS_CONFIG = {json.dumps(config_obj)};</script>'
                if '</head>' in html:
                    html = html.replace('</head>', f'    {inject}\n</head>', 1)
                else:
                    html = inject + '\n' + html
                self._send_text(200, html, content_type='text/html; charset=utf-8')

            def log_message(self, format, *args):
                return

        return StreamHandler

    def publish(self, jpeg_bytes):
        if not jpeg_bytes:
            return
        with self._cond:
            self._latest_jpeg = jpeg_bytes
            self._seq += 1
            self._cond.notify_all()

    def stop(self, timeout=2.0):
        with self._cond:
            self._running = False
            self._cond.notify_all()
        try:
            self._server.shutdown()
        except Exception:
            pass
        try:
            self._server.server_close()
        except Exception:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
