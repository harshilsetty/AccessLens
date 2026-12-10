from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket
import threading


class _MJPEGServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MJPEGStreamServer:
    """Lightweight in-process MJPEG HTTP server for low-latency browser video."""

    def __init__(self, host='0.0.0.0', port=0):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_jpeg = None
        self._seq = 0
        self._running = True
        self._server = _MJPEGServer((host, port), self._make_handler())
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={'poll_interval': 0.1},
            name='AccessLens-MJPEG',
            daemon=True,
        )
        self._thread.start()

    def _make_handler(self):
        parent = self

        class StreamHandler(BaseHTTPRequestHandler):
            def setup(self):
                super().setup()
                try:
                    self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

            def do_GET(self):
                if self.path.split('?')[0] != '/stream.mjpg':
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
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

    def stop(self):
        with self._cond:
            self._running = False
            self._cond.notify_all()

        def _shutdown():
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass

        threading.Thread(target=_shutdown, name='AccessLens-MJPEG-Stop', daemon=True).start()
