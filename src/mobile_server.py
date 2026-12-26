"""
Mobile Communication Server
Handles bidirectional WebSocket communication with mobile companions for:
- Fan-out delivery of prioritized audio alerts and live scene HUD telemetry
- Receiving live mobile camera JPEG frames, gyroscope orientation, and remote control commands
"""
import asyncio
import base64
import binascii
from collections import deque
import json
import logging
import math
import threading
import time

import cv2
import numpy as np
import websockets


logger = logging.getLogger(__name__)


class MobileServer:
    def __init__(self, host='0.0.0.0', port=8765, control_callback=None):
        self.host = host
        self.port = int(port)
        self.actual_port = int(port)
        self.control_callback = control_callback
        self._lock = threading.RLock()
        self._client_queues = {}
        self.gyro_data = {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
        self.gyro_history = deque(maxlen=10)
        self.loop = None
        self.thread = None
        self._async_stop = None
        self._ready_event = threading.Event()
        self._start_error = None
        self._running = False
        self._frame_cond = threading.Condition()
        self._latest_frame = None
        self._frame_seq = 0

    def start(self, wait_timeout=3.0):
        """Start the WebSocket server in a background thread and wait until bound."""
        with self._lock:
            if self.thread is not None and self.thread.is_alive():
                return self.actual_port
            self._ready_event.clear()
            self._start_error = None
            self.thread = threading.Thread(
                target=self._run_server,
                name='AccessLens-Mobile-WS',
                daemon=True,
            )
            self.thread.start()

        self._ready_event.wait(timeout=wait_timeout)
        if self._start_error is not None:
            raise RuntimeError(f'Mobile WebSocket server failed to start: {self._start_error}')
        logger.info('Mobile WebSocket server listening on ws://%s:%s', self.host, self.actual_port)
        return self.actual_port

    def _run_server(self):
        async def serve_loop():
            self._async_stop = asyncio.Event()
            async with websockets.serve(
                self._handle_client,
                self.host,
                self.port,
                max_size=4 * 1024 * 1024,
            ) as server:
                if server.sockets:
                    self.actual_port = int(server.sockets[0].getsockname()[1])
                self._running = True
                self._ready_event.set()
                await self._async_stop.wait()

        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(serve_loop())
        except Exception as exc:
            self._start_error = exc
            self._ready_event.set()
            logger.exception('Mobile WebSocket server error')
        finally:
            self._running = False
            try:
                pending = asyncio.all_tasks(self.loop)
                for task in pending:
                    task.cancel()
                if pending:
                    self.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            try:
                self.loop.close()
            except Exception:
                pass

    def _ingest_jpeg_bytes(self, jpeg_bytes: bytes) -> bool:
        """Decode raw JPEG bytes to BGR and publish as the latest frame."""
        if not jpeg_bytes:
            return False
        buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        if buf.size == 0:
            return False
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            return False
        with self._frame_cond:
            self._latest_frame = frame
            self._frame_seq += 1
            self._frame_cond.notify_all()
        return True

    def notify_frame_waiters(self):
        """Wake any threads currently waiting in wait_for_frame()."""
        with self._frame_cond:
            self._frame_cond.notify_all()

    def wait_for_frame(self, last_seq: int, timeout: float = 1.0, stop_event: threading.Event | None = None):
        """Wait until a frame newer than last_seq arrives or timeout/stop_event triggers."""
        timeout = max(0.0, float(timeout))
        deadline = time.monotonic() + timeout
        with self._frame_cond:
            while self._frame_seq <= last_seq:
                if stop_event is not None and stop_event.is_set():
                    return self._frame_seq, None
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return self._frame_seq, None
                self._frame_cond.wait(timeout=remaining)
            if stop_event is not None and stop_event.is_set():
                return self._frame_seq, None
            frame = self._latest_frame.copy() if self._latest_frame is not None else None
            return self._frame_seq, frame

    def has_video_frame(self) -> bool:
        """Return True once at least one decoded video frame has been received."""
        with self._frame_cond:
            return self._latest_frame is not None

    async def _handle_client(self, websocket, *_args):
        client_queue: asyncio.Queue = asyncio.Queue(maxsize=16)
        with self._lock:
            self._client_queues[websocket] = client_queue
        client_addr = getattr(websocket, 'remote_address', 'unknown')
        logger.info('Mobile client connected from %s', client_addr)

        sender_task = asyncio.create_task(self._send_client_loop(websocket, client_queue))
        try:
            async for message in websocket:
                if isinstance(message, (bytes, bytearray, memoryview)):
                    if not self._ingest_jpeg_bytes(bytes(message)):
                        logger.warning('Invalid binary JPEG frame from mobile client %s', client_addr)
                    continue
                try:
                    data = json.loads(message)
                    msg_type = data.get('type') if isinstance(data, dict) else None
                    if msg_type == 'frame':
                        encoded = data.get('data')
                        if isinstance(encoded, str) and encoded:
                            if ',' in encoded and encoded.lstrip().startswith('data:'):
                                encoded = encoded.split(',', 1)[1]
                            try:
                                raw = base64.b64decode(encoded)
                            except (binascii.Error, ValueError):
                                logger.warning('Invalid base64 frame from mobile client %s', client_addr)
                                continue
                            if not self._ingest_jpeg_bytes(raw):
                                logger.warning('Invalid JPEG frame payload from mobile client %s', client_addr)
                    elif msg_type == 'gyro':
                        roll = float(data.get('roll', 0.0))
                        pitch = float(data.get('pitch', 0.0))
                        yaw = float(data.get('yaw', 0.0))
                        if all(math.isfinite(v) for v in (roll, pitch, yaw)):
                            sample = {'roll': roll, 'pitch': pitch, 'yaw': yaw}
                            with self._lock:
                                self.gyro_data = sample
                                self.gyro_history.append(sample.copy())
                    elif msg_type == 'control' and self.control_callback is not None:
                        try:
                            self.control_callback(data)
                        except Exception:
                            logger.exception('Mobile control callback failed')
                except json.JSONDecodeError:
                    logger.warning('Invalid JSON from mobile client %s', client_addr)
                except (TypeError, ValueError):
                    logger.warning('Invalid payload values from mobile client %s', client_addr)
        except websockets.exceptions.ConnectionClosed:
            logger.info('Mobile client %s disconnected', client_addr)
        finally:
            with self._lock:
                self._client_queues.pop(websocket, None)
            sender_task.cancel()
            try:
                await sender_task
            except (asyncio.CancelledError, Exception):
                pass

    async def _send_client_loop(self, websocket, client_queue: asyncio.Queue):
        try:
            while True:
                payload = await client_queue.get()
                await websocket.send(json.dumps(payload))
        except (asyncio.CancelledError, websockets.exceptions.ConnectionClosed):
            return
        except Exception as exc:
            logger.debug('Mobile client send loop ended: %s', exc)

    @staticmethod
    def _enqueue_bounded(client_queue: asyncio.Queue, payload: dict):
        if client_queue.full():
            try:
                client_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            client_queue.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    def _broadcast(self, payload: dict):
        with self._lock:
            loop = self.loop
            queues = list(self._client_queues.values())
        if loop is None or loop.is_closed() or not queues:
            return False
        for q in queues:
            try:
                loop.call_soon_threadsafe(self._enqueue_bounded, q, payload)
            except RuntimeError:
                pass
        return True

    def send_audio_command(self, text, urgency=0.0, side=None, priority=None):
        """Broadcast an audio alert command to all connected mobile companions."""
        command = {
            'type': 'audio',
            'text': str(text),
            'urgency': float(urgency),
            'side': side,
            'priority': priority,
        }
        return self._broadcast(command)

    def broadcast_scene(self, scene_summary: dict):
        """Broadcast lightweight spatial scene state to connected mobile companions."""
        if not isinstance(scene_summary, dict):
            return False
        payload = {'type': 'scene', **scene_summary}
        return self._broadcast(payload)

    def get_gyro_data(self):
        with self._lock:
            return self.gyro_data.copy()

    def get_gyro_average(self, n=5):
        with self._lock:
            if not self.gyro_history:
                return self.gyro_data.copy()
            count = min(int(n), len(self.gyro_history))
            recent = list(self.gyro_history)[-count:]
        avg = {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
        for data in recent:
            for key in avg:
                avg[key] += data[key]
        for key in avg:
            avg[key] /= max(1, count)
        return avg

    def is_connected(self):
        with self._lock:
            return len(self._client_queues) > 0

    def is_running(self):
        with self._lock:
            return bool(self._running and self.thread is not None and self.thread.is_alive())

    def status(self):
        with self._lock:
            info = {
                'running': self._running,
                'host': self.host,
                'port': self.actual_port,
                'connected_clients': len(self._client_queues),
                'gyro': self.gyro_data.copy(),
            }
        with self._frame_cond:
            info['has_video'] = self._latest_frame is not None
            info['video_frames_received'] = self._frame_seq
        return info

    def stop(self, timeout=3.0):
        loop = self.loop
        async_stop = self._async_stop
        if loop is not None and not loop.is_closed() and async_stop is not None:
            try:
                loop.call_soon_threadsafe(async_stop.set)
            except RuntimeError:
                pass
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=timeout)
        with self._lock:
            self._running = False
            self._client_queues.clear()
        self.notify_frame_waiters()
        logger.info('Mobile WebSocket server stopped')
