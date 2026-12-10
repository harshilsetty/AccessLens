import json
import logging
import queue
import subprocess
import sys
import threading


logger = logging.getLogger(__name__)


class TTSWorker:
    """Bounded, priority-ordered speech queue isolated from video inference."""

    def __init__(self, max_queue_size=8, synthesizer=None):
        if max_queue_size < 1:
            raise ValueError('max_queue_size must be positive')
        self.q = queue.PriorityQueue(maxsize=max_queue_size)
        self.use_powershell = sys.platform == 'win32'
        self._synthesizer = synthesizer
        self._engine = None
        self._base_rate = None
        self._lock = threading.RLock()
        self._sequence = 0
        self._running = True
        self._muted = False
        self._active_process = None
        self._cancel_current = False
        self._state = 'starting'
        self._error = None
        self._last_spoken = None
        self._last_spoken_priority = None
        self.dropped_count = 0
        self.thread = threading.Thread(
            target=self._run,
            name='AccessLens-TTS',
            daemon=True,
        )
        self.thread.start()

    def _initialize(self):
        if self._synthesizer is not None or self.use_powershell:
            with self._lock:
                self._state = 'ready'
            return True
        try:
            import pyttsx3

            self._engine = pyttsx3.init()
            self._base_rate = int(self._engine.getProperty('rate'))
        except Exception as exc:
            with self._lock:
                cancelled = not self._running or self._muted
            if cancelled:
                with self._lock:
                    self._error = None
            else:
                self._set_error(exc)
            return False
        with self._lock:
            self._state = 'ready'
        return True

    def _set_error(self, exc):
        logger.error(
            'Text-to-speech operation failed: %s',
            exc,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        with self._lock:
            self._state = 'error'
            self._error = str(exc)

    def _speak_windows(self, text, volume, rate):
        script = (
            '$ErrorActionPreference = "Stop"; $synth = $null; '
            'try { '
            '$data = [Console]::In.ReadToEnd() | ConvertFrom-Json; '
            'Add-Type -AssemblyName System.Speech; '
            '$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; '
            '$synth.Rate = [Math]::Max(-10, [Math]::Min(10, [int]$data.rate)); '
            '$synth.Volume = [Math]::Max(0, [Math]::Min(100, [int]$data.volume)); '
            '$synth.Speak([string]$data.text); '
            '} catch { [Console]::Error.WriteLine($_.ToString()); exit 1 '
            '} finally { if ($null -ne $synth) { $synth.Dispose() } }'
        )
        process = subprocess.Popen(
            [
                'powershell.exe',
                '-NoProfile',
                '-NonInteractive',
                '-Command',
                script,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        with self._lock:
            self._active_process = process
        try:
            stdout, stderr = process.communicate(
                json.dumps({'text': text, 'volume': volume, 'rate': rate}),
                timeout=30,
            )
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.communicate()
            raise RuntimeError('PowerShell speech timed out') from exc
        finally:
            with self._lock:
                self._active_process = None
        if process.returncode:
            diagnostics = stderr.strip() or stdout.strip() or 'no diagnostic output'
            raise RuntimeError(
                f'PowerShell speech failed with exit code {process.returncode}: '
                f'{diagnostics}'
            )

    def _speak(self, text, volume, rate):
        if self._synthesizer is not None:
            self._synthesizer(text, volume=volume, rate=rate)
        elif self.use_powershell:
            self._speak_windows(text, volume, rate)
        else:
            if self._engine is None:
                raise RuntimeError('No text-to-speech engine is available')
            self._engine.setProperty(
                'rate', max(50, self._base_rate + (rate * 10))
            )
            self._engine.setProperty('volume', volume / 100.0)
            self._engine.say(text)
            self._engine.runAndWait()

    def _run(self):
        if not self._initialize():
            return
        while True:
            with self._lock:
                if not self._running and self.q.empty():
                    self._state = 'stopped'
                    return
            try:
                _, _, text, urgency, priority, volume, rate = self.q.get(
                    timeout=0.1
                )
            except queue.Empty:
                continue
            try:
                with self._lock:
                    muted = self._muted
                    if not muted:
                        self._cancel_current = False
                        self._state = 'speaking'
                if not muted:
                    self._speak(text, volume, rate)
                    with self._lock:
                        self._last_spoken = text
                        self._last_spoken_priority = priority
                        self._error = None
                with self._lock:
                    if self._running:
                        self._state = 'muted' if self._muted else 'ready'
            except Exception as exc:
                with self._lock:
                    cancelled = (
                        self._cancel_current or self._muted or not self._running
                    )
                    if cancelled:
                        self._error = None
                        self._state = 'muted' if self._muted else self._state
                if not cancelled:
                    self._set_error(exc)
            finally:
                self.q.task_done()
                with self._lock:
                    self._cancel_current = False
                    if self._running and self._state == 'error':
                        self._state = 'muted' if self._muted else 'ready'

    def _drain(self):
        items = []
        while True:
            try:
                items.append(self.q.get_nowait())
                self.q.task_done()
            except queue.Empty:
                return items

    def speak(
        self,
        text,
        urgency=0.0,
        clear_queue=False,
        priority=0,
        volume=100,
        rate=0,
    ):
        if not isinstance(text, str) or not text.strip():
            return False
        try:
            volume = int(volume)
            rate = int(rate)
            priority = int(priority)
            urgency = float(urgency)
        except (TypeError, ValueError, OverflowError):
            return False
        if not 0 <= volume <= 100 or not -10 <= rate <= 10:
            return False
        if not 0.0 <= urgency <= 1.0:
            return False
        with self._lock:
            if not self._running or self._state == 'error' or self._muted:
                return False
            if clear_queue:
                self._drain()
            self._sequence += 1
            new_item = (
                -int(priority),
                self._sequence,
                text.strip(),
                urgency,
                priority,
                volume,
                rate,
            )
            existing = self._drain()
            candidates = existing + [new_item]
            candidates.sort(key=lambda item: (item[0], item[1]))
            kept = candidates[:self.q.maxsize]
            dropped = len(candidates) - len(kept)
            self.dropped_count += dropped
            for item in kept:
                self.q.put_nowait(item)
            if dropped:
                logger.warning(
                    'TTS queue full; discarded %s lowest-priority alert(s)',
                    dropped,
                )
            return new_item in kept

    def status(self):
        with self._lock:
            return {
                'state': 'muted' if self._muted else self._state,
                'last_spoken': self._last_spoken,
                'last_spoken_priority': self._last_spoken_priority,
                'queued': self.q.qsize(),
                'error': self._error,
                'dropped': self.dropped_count,
            }

    def set_muted(self, muted):
        process = None
        engine = None
        with self._lock:
            muted = bool(muted)
            if self._muted == muted:
                return
            self._muted = muted
            self._drain()
            if self._muted:
                process = self._active_process
                engine = self._engine
                if process is not None or engine is not None:
                    self._cancel_current = True
            elif self._state == 'muted':
                self._state = 'ready'
        if process is not None and process.poll() is None:
            process.terminate()
        if engine is not None:
            try:
                engine.stop()
            except Exception as exc:
                logger.warning('Unable to mute TTS engine immediately: %s', exc)

    def stop(self, timeout=3.0):
        with self._lock:
            self._running = False
            self._drain()
            if self._state == 'speaking':
                self._cancel_current = True
        self.thread.join(timeout=max(0.0, timeout))
        if self.thread.is_alive():
            with self._lock:
                process = self._active_process
                engine = self._engine
            if process is not None and process.poll() is None:
                process.terminate()
            if engine is not None:
                try:
                    engine.stop()
                except Exception as exc:
                    logger.warning('Unable to stop TTS engine cleanly: %s', exc)
            self.thread.join(timeout=0.5)
        if self.thread.is_alive():
            with self._lock:
                process = self._active_process
            if process is not None and process.poll() is None:
                process.kill()
            self.thread.join(timeout=1.0)
        if self.thread.is_alive():
            logger.warning('TTS worker did not stop before shutdown timeout')
