import io
import logging
import sys
import threading
import wave

import numpy as np


logger = logging.getLogger(__name__)


def synthesize_binaural_wav(
    zone: str = 'CENTRE',
    priority: str = 'MEDIUM',
    duration_s: float = 0.14,
    sample_rate: int = 22050,
    volume: float = 0.6,
) -> bytes:
    """Synthesize a stereo 16-bit PCM WAV earcon panned to LEFT, CENTRE, or RIGHT."""
    z = str(zone or 'CENTRE').upper()
    p = str(priority or 'MEDIUM').upper()

    freq = {
        'NO_CLEAR_PATH': 880.0,
        'HIGH': 740.0,
        'MEDIUM': 520.0,
        'LOW': 390.0,
    }.get(p, 520.0)

    n_samples = max(1, int(sample_rate * max(0.03, float(duration_s))))
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False, dtype=np.float32)

    # Smooth attack/decay envelope to avoid speaker clicks
    env = np.maximum(0.0, np.sin(np.pi * np.linspace(0.0, 1.0, n_samples, dtype=np.float32))) ** 0.5
    tone = np.sin(2.0 * np.pi * freq * t) * env
    if p in ('HIGH', 'NO_CLEAR_PATH'):
        # Subtle harmonic double-pulse for urgent alerts
        pulse = (np.sin(2.0 * np.pi * 12.0 * t) >= 0).astype(np.float32) * 0.65 + 0.35
        tone = tone * pulse

    gain = float(np.clip(volume, 0.0, 1.0)) * 0.75
    if z == 'LEFT':
        l_gain, r_gain = gain, gain * 0.12
    elif z == 'RIGHT':
        l_gain, r_gain = gain * 0.12, gain
    else:
        l_gain, r_gain = gain * 0.85, gain * 0.85

    stereo = np.stack([tone * l_gain, tone * r_gain], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype('<i2')

    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class BinauralCueEngine:
    """Non-blocking directional stereo chime player for LEFT / CENTRE / RIGHT alerts."""

    def __init__(self, enabled: bool = True, player=None):
        self._lock = threading.Lock()
        self._enabled = bool(enabled)
        self._player = player

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)

    def play_cue(self, zone: str = 'CENTRE', priority: str = 'MEDIUM', volume: int = 80) -> bool:
        with self._lock:
            if not self._enabled or int(volume) <= 0:
                return False
            player = self._player

        wav_bytes = synthesize_binaural_wav(
            zone=zone,
            priority=priority,
            volume=float(volume) / 100.0,
        )
        if player is not None:
            try:
                player(wav_bytes, zone=zone, priority=priority)
                return True
            except Exception as exc:
                logger.debug('Custom binaural player failed: %s', exc)
                return False

        if sys.platform == 'win32':
            try:
                import winsound

                winsound.PlaySound(wav_bytes, winsound.SND_MEMORY | winsound.SND_ASYNC)
                return True
            except Exception as exc:
                logger.debug('Windows binaural playback skipped: %s', exc)
                return False
        return False
