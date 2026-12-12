
import logging
import threading
import time

import numpy as np
try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None

logger = logging.getLogger(__name__)


class BargeInController:
    """Monitor microphone input and interrupt assistant playback."""

    def __init__(
        self,
        audio_player,
        sample_rate=16000,
        threshold=0.025,
        required_speech_ms=180,
    ):
        self.audio_player = audio_player
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.required_speech_ms = required_speech_ms

        self._monitor_thread = None
        self._stop_event = threading.Event()
        self._interrupted = threading.Event()

    @property
    def interrupted(self):
        return self._interrupted.is_set()

    def start_monitoring(self):
        if self._monitor_thread and self._monitor_thread.is_alive():
            return

        self._stop_event.clear()
        self._interrupted.clear()

        self._monitor_thread = threading.Thread(
            target=self._monitor,
            daemon=True,
        )
        self._monitor_thread.start()

    def _monitor(self):
        frame_duration_ms = 30
        frame_size = int(
            self.sample_rate * frame_duration_ms / 1000
        )
        required_frames = max(
            1,
            int(self.required_speech_ms / frame_duration_ms),
        )

        speech_frames = 0

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=frame_size,
            ) as stream:

                while not self._stop_event.is_set():
                    if not self.audio_player.is_playing:
                        speech_frames = 0
                        time.sleep(0.03)
                        continue

                    audio, overflowed = stream.read(frame_size)

                    if overflowed:
                        logger.warning("Barge-in microphone overflow.")

                    audio = np.asarray(audio, dtype=np.float32)
                    rms = float(np.sqrt(np.mean(np.square(audio))))

                    if rms >= self.threshold:
                        speech_frames += 1
                    else:
                        speech_frames = 0

                    if speech_frames >= required_frames:
                        logger.info("Caller interrupted assistant playback.")
                        self._interrupted.set()
                        self.audio_player.stop()
                        break

        except Exception:
            logger.exception("Barge-in microphone monitoring failed.")

    def stop_monitoring(self):
        self._stop_event.set()

        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=2)

    def reset(self):
        self._interrupted.clear()
