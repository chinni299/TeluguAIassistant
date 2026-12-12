import queue
import threading
import time

import numpy as np
try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None


class AudioStream:
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: int = 30,
        threshold: float = 0.025,
        speech_duration_ms: int = 180,
    ):
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.threshold = threshold
        self.speech_duration_ms = speech_duration_ms
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)

        self.audio_queue = queue.Queue(maxsize=200)
        self.stream = None
        self.running = False
        self._lock = threading.Lock()

    def start(self):
        with self._lock:
            if self.running:
                return

            self.audio_queue = queue.Queue(maxsize=200)
            self.stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.frame_size,
                callback=self._audio_callback,
            )
            self.stream.start()
            self.running = True

    def _audio_callback(self, indata, frames, time_info, status):
        audio = indata[:, 0].copy()
        try:
            self.audio_queue.put_nowait(audio)
        except queue.Full:
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(audio)
            except queue.Empty:
                pass

    def get_frame(self, timeout: float = 0.5):
        if not self.running:
            return None
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def detect_speech(self, audio: np.ndarray) -> bool:
        if audio is None or len(audio) == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(audio))))
        return rms >= self.threshold

    def wait_for_speech(
        self,
        timeout: float = 30,
        silence_duration_ms: int = 700,
        max_duration: float = 15,
    ):
        started = time.monotonic()
        required_frames = max(
            1, int(self.speech_duration_ms / self.frame_duration_ms)
        )
        silence_frames = max(
            1, int(silence_duration_ms / self.frame_duration_ms)
        )

        pre_roll = queue.deque(maxlen=5)
        captured = []
        consecutive_speech = 0
        consecutive_silence = 0
        recording = False
        recording_started = None

        while self.running and time.monotonic() - started < timeout:
            frame = self.get_frame(timeout=0.5)

            if not self.running:
                return None
            if frame is None:
                continue

            is_speech = self.detect_speech(frame)

            if not recording:
                pre_roll.append(frame)
                if is_speech:
                    consecutive_speech += 1
                else:
                    consecutive_speech = 0

                if consecutive_speech >= required_frames:
                    recording = True
                    recording_started = time.monotonic()
                    captured.extend(list(pre_roll))
                    consecutive_silence = 0
                continue

            captured.append(frame)

            if is_speech:
                consecutive_silence = 0
            else:
                consecutive_silence += 1

            if consecutive_silence >= silence_frames:
                break

            if time.monotonic() - recording_started >= max_duration:
                break

        if not captured:
            return None

        return np.concatenate(captured)

    def stop(self):
        with self._lock:
            self.running = False
            if self.stream is not None:
                try:
                    self.stream.stop()
                    self.stream.close()
                finally:
                    self.stream = None

    def close(self):
        self.stop()
