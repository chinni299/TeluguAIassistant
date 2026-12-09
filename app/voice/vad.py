
import logging
import numpy as np

logger = logging.getLogger(__name__)


class VoiceActivityDetector:
    """Detect speech and silence in microphone audio."""

    def __init__(
        self,
        sample_rate=16000,
        frame_duration_ms=30,
        silence_duration_ms=700,
        speech_threshold=0.015,
        min_speech_duration_ms=250,
        max_duration_seconds=8.0,
    ):
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.silence_duration_ms = silence_duration_ms
        self.speech_threshold = speech_threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.max_duration_seconds = max_duration_seconds

        self.frame_size = int(
            sample_rate * frame_duration_ms / 1000
        )

        self.reset()

    def reset(self):
        self.speech_started = False
        self.speech_frames = 0
        self.silence_frames = 0
        self.audio_frames = []

    def _calculate_rms(self, audio_frame):
        audio = np.asarray(audio_frame, dtype=np.float32)

        if audio.size == 0:
            return 0.0

        return float(np.sqrt(np.mean(np.square(audio))))

    def is_speech(self, audio_frame):
        return self._calculate_rms(audio_frame) >= self.speech_threshold

    def process_frame(self, audio_frame):
        """
        Process one audio frame.

        Returns:
            speech_started: True when speech begins.
            speech_ended: True after sufficient silence.
            is_speaking: Current speech state.
        """
        audio = np.asarray(audio_frame, dtype=np.float32).flatten()

        if audio.size != self.frame_size:
            raise ValueError(
                f"Expected {self.frame_size} samples, got {audio.size}."
            )

        speaking = self.is_speech(audio)
        started = False
        ended = False

        self.audio_frames.append(audio.copy())

        if speaking:
            self.speech_frames += 1
            self.silence_frames = 0

            if not self.speech_started:
                minimum_frames = max(
                    1,
                    int(
                        self.min_speech_duration_ms
                        / self.frame_duration_ms
                    ),
                )

                if self.speech_frames >= minimum_frames:
                    self.speech_started = True
                    started = True

        else:
            if self.speech_started:
                self.silence_frames += 1
            else:
                self.speech_frames = 0
                self.audio_frames.clear()

        silence_limit = max(
            1,
            int(
                self.silence_duration_ms
                / self.frame_duration_ms
            ),
        )

        max_frames = max(
            1,
            int((self.max_duration_seconds * 1000) / self.frame_duration_ms),
        )

        if self.speech_started and (
            self.silence_frames >= silence_limit
            or len(self.audio_frames) >= max_frames
        ):
            ended = True

        return {
            "speech_started": started,
            "speech_ended": ended,
            "is_speaking": self.speech_started and not ended,
        }

    def get_audio(self):
        """Return captured speech as a NumPy array."""
        if not self.audio_frames:
            return np.array([], dtype=np.float32)

        return np.concatenate(self.audio_frames)

    def get_audio_duration(self):
        audio = self.get_audio()
        return len(audio) / self.sample_rate

    def finish_utterance(self):
        """Return completed speech audio and reset the detector."""
        audio = self.get_audio()
        duration = len(audio) / self.sample_rate

        result = {
            "audio": audio,
            "duration_seconds": duration,
            "sample_rate": self.sample_rate,
        }

        self.reset()
        return result
