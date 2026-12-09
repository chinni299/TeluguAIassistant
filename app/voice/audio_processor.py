
import logging
import subprocess
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, resample_poly

logger = logging.getLogger(__name__)


class AudioProcessor:
    """Clean, normalize and prepare audio for Telugu speech recognition."""

    def __init__(
        self,
        target_sample_rate=16000,
        target_channels=1,
        max_audio_seconds=120,
    ):
        self.target_sample_rate = target_sample_rate
        self.target_channels = target_channels
        self.max_audio_seconds = max_audio_seconds

    def load_audio(self, audio_path):
        path = Path(audio_path)

        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        if path.suffix.lower() in (".wav", ".flac", ".ogg"):
            audio, sample_rate = sf.read(
                str(path),
                dtype="float32",
                always_2d=True,
            )
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_wav = Path(tmp.name)
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(path),
                        "-ac",
                        "1",
                        "-ar",
                        str(self.target_sample_rate),
                        "-c:a",
                        "pcm_s16le",
                        str(tmp_wav),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                audio, sample_rate = sf.read(
                    str(tmp_wav),
                    dtype="float32",
                    always_2d=True,
                )
            finally:
                tmp_wav.unlink(missing_ok=True)

        if audio.size == 0:
            raise ValueError("Audio file is empty.")

        if sample_rate <= 0:
            raise ValueError("Invalid audio sample rate.")

        return audio, sample_rate

    def convert_to_mono(self, audio):
        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim == 1:
            return audio

        if audio.ndim != 2:
            raise ValueError("Audio must be one-dimensional or two-dimensional.")

        return np.mean(audio, axis=1).astype(np.float32)

    def resample(self, audio, original_sample_rate):
        if original_sample_rate == self.target_sample_rate:
            return audio.astype(np.float32)

        divisor = gcd(
            int(original_sample_rate),
            int(self.target_sample_rate),
        )

        up = self.target_sample_rate // divisor
        down = int(original_sample_rate) // divisor

        converted = resample_poly(audio, up, down)

        return converted.astype(np.float32)

    def remove_noise(self, audio):
        """Apply a speech-frequency band-pass filter."""
        audio = np.asarray(audio, dtype=np.float32)

        if len(audio) < 32:
            return audio

        nyquist = self.target_sample_rate / 2

        low_frequency = 80 / nyquist
        high_frequency = min(7600 / nyquist, 0.95)

        sos = butter(
            4,
            [low_frequency, high_frequency],
            btype="bandpass",
            output="sos",
        )

        try:
            return sosfiltfilt(sos, audio).astype(np.float32)
        except ValueError:
            logger.warning("Audio too short for filtering; using original audio.")
            return audio

    def normalize(self, audio, target_peak=0.85):
        audio = np.asarray(audio, dtype=np.float32)

        if audio.size == 0:
            return audio

        peak = float(np.max(np.abs(audio)))

        if peak < 1e-7:
            return audio

        normalized = audio * (target_peak / peak)

        return np.clip(normalized, -1.0, 1.0).astype(np.float32)

    def process_array(self, audio, sample_rate):
        """Process an audio array and return 16 kHz mono audio."""
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive.")

        mono = self.convert_to_mono(audio)

        duration = len(mono) / sample_rate

        if duration <= 0:
            raise ValueError("Audio has no duration.")

        if duration > self.max_audio_seconds:
            raise ValueError(
                f"Audio exceeds maximum duration of {self.max_audio_seconds} seconds."
            )

        converted = self.resample(mono, sample_rate)
        filtered = self.remove_noise(converted)
        normalized = self.normalize(filtered)

        return normalized

    def process_file(self, input_path, output_path=None):
        """Read, process and save audio as 16 kHz mono WAV."""
        audio, sample_rate = self.load_audio(input_path)

        processed = self.process_array(audio, sample_rate)

        if output_path is None:
            output_path = (
                Path(input_path).parent
                / f"{Path(input_path).stem}_processed.wav"
            )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        sf.write(
            str(output_path),
            processed,
            self.target_sample_rate,
            subtype="PCM_16",
        )

        logger.info("Processed audio saved to %s", output_path)

        return {
            "audio_path": str(output_path),
            "sample_rate": self.target_sample_rate,
            "channels": self.target_channels,
            "duration_seconds": len(processed) / self.target_sample_rate,
        }
