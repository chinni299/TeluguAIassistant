
from pathlib import Path
import subprocess
import tempfile
import threading

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None
import soundfile as sf


class AudioPlayer:
    def __init__(self, sample_rate: int = 24000, block_size: int = 1024):
        self.sample_rate = sample_rate
        self.block_size = block_size

        self._stop_event = threading.Event()
        self._thread = None
        self._stream = None
        self._lock = threading.RLock()
        self._playing = False

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    def play(self, audio_path: str, blocking: bool = False):
        path = Path(audio_path)

        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        self.stop()

        self._stop_event.clear()

        if blocking:
            self._play_file(path)
            return

        self._thread = threading.Thread(
            target=self._play_file,
            args=(path,),
            daemon=True
        )
        self._thread.start()

    def _play_file(self, path: Path):
        wav_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".wav",
                delete=False
            ) as temp_file:
                wav_path = Path(temp_file.name)

            # Convert MP3 or other supported input to WAV using FFmpeg.
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i", str(path),
                    "-ac", "1",
                    "-ar", str(self.sample_rate),
                    "-c:a", "pcm_s16le",
                    str(wav_path)
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            audio, sample_rate = sf.read(
                str(wav_path),
                dtype="float32"
            )

            if audio.ndim == 1:
                audio = audio.reshape(-1, 1)

            with self._lock:
                self._playing = True

            with sd.OutputStream(
                samplerate=sample_rate,
                channels=audio.shape[1],
                dtype="float32",
                blocksize=self.block_size
            ) as stream:

                with self._lock:
                    self._stream = stream

                for start in range(0, len(audio), self.block_size):
                    if self._stop_event.is_set():
                        break

                    chunk = audio[start:start + self.block_size]
                    stream.write(chunk)

        except Exception as exc:
            print(f"Audio playback error: {exc}")

        finally:
            with self._lock:
                self._stream = None
                self._playing = False

            if wav_path and wav_path.exists():
                wav_path.unlink(missing_ok=True)

    def stop(self):
        self._stop_event.set()

        with self._lock:
            stream = self._stream
            thread = self._thread

        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass

        if thread and thread.is_alive():
            thread.join(timeout=2)

        with self._lock:
            self._playing = False
            self._thread = None

    def wait(self):
        thread = self._thread
        if thread and thread.is_alive():
            thread.join()

    def close(self):
        self.stop()
