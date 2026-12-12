import logging
import tempfile
import threading
from math import gcd
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from app.config import settings
from app.voice.audio_processor import AudioProcessor

logger = logging.getLogger(__name__)

MODEL_NAME = "kavithajohn/whisper-telugu-medium-ct2"

TELUGU_INITIAL_PROMPT = (
    "నమస్కారం, నాయుడు గారు, అమ్మ, అమ్మగారు, నాన్న, నాన్నగారు, "
    "అక్క, చెల్లి, అన్నయ్య, ఫ్రెండ్, లవర్, అర్జెంట్, అత్యవసరం, "
    "ఎమర్జెన్సీ, ప్రమాదం, హాస్పిటల్, మాట్లాడాలి, పేరు."
)

_model = None
_model_lock = threading.Lock()
_audio_processor = AudioProcessor()


def get_model():
    """Load Whisper only once in a thread-safe way."""
    global _model

    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel

            logger.info("Loading Telugu Whisper model...")
            _model = WhisperModel(
                MODEL_NAME,
                device="cpu",
                compute_type="int8",
                cpu_threads=8,
            )
            logger.info("Telugu Whisper model loaded.")

    return _model


def warmup_model():
    """Pre-load Whisper model into memory only when local Whisper is enabled."""
    if not settings.enable_local_whisper:
        logger.info("Skipping local Whisper warmup (ENABLE_LOCAL_WHISPER=false).")
        return
    get_model()


def _transcribe_via_groq(wav_path: Path) -> str:
    """Transcribe a WAV file using Groq's hosted Whisper API (0 MB local RAM)."""
    if not settings.groq_api_key:
        logger.warning(
            "ENABLE_LOCAL_WHISPER=false and GROQ_API_KEY is not set; returning empty transcription."
        )
        return ""

    try:
        with wav_path.open("rb") as audio_file:
            response = httpx.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                files={"file": (wav_path.name, audio_file, "audio/wav")},
                data={
                    "model": settings.groq_whisper_model,
                    "language": "te",
                    "temperature": "0",
                    "response_format": "verbose_json",
                },
                timeout=15.0,
            )
        response.raise_for_status()
        payload = response.json()
        segments = payload.get("segments") or []
        if segments:
            valid = [
                str(seg.get("text", "")).strip()
                for seg in segments
                if float(seg.get("no_speech_prob", 0.0)) < 0.65
                and float(seg.get("avg_logprob", 0.0)) > -1.0
                and str(seg.get("text", "")).strip()
            ]
            text = " ".join(valid).strip()
        else:
            text = str(payload.get("text", "")).strip()
        logger.info("Groq Whisper transcription completed. Text: %s", text)
        return text
    except Exception as exc:
        logger.error("Groq Whisper transcription failed: %s", exc)
        return ""


def _normalize_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).flatten()
    if arr.size == 0:
        return arr
    if sample_rate != 16000:
        divisor = gcd(int(sample_rate), 16000)
        arr = resample_poly(arr, 16000 // divisor, int(sample_rate) // divisor).astype(
            np.float32
        )
    peak = float(np.max(np.abs(arr)))
    if peak > 1e-6:
        arr = np.clip(arr * (0.85 / peak), -1.0, 1.0).astype(np.float32)
    return arr


def transcribe_array(audio: np.ndarray, sample_rate: int = 16000) -> str:
    """Transcribe an in-memory audio array directly without temp-file disk I/O."""
    audio_16k = _normalize_16k(audio, sample_rate)
    if audio_16k.size < 1600:
        return ""

    if not settings.enable_local_whisper:
        with tempfile.TemporaryDirectory(prefix="telugu_groq_") as temp_dir:
            wav_path = Path(temp_dir) / "utterance.wav"
            sf.write(str(wav_path), audio_16k, 16000, subtype="PCM_16")
            return _transcribe_via_groq(wav_path)

    model = get_model()
    with _model_lock:
        segments, info = model.transcribe(
            audio_16k,
            language="te",
            beam_size=1,
            best_of=1,
            vad_filter=False,
            without_timestamps=True,
            condition_on_previous_text=False,
            max_new_tokens=64,
            initial_prompt=TELUGU_INITIAL_PROMPT,
        )
        recognized = [seg.text.strip() for seg in segments if seg.text.strip()]

    result = " ".join(recognized).strip()
    logger.info(
        "In-memory transcription done. Duration: %.2fs, Text: %s",
        info.duration,
        result,
    )
    return result


def transcribe(audio_path: str) -> str:
    """Process audio file and convert speech into Telugu text."""
    source = Path(audio_path)

    if not source.exists():
        raise FileNotFoundError(f"Audio file not found: {source}")

    with tempfile.TemporaryDirectory(prefix="telugu_call_") as temp_dir:
        processed_path = Path(temp_dir) / "processed.wav"
        _audio_processor.process_file(source, processed_path)

        if not settings.enable_local_whisper:
            return _transcribe_via_groq(processed_path)

        model = get_model()
        with _model_lock:
            segments, info = model.transcribe(
                str(processed_path),
                language="te",
                beam_size=1,
                best_of=1,
                vad_filter=False,
                without_timestamps=True,
                condition_on_previous_text=False,
                max_new_tokens=64,
                initial_prompt=TELUGU_INITIAL_PROMPT,
            )
            recognized_segments = [
                segment.text.strip()
                for segment in segments
                if segment.text.strip()
            ]

        result = " ".join(recognized_segments).strip()
        logger.info(
            "Transcription completed. Language: %s, Duration: %.2f, Text: %s",
            info.language,
            info.duration,
            result,
        )
        return result
