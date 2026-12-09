import asyncio
import base64
import json
import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional
from urllib.parse import quote
from xml.sax.saxutils import escape

import httpx
import numpy as np
import soundfile as sf
from dotenv import dotenv_values

from app.calls.call_manager import CallManager
from app.config import PROJECT_ROOT, settings
from app.voice.speech_to_text import transcribe, transcribe_array
from app.voice.vad import VoiceActivityDetector

logger = logging.getLogger(__name__)


class TelephonyManager:
    """Twilio / Webhook telephony bridge for answering forwarded Telugu phone calls."""

    def __init__(self, call_manager: Optional[CallManager] = None):
        self.call_manager = call_manager or CallManager()

    def _public_base(self, request_base_url: str) -> str:
        env_vals = dotenv_values(PROJECT_ROOT / ".env")
        configured = (
            env_vals.get("PUBLIC_BASE_URL") or settings.public_base_url or ""
        ).strip().rstrip("/")
        if configured:
            return configured
        return request_base_url.rstrip("/")

    def _audio_url(self, base_url: str, filename: str) -> str:
        return f"{base_url}/api/telephony/audio/{quote(filename)}"

    def _twiml_gather(
        self,
        action_url: str,
        play_url: Optional[str] = None,
        fallback_text: Optional[str] = None,
        reprompt_url: Optional[str] = None,
    ) -> str:
        inner = (
            f"<Play>{escape(play_url)}</Play>"
            if play_url
            else f'<Say language="te-IN">{escape(fallback_text or "")}</Say>'
        )
        redirect_block = (
            f'<Redirect method="POST">{escape(reprompt_url)}</Redirect>'
            if reprompt_url
            else ""
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<Response>"
            f'<Gather input="speech" language="te-IN" speechTimeout="auto" '
            f'timeout="8" action="{escape(action_url)}" method="POST">'
            f"{inner}"
            "</Gather>"
            f"{redirect_block}"
            "</Response>"
        )

    def _twiml_hangup(
        self,
        play_url: Optional[str] = None,
        fallback_text: Optional[str] = None,
    ) -> str:
        inner = (
            f"<Play>{escape(play_url)}</Play>"
            if play_url
            else f'<Say language="te-IN">{escape(fallback_text or "")}</Say>'
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<Response>"
            f"{inner}"
            "<Hangup/>"
            "</Response>"
        )

    def handle_incoming_call(
        self,
        call_sid: str,
        caller_phone: str,
        request_base_url: str,
    ) -> str:
        base = self._public_base(request_base_url)
        self.call_manager.create_call(
            call_id=call_sid,
            caller_phone=caller_phone,
            source="phone",
        )
        action_url = f"{base}/api/telephony/twilio/gather?call_id={quote(call_sid)}"
        reprompt_url = f"{base}/api/telephony/twilio/reprompt?call_id={quote(call_sid)}"

        try:
            greeting, filename = self.call_manager.get_opening_greeting(call_sid)
            return self._twiml_gather(
                action_url=action_url,
                play_url=self._audio_url(base, filename),
                fallback_text=greeting,
                reprompt_url=reprompt_url,
            )
        except Exception as exc:
            logger.exception("TTS failed for incoming greeting: %s", exc)
            return self._twiml_gather(
                action_url=action_url,
                fallback_text=(
                    f"నమస్కారం! నేను {settings.owner_name} గారి AI కాల్ అసిస్టెంట్‌ని. "
                    "మీకు ఏం సహాయం కావాలి, మీరు ఎవరు మాట్లాడుతున్నారో చెప్తారా?"
                ),
                reprompt_url=reprompt_url,
            )

    def handle_gather_speech(
        self,
        call_id: str,
        speech_result: str,
        request_base_url: str,
        caller_phone: Optional[str] = None,
    ) -> str:
        base = self._public_base(request_base_url)
        self.call_manager.get_or_create_call(
            call_id=call_id,
            caller_phone=caller_phone,
            source="phone",
        )

        text = (speech_result or "").strip()
        if not text:
            return self.handle_reprompt(call_id, request_base_url)

        result = self.call_manager.process_caller_speech(
            call_id=call_id,
            caller_text=text,
            async_alert=True,
        )

        play_url = self._audio_url(base, result["audio_filename"])
        if result["should_hangup"]:
            self.call_manager.end_call(call_id)
            return self._twiml_hangup(
                play_url=play_url,
                fallback_text=result["assistant_reply"],
            )

        action_url = f"{base}/api/telephony/twilio/gather?call_id={quote(call_id)}"
        reprompt_url = f"{base}/api/telephony/twilio/reprompt?call_id={quote(call_id)}"
        return self._twiml_gather(
            action_url=action_url,
            play_url=play_url,
            fallback_text=result["assistant_reply"],
            reprompt_url=reprompt_url,
        )

    def handle_reprompt(self, call_id: str, request_base_url: str) -> str:
        base = self._public_base(request_base_url)
        reprompt_text = "క్షమించండి అండి, మీ మాట సరిగ్గా వినిపించలేదు. దయచేసి మళ్ళీ చెప్తారా?"
        action_url = f"{base}/api/telephony/twilio/gather?call_id={quote(call_id)}"

        try:
            filename = self.call_manager.generate_prompt_audio(
                call_id,
                "reprompt",
                reprompt_text,
            )
            return self._twiml_gather(
                action_url=action_url,
                play_url=self._audio_url(base, filename),
                fallback_text=reprompt_text,
            )
        except Exception:
            return self._twiml_gather(
                action_url=action_url,
                fallback_text=reprompt_text,
            )

    def handle_recording(
        self,
        call_id: str,
        recording_url: str,
        request_base_url: str,
        caller_phone: Optional[str] = None,
    ) -> str:
        """Download Twilio recording audio, transcribe via Whisper Telugu STT, and reply."""
        wav_url = recording_url if recording_url.endswith(".wav") else f"{recording_url}.wav"
        auth = None
        if settings.twilio_account_sid and settings.twilio_auth_token:
            auth = (settings.twilio_account_sid, settings.twilio_auth_token)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            response = httpx.get(wav_url, auth=auth, timeout=15.0)
            response.raise_for_status()
            tmp_path.write_bytes(response.content)
            caller_text = transcribe(str(tmp_path))
        finally:
            tmp_path.unlink(missing_ok=True)

        return self.handle_gather_speech(
            call_id=call_id,
            speech_result=caller_text,
            request_base_url=request_base_url,
            caller_phone=caller_phone,
        )

    def handle_call_status(self, call_id: str, call_status: str) -> dict:
        terminal = {"completed", "busy", "failed", "no-answer", "canceled"}
        status_lower = (call_status or "").lower().strip()
        if status_lower in terminal:
            summary = self.call_manager.end_call(call_id)
            return {"status": "ended", "call_id": call_id, "summary": summary}
        return {"status": status_lower, "call_id": call_id}

    def _mp3_to_pcm16_chunks(
        self,
        audio_path: str,
        sample_rate: int = 8000,
        chunk_bytes: int = 3200,
    ) -> list[bytes]:
        """Convert MP3/WAV file to 16-bit mono PCM chunks aligned to 320-byte multiples for Exotel."""
        with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tmp:
            raw_path = Path(tmp.name)

        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(audio_path),
                    "-f",
                    "s16le",
                    "-acodec",
                    "pcm_s16le",
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate),
                    str(raw_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            pcm = raw_path.read_bytes()
        finally:
            raw_path.unlink(missing_ok=True)

        # Pad to a 320-byte boundary as required by Exotel AgentStream
        remainder = len(pcm) % 320
        if remainder:
            pcm += b"\x00" * (320 - remainder)

        return [pcm[i : i + chunk_bytes] for i in range(0, len(pcm), chunk_bytes)]

    async def handle_exotel_stream(self, websocket, sample_rate: int = 8000) -> None:
        """Handle bidirectional Base64 PCM WebSocket stream from Exotel Voicebot Applet."""
        await websocket.accept()
        stream_sid = ""
        call_id = ""
        vad = VoiceActivityDetector(
            sample_rate=sample_rate,
            frame_duration_ms=30,
            silence_duration_ms=450,
            speech_threshold=0.025,
            min_speech_duration_ms=210,
            max_duration_seconds=7.0,
        )
        pcm_buffer = np.array([], dtype=np.float32)
        ignore_until = 0.0

        async def _send_audio(audio_file: str) -> None:
            nonlocal ignore_until, pcm_buffer
            if not stream_sid or not Path(audio_file).exists():
                return
            chunks = self._mp3_to_pcm16_chunks(audio_file, sample_rate=sample_rate)
            total_bytes = sum(len(c) for c in chunks)
            playback_secs = total_bytes / (sample_rate * 2)
            for chunk in chunks:
                payload = base64.b64encode(chunk).decode("ascii")
                await websocket.send_text(
                    json.dumps(
                        {
                            "event": "media",
                            "stream_sid": stream_sid,
                            "media": {"payload": payload},
                        }
                    )
                )
            # Briefly guard against speaker echo while audio starts playing
            ignore_until = time.monotonic() + min(playback_secs * 0.6, 4.0)
            pcm_buffer = np.array([], dtype=np.float32)
            vad.reset()

        try:
            while True:
                raw_msg = await websocket.receive_text()
                data = json.loads(raw_msg)
                event = data.get("event")

                if event == "start":
                    start_info = data.get("start") or {}
                    stream_sid = data.get("stream_sid") or start_info.get("stream_sid") or ""
                    call_id = start_info.get("call_sid") or stream_sid or "exotel_call"
                    caller_phone = start_info.get("from") or "Unknown"

                    self.call_manager.create_call(
                        call_id=call_id,
                        caller_phone=caller_phone,
                        source="exotel",
                    )
                    _, filename = await asyncio.to_thread(
                        self.call_manager.get_opening_greeting, call_id
                    )
                    await _send_audio(str(self.call_manager.output_dir / filename))

                elif event == "media":
                    if time.monotonic() < ignore_until:
                        continue
                    payload = (data.get("media") or {}).get("payload") or ""
                    if not payload:
                        continue
                    pcm_bytes = base64.b64decode(payload)
                    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    pcm_buffer = np.concatenate([pcm_buffer, samples])

                    while len(pcm_buffer) >= vad.frame_size:
                        frame = pcm_buffer[: vad.frame_size]
                        pcm_buffer = pcm_buffer[vad.frame_size :]
                        vad_state = vad.process_frame(frame)
                        if vad_state["speech_ended"]:
                            utterance = vad.finish_utterance()["audio"]
                            caller_text = await asyncio.to_thread(
                                transcribe_array, utterance, sample_rate
                            )

                            if caller_text:
                                result = await asyncio.to_thread(
                                    self.call_manager.process_caller_speech,
                                    call_id or "exotel_call",
                                    caller_text,
                                    True,
                                )
                                await _send_audio(result["audio_path"])

                elif event == "stop":
                    break
        except Exception as exc:
            logger.info("Exotel stream ended: %s", exc)
        finally:
            if call_id:
                self.call_manager.end_call(call_id)
