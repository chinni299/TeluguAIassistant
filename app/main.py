import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel

from app.brain.llm_engine import LLMEngine
from app.calls.call_manager import CallManager
from app.config import PROJECT_ROOT, settings
from app.conversation.call_handler import CallHandler
from app.database.db_manager import DatabaseManager
from app.telephony.sip_manager import TelephonyManager
from app.voice.speech_to_text import transcribe, warmup_model


def _startup_warmup() -> None:
    warmup_model()
    try:
        cached = call_manager.cache_dir / "greeting.mp3"
        if not cached.exists() or cached.stat().st_size == 0:
            from app.voice.text_to_speech import synthesize

            greeting = (
                f"నమస్కారం అండి! నేను {settings.owner_name} గారి AI అసిస్టెంట్‌ని. "
                "ఆయన ప్రస్తుతం బిజీగా ఉన్నారు. మీరు ఎవరు మాట్లాడుతున్నారు, "
                f"{settings.owner_name} గారికి ఏమవుతారో చెప్తారా?"
            )
            synthesize(greeting, str(cached))
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_startup_warmup, daemon=True).start()
    yield


app = FastAPI(
    title=settings.app_name,
    description="Local Telugu AI Phone Call Assistant API",
    version=settings.app_version,
    lifespan=lifespan,
)

database = DatabaseManager()
call_manager = CallManager(database=database)
telephony_manager = TelephonyManager(call_manager=call_manager)

chat_sessions: dict[str, LLMEngine] = {}
voice_sessions: dict[str, CallHandler] = {}


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    session_id: str
    reply: str


class TelephonySimulateRequest(BaseModel):
    message: str
    call_id: Optional[str] = None
    caller_phone: Optional[str] = "+919999999999"


async def _parse_form_urlencoded(request: Request) -> dict[str, str]:
    body = (await request.body()).decode("utf-8", errors="replace")
    parsed = parse_qs(body, keep_blank_values=True)
    return {k: v[0] if v else "" for k, v in parsed.items()}


@app.get("/")
def home():
    return {
        "application": settings.app_name,
        "status": "running",
        "version": settings.app_version,
        "owner": settings.owner_name,
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "application": settings.app_name,
        "telegram_configured": bool(
            settings.telegram_bot_token and settings.telegram_chat_id
        ),
        "whatsapp_configured": bool(
            (settings.twilio_account_sid and settings.owner_whatsapp_to)
            or (settings.callmebot_phone and settings.callmebot_apikey)
        ),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())

    if session_id not in chat_sessions:
        chat_sessions[session_id] = LLMEngine(owner_name=settings.owner_name)

    brain = chat_sessions[session_id]
    try:
        reply = brain.get_reply(request.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return ChatResponse(session_id=session_id, reply=reply)


@app.delete("/api/session/{session_id}")
def delete_chat_session(session_id: str):
    if session_id not in chat_sessions:
        raise HTTPException(status_code=404, detail="Chat session not found")

    del chat_sessions[session_id]
    return {"status": "deleted", "session_id": session_id}


@app.post("/api/voice/start")
def start_voice_call():
    handler = CallHandler()
    call_id = handler.get_call_id()

    try:
        handler.start_listening()
    except Exception as exc:
        handler.end_call()
        raise HTTPException(
            status_code=500,
            detail=f"Could not start microphone: {exc}",
        )

    voice_sessions[call_id] = handler
    return {
        "status": "started",
        "call_id": call_id,
        "message": "Telugu voice assistant started",
    }


@app.post("/api/voice/{call_id}/stop")
def stop_voice_call(call_id: str):
    handler = voice_sessions.get(call_id)
    if handler is None:
        raise HTTPException(status_code=404, detail="Voice call not found")

    handler.end_call()
    del voice_sessions[call_id]
    return {
        "status": "stopped",
        "call_id": call_id,
        "message": "Voice assistant stopped",
    }


@app.post("/api/voice/upload")
async def process_uploaded_audio(
    request: Request,
    call_id: Optional[str] = None,
    caller_phone: Optional[str] = None,
    ext: str = ".wav",
):
    """Process raw Telugu audio bytes (.wav, .mp3, .m4a, .ogg) and return AI reply."""
    audio_bytes = await request.body()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio body is empty.")

    cid = call_id or str(uuid.uuid4())
    call_manager.get_or_create_call(
        call_id=cid,
        caller_phone=caller_phone,
        source="upload",
    )

    suffix = ext if ext.startswith(".") else f".{ext}"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        tmp_path.write_bytes(audio_bytes)

    try:
        caller_text = transcribe(str(tmp_path))
        if not caller_text:
            raise HTTPException(
                status_code=422,
                detail="Could not recognize speech from audio.",
            )
        result = call_manager.process_caller_speech(
            call_id=cid,
            caller_text=caller_text,
            async_alert=True,
        )
        result["audio_url"] = f"/api/telephony/audio/{result['audio_filename']}"
        return result
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/voice/active")
def active_voice_calls():
    mic_calls = [
        {"call_id": cid, "status": "active", "source": "mic"}
        for cid in voice_sessions
    ]
    phone_calls = call_manager.list_active_calls()
    all_active = mic_calls + phone_calls
    return {"active_calls": all_active, "count": len(all_active)}


# ---------------------------------------------------------------------------
# Telephony Webhooks (Twilio Voice Call Forwarding Integration)
# ---------------------------------------------------------------------------


@app.post("/api/telephony/twilio/incoming")
async def twilio_incoming_call(request: Request):
    form = await _parse_form_urlencoded(request)
    call_sid = form.get("CallSid") or str(uuid.uuid4())
    caller_phone = form.get("From") or "Unknown"

    xml_response = telephony_manager.handle_incoming_call(
        call_sid=call_sid,
        caller_phone=caller_phone,
        request_base_url=str(request.base_url),
    )
    return Response(content=xml_response, media_type="application/xml")


@app.post("/api/telephony/twilio/gather")
async def twilio_gather_speech(request: Request, call_id: Optional[str] = None):
    form = await _parse_form_urlencoded(request)
    cid = call_id or form.get("CallSid") or str(uuid.uuid4())
    speech_result = form.get("SpeechResult") or ""
    caller_phone = form.get("From") or None

    xml_response = telephony_manager.handle_gather_speech(
        call_id=cid,
        speech_result=speech_result,
        request_base_url=str(request.base_url),
        caller_phone=caller_phone,
    )
    return Response(content=xml_response, media_type="application/xml")


@app.post("/api/telephony/twilio/reprompt")
async def twilio_reprompt(request: Request, call_id: Optional[str] = None):
    form = await _parse_form_urlencoded(request)
    cid = call_id or form.get("CallSid") or str(uuid.uuid4())

    xml_response = telephony_manager.handle_reprompt(
        call_id=cid,
        request_base_url=str(request.base_url),
    )
    return Response(content=xml_response, media_type="application/xml")


@app.post("/api/telephony/twilio/recording")
async def twilio_recording(request: Request, call_id: Optional[str] = None):
    form = await _parse_form_urlencoded(request)
    cid = call_id or form.get("CallSid") or str(uuid.uuid4())
    recording_url = form.get("RecordingUrl") or ""
    caller_phone = form.get("From") or None

    if not recording_url:
        xml_response = telephony_manager.handle_reprompt(cid, str(request.base_url))
        return Response(content=xml_response, media_type="application/xml")

    xml_response = telephony_manager.handle_recording(
        call_id=cid,
        recording_url=recording_url,
        request_base_url=str(request.base_url),
        caller_phone=caller_phone,
    )
    return Response(content=xml_response, media_type="application/xml")


@app.post("/api/telephony/twilio/status")
async def twilio_call_status(request: Request):
    form = await _parse_form_urlencoded(request)
    call_sid = form.get("CallSid") or ""
    call_status = form.get("CallStatus") or ""
    if not call_sid:
        return {"status": "ignored"}
    return telephony_manager.handle_call_status(call_sid, call_status)


@app.websocket("/api/telephony/exotel/stream")
async def exotel_voicebot_stream(websocket: WebSocket):
    raw_rate = websocket.query_params.get("sample-rate", "8000")
    try:
        sample_rate = int(raw_rate)
    except ValueError:
        sample_rate = 8000
    await telephony_manager.handle_exotel_stream(websocket, sample_rate=sample_rate)


@app.api_route("/api/telephony/exotel/passthru", methods=["GET", "POST"])
def exotel_passthru(request: Request):
    call_sid = request.query_params.get("CallSid") or str(uuid.uuid4())
    caller_phone = (
        request.query_params.get("CallFrom")
        or request.query_params.get("From")
        or "Unknown"
    )
    call_manager.get_or_create_call(
        call_id=call_sid,
        caller_phone=caller_phone,
        source="exotel",
    )
    return PlainTextResponse("OK", status_code=200)


@app.get("/api/telephony/audio/{filename}")
def get_telephony_audio(filename: str):
    output_dir = (PROJECT_ROOT / "data" / "call_audio" / "output").resolve()
    target = (output_dir / filename).resolve()
    if target.parent != output_dir or not target.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(path=str(target), media_type="audio/mpeg")


@app.post("/api/telephony/simulate")
def simulate_phone_call(payload: TelephonySimulateRequest):
    """Simulate a forwarded phone call turn (for testing without Twilio)."""
    cid = payload.call_id or str(uuid.uuid4())
    call_manager.get_or_create_call(
        call_id=cid,
        caller_phone=payload.caller_phone,
        source="simulated_phone",
    )
    result = call_manager.process_caller_speech(
        call_id=cid,
        caller_text=payload.message,
        async_alert=False,
    )
    result["audio_url"] = f"/api/telephony/audio/{result['audio_filename']}"
    return result


# ---------------------------------------------------------------------------
# Call Logs & History
# ---------------------------------------------------------------------------


@app.get("/api/calls")
def get_calls():
    return database.get_call_history()


@app.get("/api/calls/{call_id}")
def get_call_details(call_id: str):
    call_info = database.get_call(call_id)
    conversation = database.get_conversation(call_id)

    if call_info is None and not conversation:
        raise HTTPException(status_code=404, detail="Call not found")

    return {
        "call": call_info,
        "turns": conversation,
    }
