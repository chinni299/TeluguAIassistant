import hashlib
import logging
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.config import PROJECT_ROOT, settings
from app.conversation.conversation_manager import ConversationManager
from app.conversation.notifier import send_urgent_alert
from app.database.db_manager import DatabaseManager
from app.voice.text_to_speech import synthesize

logger = logging.getLogger(__name__)


@dataclass
class CallSession:
    call_id: str
    conversation: ConversationManager
    caller_phone: Optional[str] = None
    source: str = "phone"
    turn_count: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class CallManager:
    """Coordinates active phone/voice calls, DB logging, TTS generation, and urgent alerts."""

    def __init__(self, database: Optional[DatabaseManager] = None):
        self.database = database or DatabaseManager()
        self.output_dir = PROJECT_ROOT / "data" / "call_audio" / "output"
        self.cache_dir = PROJECT_ROOT / "data" / "call_audio" / "cache"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, CallSession] = {}
        self._lock = threading.Lock()

    def create_call(
        self,
        call_id: Optional[str] = None,
        caller_phone: Optional[str] = None,
        source: str = "phone",
    ) -> CallSession:
        cid = call_id or str(uuid.uuid4())
        with self._lock:
            if cid in self._sessions:
                return self._sessions[cid]

            conversation = ConversationManager(
                call_id=cid,
                caller_phone=caller_phone,
                owner_name=settings.owner_name,
            )
            session = CallSession(
                call_id=cid,
                conversation=conversation,
                caller_phone=caller_phone,
                source=source,
            )
            self._sessions[cid] = session

        self.database.start_call(cid, caller_phone=caller_phone)
        logger.info("Started %s call %s (from=%s)", source, cid, caller_phone)
        return session

    def get_or_create_call(
        self,
        call_id: str,
        caller_phone: Optional[str] = None,
        source: str = "phone",
    ) -> CallSession:
        with self._lock:
            existing = self._sessions.get(call_id)
        if existing is not None:
            return existing
        return self.create_call(call_id=call_id, caller_phone=caller_phone, source=source)

    def get_call(self, call_id: str) -> Optional[CallSession]:
        with self._lock:
            return self._sessions.get(call_id)

    def get_opening_greeting(self, call_id: str) -> tuple[str, str]:
        session = self.get_or_create_call(call_id)
        with session.lock:
            greeting = session.conversation.get_greeting()
            self.database.add_turn(
                call_id=call_id,
                turn_number=0,
                role="assistant",
                message=greeting,
            )
            cached = self.cache_dir / "greeting.mp3"
            filename = f"{call_id}_greeting.mp3"
            audio_path = self.output_dir / filename
            if cached.exists() and cached.stat().st_size > 0:
                audio_path.write_bytes(cached.read_bytes())
            else:
                synthesize(greeting, str(cached))
                if cached.exists():
                    audio_path.write_bytes(cached.read_bytes())
                else:
                    synthesize(greeting, str(audio_path))
            return greeting, filename

    def process_caller_speech(
        self,
        call_id: str,
        caller_text: str,
        async_alert: bool = True,
    ) -> dict:
        session = self.get_or_create_call(call_id)
        text = (caller_text or "").strip()
        if not text:
            raise ValueError("Caller text is empty.")

        with session.lock:
            session.turn_count += 1
            turn_idx = session.turn_count

            self.database.add_turn(
                call_id=call_id,
                turn_number=turn_idx * 2 - 1,
                role="caller",
                message=text,
            )

            result = session.conversation.process_caller_text(text)

            self.database.add_turn(
                call_id=call_id,
                turn_number=turn_idx * 2,
                role="assistant",
                message=result.reply,
            )

            if result.newly_urgent:
                alert_msg = session.conversation.format_urgent_alert(text, result.reply)
                send_urgent_alert(alert_msg, async_dispatch=async_alert)
                session.conversation.mark_urgent_alert_sent()
                self.database.mark_urgent(
                    call_id,
                    relationship=result.relation_label or result.relationship,
                    caller_name=result.caller_name,
                )

            filename = f"{call_id}_{turn_idx}.mp3"
            audio_path = self.output_dir / filename
            reply_hash = hashlib.sha1(result.reply.encode("utf-8")).hexdigest()[:16]
            cached_reply = self.cache_dir / f"{reply_hash}.mp3"
            if cached_reply.exists() and cached_reply.stat().st_size > 0:
                audio_path.write_bytes(cached_reply.read_bytes())
            else:
                synthesize(result.reply, str(cached_reply))
                if cached_reply.exists():
                    audio_path.write_bytes(cached_reply.read_bytes())
                else:
                    synthesize(result.reply, str(audio_path))

            should_hangup = any(
                w in text.lower()
                for w in ("ధన్యవాదాలు", "థ్యాంక్స్", "బై", "bye", "thank you", "thanks")
            )

            return {
                "call_id": call_id,
                "caller_text": text,
                "assistant_reply": result.reply,
                "audio_filename": filename,
                "audio_path": str(audio_path),
                "is_urgent": result.is_urgent,
                "newly_urgent": result.newly_urgent,
                "caller_name": result.caller_name,
                "relationship": result.relationship,
                "relation_label": result.relation_label,
                "should_hangup": should_hangup,
            }

    def generate_prompt_audio(self, call_id: str, tag: str, text: str) -> str:
        filename = f"{call_id}_{tag}.mp3"
        audio_path = self.output_dir / filename
        synthesize(text, str(audio_path))
        return filename

    def end_call(self, call_id: str, notify_summary: bool = True) -> Optional[dict]:
        with self._lock:
            session = self._sessions.pop(call_id, None)

        if session is None:
            return None

        summary = session.conversation.format_call_summary()
        brain = session.conversation.brain

        self.database.end_call(
            call_id=call_id,
            caller_name=brain.caller_name,
            requested_time=brain.requested_time,
            callback_requested=brain.callback_requested,
            caller_phone=session.caller_phone,
            relationship=brain.relation_label or brain.relationship,
            is_urgent=session.conversation.is_call_urgent,
            summary=summary,
        )

        has_caller_turns = any(
            t["role"] == "caller" for t in session.conversation.turns
        )
        if (
            notify_summary
            and settings.send_call_summary
            and has_caller_turns
            and not session.conversation.urgent_alert_sent
        ):
            send_urgent_alert(summary, async_dispatch=True)

        return {
            "call_id": call_id,
            "caller_phone": session.caller_phone,
            "caller_name": brain.caller_name,
            "relationship": brain.relation_label or brain.relationship,
            "is_urgent": session.conversation.is_call_urgent,
            "summary": summary,
        }

    def list_active_calls(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "call_id": cid,
                    "caller_phone": s.caller_phone,
                    "source": s.source,
                    "turns": s.turn_count,
                    "is_urgent": s.conversation.is_call_urgent,
                }
                for cid, s in self._sessions.items()
            ]
