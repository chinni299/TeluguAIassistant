import threading
import uuid
from pathlib import Path

import soundfile as sf

from app.config import PROJECT_ROOT, settings
from app.conversation.conversation_manager import ConversationManager
from app.conversation.notifier import send_urgent_alert
from app.database.db_manager import DatabaseManager
from app.voice.audio_player import AudioPlayer
from app.voice.audio_stream import AudioStream
from app.voice.speech_to_text import transcribe
from app.voice.text_to_speech import synthesize


class CallHandler:
    """Handles local microphone/speaker AI calls with barge-in, DB logging, and urgent alerts."""

    def __init__(self, caller_phone: str | None = None):
        self.call_id = str(uuid.uuid4())
        self.caller_phone = caller_phone
        self.conversation = ConversationManager(
            call_id=self.call_id,
            caller_phone=caller_phone,
            owner_name=settings.owner_name,
        )
        # Keep self.brain alias for compatibility with existing scripts/tests
        self.brain = self.conversation.brain
        self.database = DatabaseManager()

        self.audio_stream = AudioStream()
        self.audio_player = AudioPlayer()

        self.input_dir = PROJECT_ROOT / "data" / "call_audio" / "input"
        self.output_dir = PROJECT_ROOT / "data" / "call_audio" / "output"
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.turn_count = 0
        self.running = False
        self._listen_thread = None
        self._lock = threading.Lock()

        self.database.start_call(self.call_id, caller_phone=caller_phone)

    def process_text(self, text: str, reply_path: str | None = None):
        text = (text or "").strip()
        if not text:
            return None

        self.turn_count += 1

        self.database.add_turn(
            call_id=self.call_id,
            turn_number=self.turn_count * 2 - 1,
            role="caller",
            message=text,
        )

        result = self.conversation.process_caller_text(text)

        self.database.add_turn(
            call_id=self.call_id,
            turn_number=self.turn_count * 2,
            role="assistant",
            message=result.reply,
        )

        # Dispatch urgent alert immediately in background without blocking voice reply
        if result.newly_urgent:
            notification = self.conversation.format_urgent_alert(text, result.reply)
            send_urgent_alert(notification, async_dispatch=True)
            self.conversation.mark_urgent_alert_sent()
            self.database.mark_urgent(
                self.call_id,
                relationship=result.relation_label or result.relationship,
                caller_name=result.caller_name,
            )

        audio_path = (
            Path(reply_path)
            if reply_path
            else self.output_dir / f"{self.call_id}_{self.turn_count}.mp3"
        )
        synthesize(result.reply, str(audio_path))

        return {
            "call_id": self.call_id,
            "caller_text": text,
            "assistant_reply": result.reply,
            "audio_path": str(audio_path),
            "is_urgent": result.is_urgent,
            "relationship": result.relationship,
            "caller_name": result.caller_name,
        }

    def process_audio(self, audio_path: str, reply_path: str | None = None):
        caller_text = transcribe(audio_path)
        if not caller_text:
            return None
        return self.process_text(caller_text, reply_path=reply_path)

    def handle_audio(
        self,
        audio_path: str,
        reply_path: str = "data/call_audio/reply.mp3",
    ):
        """Compatibility helper returning (caller_text, reply_text, audio_path)."""
        result = self.process_audio(audio_path, reply_path=reply_path)
        if result is None:
            repeat = "క్షమించండి, మీ మాట సరిగ్గా వినిపించలేదు. దయచేసి మళ్ళీ చెప్పండి."
            synthesize(repeat, reply_path)
            return "", repeat, reply_path
        return result["caller_text"], result["assistant_reply"], result["audio_path"]

    def _monitor_barge_in(self):
        consecutive_speech = 0
        required_frames = 6

        while self.running and self.audio_player.is_playing:
            frame = self.audio_stream.get_frame(timeout=0.2)
            if frame is None:
                continue

            if self.audio_stream.detect_speech(frame):
                consecutive_speech += 1
            else:
                consecutive_speech = 0

            if consecutive_speech >= required_frames:
                self.audio_player.stop()
                return

    def _speak(self, audio_path: str):
        self.audio_player.play(audio_path, blocking=False)
        self._monitor_barge_in()

    def listen_and_process(self):
        if not self.audio_stream.running:
            self.audio_stream.start()

        # Greet caller respectfully when answering
        try:
            greeting = self.conversation.get_greeting()
            self.database.add_turn(
                call_id=self.call_id,
                turn_number=0,
                role="assistant",
                message=greeting,
            )
            greet_path = self.output_dir / f"{self.call_id}_greeting.mp3"
            synthesize(greeting, str(greet_path))
            if self.running:
                self._speak(str(greet_path))
        except Exception as exc:
            print(f"Greeting playback error: {exc}")

        while self.running:
            audio = self.audio_stream.wait_for_speech(timeout=30)
            if audio is None or not self.running:
                continue

            input_path = self.input_dir / f"{self.call_id}_{self.turn_count + 1}.wav"
            sf.write(
                str(input_path),
                audio,
                self.audio_stream.sample_rate,
                subtype="PCM_16",
            )

            try:
                result = self.process_audio(str(input_path))
                if result and self.running:
                    self._speak(result["audio_path"])
            except Exception as exc:
                print(f"Call processing error: {exc}")

    def start_listening(self):
        with self._lock:
            if self.running:
                return

            self.running = True
            self.audio_stream.start()
            self._listen_thread = threading.Thread(
                target=self.listen_and_process,
                daemon=True,
            )
            self._listen_thread.start()

    def end_call(self):
        self.running = False
        self.audio_player.stop()
        self.audio_stream.stop()

        if self._listen_thread and self._listen_thread.is_alive():
            self._listen_thread.join(timeout=3)

        summary = self.conversation.format_call_summary()
        self.database.end_call(
            call_id=self.call_id,
            caller_name=self.brain.caller_name,
            requested_time=self.brain.requested_time,
            callback_requested=self.brain.callback_requested,
            caller_phone=self.caller_phone,
            relationship=self.brain.relation_label or self.brain.relationship,
            is_urgent=self.conversation.is_call_urgent,
            summary=summary,
        )

        has_caller_turns = any(
            t["role"] == "caller" for t in self.conversation.turns
        )
        if (
            settings.send_call_summary
            and has_caller_turns
            and not self.conversation.urgent_alert_sent
        ):
            send_urgent_alert(summary, async_dispatch=True)

    def get_call_id(self):
        return self.call_id
