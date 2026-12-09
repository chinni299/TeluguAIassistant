from dataclasses import dataclass, field
from typing import Optional

from app.brain.llm_engine import LLMEngine
from app.conversation.urgency import is_urgent, matched_urgent_keywords


@dataclass
class ConversationResult:
    reply: str
    is_urgent: bool
    newly_urgent: bool
    urgent_keywords: list[str] = field(default_factory=list)
    caller_name: Optional[str] = None
    relationship: Optional[str] = None
    relation_label: Optional[str] = None
    requested_time: Optional[str] = None
    callback_requested: bool = False


class ConversationManager:
    """Tracks caller identity, relationship, urgency, and conversation turns for one call."""

    def __init__(
        self,
        call_id: str,
        caller_phone: Optional[str] = None,
        owner_name: str = "నాయుడు",
    ):
        self.call_id = call_id
        self.caller_phone = caller_phone
        self.owner_name = owner_name
        self.brain = LLMEngine(owner_name=owner_name)
        self.turns: list[dict[str, str]] = []
        self.is_call_urgent = False
        self.urgent_alert_sent = False

    def get_greeting(self) -> str:
        greeting = self.brain.get_greeting()
        self.turns.append({"role": "assistant", "message": greeting})
        return greeting

    def process_caller_text(self, caller_text: str) -> ConversationResult:
        text = (caller_text or "").strip()
        if not text:
            raise ValueError("Caller text cannot be empty.")

        self.turns.append({"role": "caller", "message": text})

        urgent_now = is_urgent(text)
        keywords = matched_urgent_keywords(text) if urgent_now else []
        if urgent_now:
            self.is_call_urgent = True

        newly_urgent = urgent_now and not self.urgent_alert_sent

        reply = self.brain.get_reply(text)
        self.turns.append({"role": "assistant", "message": reply})

        return ConversationResult(
            reply=reply,
            is_urgent=urgent_now,
            newly_urgent=newly_urgent,
            urgent_keywords=keywords,
            caller_name=self.brain.caller_name,
            relationship=self.brain.relationship,
            relation_label=self.brain.relation_label,
            requested_time=self.brain.requested_time,
            callback_requested=self.brain.callback_requested,
        )

    def mark_urgent_alert_sent(self) -> None:
        self.urgent_alert_sent = True

    def format_urgent_alert(self, latest_caller_text: str, assistant_reply: str) -> str:
        lines = [
            f"🚨 అత్యవసర కాల్ (URGENT) - {self.owner_name} గారు!",
        ]
        if self.caller_phone:
            lines.append(f"📞 నంబర్: {self.caller_phone}")
        if self.brain.caller_name:
            lines.append(f"👤 పేరు: {self.brain.caller_name}")
        if self.brain.relation_label:
            lines.append(f"🤝 సంబంధం: {self.brain.relation_label}")
        if self.brain.requested_time:
            lines.append(f"🕒 సమయం: {self.brain.requested_time}")
        lines.append(f"💬 కాలర్ చెప్పింది: {latest_caller_text}")
        lines.append(f"🤖 AI సమాధానం: {assistant_reply}")
        return "\n".join(lines)

    def format_call_summary(self) -> str:
        caller_messages = [t["message"] for t in self.turns if t["role"] == "caller"]
        status_icon = "🚨 అత్యవసర కాల్" if self.is_call_urgent else "📞 మిస్డ్ కాల్ వివరాలు"
        lines = [
            f"{status_icon} - {self.owner_name} గారు",
        ]
        if self.caller_phone:
            lines.append(f"📞 నంబర్: {self.caller_phone}")
        if self.brain.caller_name:
            lines.append(f"👤 పేరు: {self.brain.caller_name}")
        if self.brain.relation_label:
            lines.append(f"🤝 సంబంధం: {self.brain.relation_label}")
        if self.brain.requested_time:
            lines.append(f"🕒 సమయం: {self.brain.requested_time}")
        if caller_messages:
            lines.append("💬 మాటలు:\n- " + "\n- ".join(caller_messages))
        return "\n".join(lines)
