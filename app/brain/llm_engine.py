import logging
import re
from typing import Optional

import httpx

from app.config import settings
from app.conversation.urgency import is_urgent

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are Naidu's respectful Telugu AI phone call assistant. "
    "Naidu is currently busy. Always speak politely and respectfully in simple Telugu. "
    "Keep replies short (1-2 sentences) suitable for a phone call, and never invent facts."
)

# Relationship detection patterns (Telugu Unicode + Tenglish + English)
RELATION_RULES = [
    (
        "mother",
        "అమ్మగారు",
        (
            "అమ్మగారు",
            "అమ్మని",
            "అమ్మ మాట్లాడుతున్నాను",
            "మా అమ్మ",
            "మమ్మీ",
            "అమ్మ",
            "amma",
            "mom",
            "mother",
            "mummy",
        ),
    ),
    (
        "father",
        "నాన్నగారు",
        (
            "నాన్నగారు",
            "నాన్నని",
            "నాన్న మాట్లాడుతున్నాను",
            "నాన్న",
            "డాడీ",
            "nanna",
            "dad",
            "father",
            "daddy",
        ),
    ),
    (
        "sister",
        "అక్క గారు",
        (
            "అక్కయ్య",
            "అక్కని",
            "అక్క గారు",
            "అక్క",
            "చెల్లి",
            "చెల్లెలు",
            "సిస్టర్",
            "akka",
            "chelli",
            "sister",
        ),
    ),
    (
        "brother",
        "అన్నగారు",
        (
            "అన్నయ్య",
            "అన్నని",
            "అన్నగారు",
            "అన్న",
            "తమ్ముడు",
            "బ్రదర్",
            "anna",
            "annayya",
            "thammudu",
            "brother",
        ),
    ),
    (
        "lover",
        "సన్నిహితులు",
        (
            "లవర్",
            "గర్ల్ ఫ్రెండ్",
            "గర్ల్‌ఫ్రెండ్",
            "ప్రియురాలు",
            "ప్రేయసి",
            "భార్య",
            "వైఫ్",
            "బంగారం",
            "లవ్",
            "lover",
            "girlfriend",
            "girl friend",
            "gf",
            "wife",
            "partner",
        ),
    ),
    (
        "friend",
        "ఫ్రెండ్",
        (
            "ఫ్రెండ్",
            "ఫ్రెండు",
            "స్నేహితుడు",
            "స్నేహితురాలు",
            "దోస్త్",
            "మిత్రుడు",
            "క్లాస్‌మేట్",
            "రూమ్‌మేట్",
            "friend",
            "frnd",
            "frnds",
            "friends",
            "dost",
            "buddy",
        ),
    ),
    (
        "colleague",
        "ఆఫీస్ సహోద్యోగి",
        (
            "ఆఫీస్",
            "కొలీగ్",
            "మేనేజర్",
            "బాస్",
            "సార్",
            "office",
            "colleague",
            "manager",
            "boss",
            "sir",
        ),
    ),
]


class LLMEngine:
    """Telugu-first respectful phone call conversation engine with per-call memory."""

    def __init__(self, owner_name: str = "నాయుడు"):
        self.owner_name = owner_name
        self.history: list[dict[str, str]] = []
        self.caller_name: Optional[str] = None
        self.relationship: Optional[str] = None
        self.relation_label: Optional[str] = None
        self.requested_time: Optional[str] = None
        self.caller_message_summary: Optional[str] = None
        self.callback_requested: bool = False
        self.urgent_sent: bool = False
        self.asked_family_wellbeing: bool = False
        self.relation_greeted: bool = False
        self.greeting_sent: bool = False

    def get_greeting(self) -> str:
        """Initial greeting when the AI assistant picks up a call while Naidu is busy."""
        self.greeting_sent = True
        return (
            f"నమస్కారం అండి! నేను {self.owner_name} గారి AI అసిస్టెంట్‌ని. "
            f"ఆయన ప్రస్తుతం బిజీగా ఉన్నారు. "
            f"మీరు ఎవరు మాట్లాడుతున్నారు, {self.owner_name} గారికి ఏమవుతారో చెప్తారా?"
        )

    def _extract_relationship(self, text: str) -> Optional[tuple[str, str]]:
        lower = text.lower()
        for rel_key, rel_label, keywords in RELATION_RULES:
            for kw in keywords:
                if kw.isascii():
                    if re.search(rf"\b{re.escape(kw)}\b", lower):
                        if rel_key == "sister" and kw in ("చెల్లి", "చెల్లెలు", "chelli"):
                            return "sister", "చెల్లి"
                        return rel_key, rel_label
                else:
                    if kw in text:
                        if rel_key == "sister" and kw in ("చెల్లి", "చెల్లెలు"):
                            return "sister", "చెల్లి"
                        return rel_key, rel_label
        return None

    def _remember_details(self, text: str) -> None:
        text = text.strip()

        name_questions = (
            "నా పేరు ఏమిటి",
            "నా పేరేంటి",
            "నా పేరు ఏంటి",
        )
        is_name_question = any(q in text for q in name_questions)

        if not is_name_question:
            name_match = re.search(r"నా పేరు\s+([^,.!?]+)", text)
            if name_match:
                candidate = name_match.group(1).strip()
                if candidate and candidate not in ("ఏమిటి", "ఏంటి"):
                    self.caller_name = candidate

            if not self.caller_name:
                eng_name = re.search(
                    r"(?:my name is|this is|i am|nenu)\s+([A-Za-z]+)",
                    text,
                    flags=re.IGNORECASE,
                )
                if eng_name:
                    candidate = eng_name.group(1).strip()
                    skip = {
                        "amma",
                        "mom",
                        "mother",
                        "akka",
                        "sister",
                        "friend",
                        "frnd",
                        "lover",
                        "calling",
                        "urgent",
                    }
                    if candidate.lower() not in skip:
                        self.caller_name = candidate.title()

        speaking_match = re.search(r"నేను\s+([^,.!?]+?)\s+మాట్లాడుతున్నాను", text)
        if speaking_match and not self.caller_name:
            candidate = speaking_match.group(1).strip()
            non_name_tokens = (
                "అమ్మ",
                "నాన్న",
                "అక్క",
                "చెల్లి",
                "అన్న",
                "తమ్ముడు",
                "ఫ్రెండ్",
                "స్నేహితు",
                "లవర్",
                "దగ్గర",
                "వాళ్ళ",
                "నాయుడు",
                "బ్రదర్",
                "సిస్టర్",
            )
            if (
                len(candidate.split()) <= 2
                and not any(tok in candidate for tok in non_name_tokens)
            ):
                self.caller_name = candidate

        detected_rel = self._extract_relationship(text)
        if detected_rel:
            new_rel, new_label = detected_rel
            if self.relationship != new_rel:
                self.relation_greeted = False
            self.relationship = new_rel
            self.relation_label = new_label

        time_match = re.search(
            r"(?:(?:ఈ రోజు|ఈరోజు|రేపు|ఎల్లుండి)\s*)?"
            r"(?:(?:ఉదయం|మధ్యాహ్నం|సాయంత్రం)\s*)?"
            r"\d{1,2}(?::\d{2})?\s*(?:గంటలకు|గంటలకి)?",
            text,
        )
        if time_match:
            self.requested_time = time_match.group(0).strip()

        if any(
            phrase in text.lower()
            for phrase in ("తిరిగి కాల్", "మళ్ళీ కాల్", "మళ్లీ కాల్", "call back", "callback")
        ):
            self.callback_requested = True

        # Capture meaningful message summary beyond a short greeting
        if len(text) > 8 and not any(
            text.strip().lower() == g for g in ("హలో", "హాయ్", "నమస్కారం", "hello", "hi")
        ):
            self.caller_message_summary = text

    def _build_relation_reply(self, urgent: bool) -> Optional[str]:
        if not self.relationship:
            return None

        if self.relationship == "mother":
            if urgent:
                return (
                    f"అమ్మగారు నమస్కారం! ఇది అత్యవసర విషయం అని అర్థమైంది. "
                    f"నేను {self.owner_name} గారికి వెంటనే మెసేజ్ ద్వారా తెలియజేశాను, "
                    "ఆయన మీకు వెంటనే కాల్ చేస్తారు అమ్మగారు."
                )
            if not self.relation_greeted:
                self.relation_greeted = True
                return (
                    f"అమ్మగారు నమస్కారం! ఎలా ఉన్నారు? ఏమైనా అత్యవసరమా అమ్మగారు? "
                    f"చెప్పండి, నేను {self.owner_name} గారికి వెంటనే చెప్తాను."
                )
            return (
                f"సరే అమ్మగారు, మీరు చెప్పిన విషయం నేను {self.owner_name} గారికి "
                "వెంటనే తెలియజేస్తాను. ఆయన ఖాళీ అవ్వగానే మీకు కాల్ చేస్తారు."
            )

        if self.relationship == "father":
            if urgent:
                return (
                    f"నాన్నగారు నమస్కారం! ఇది అత్యవసర విషయం అని అర్థమైంది. "
                    f"నేను {self.owner_name} గారికి వెంటనే మెసేజ్ పంపాను, "
                    "ఆయన మీకు వెంటనే కాల్ చేస్తారు నాన్నగారు."
                )
            if not self.relation_greeted:
                self.relation_greeted = True
                return (
                    f"నాన్నగారు నమస్కారం! ఎలా ఉన్నారు? ఏమైనా అత్యవసరమా? "
                    f"చెప్పండి నాన్నగారు, నేను {self.owner_name} గారికి వెంటనే తెలియజేస్తాను."
                )
            return (
                f"సరే నాన్నగారు, మీరు చెప్పిన విషయాన్ని {self.owner_name} గారికి "
                "తప్పకుండా తెలియజేస్తాను."
            )

        if self.relationship == "sister":
            label = self.relation_label or "అక్క గారు"
            if urgent:
                return (
                    f"{label} నమస్కారం! ఏమైనా అత్యవసరంగా మాట్లాడాలా? "
                    f"నేను {self.owner_name} గారికి వెంటనే మెసేజ్ ద్వారా తెలియజేశాను, "
                    "ఆయన త్వరలోనే మీకు కాల్ చేస్తారు."
                )
            if not self.relation_greeted:
                self.relation_greeted = True
                self.asked_family_wellbeing = True
                return (
                    f"{label} నమస్కారం! ఎలా ఉన్నారు? పిల్లలు ఎలా ఉన్నారు, అందరూ బాగున్నారా? "
                    f"ఏమైనా అత్యవసరంగా మాట్లాడాలా చెప్పండి, నేను {self.owner_name} గారికి వెంటనే చెప్తాను."
                )
            return (
                f"సరే {label}, మీరు చెప్పిన విషయం నేను {self.owner_name} గారికి "
                "తప్పకుండా తెలియజేస్తాను. ఆయన ఖాళీ అవ్వగానే మీకు కాల్ చేస్తారు."
            )

        if self.relationship == "brother":
            if urgent:
                return (
                    f"అన్నగారు నమస్కారం! మీ అత్యవసర విషయాన్ని {self.owner_name} గారికి "
                    "వెంటనే తెలియజేశాను. ఆయన త్వరలోనే మీకు కాల్ చేస్తారు."
                )
            if not self.relation_greeted:
                self.relation_greeted = True
                return (
                    f"నమస్కారం అన్నగారు! ఎలా ఉన్నారు? ఏమైనా అత్యవసరంగా మాట్లాడాలా? "
                    f"చెప్పండి, నేను {self.owner_name} గారికి వెంటనే తెలియజేస్తాను."
                )
            return (
                f"సరే అన్నగారు, మీ విషయాన్ని నేను {self.owner_name} గారికి తెలియజేస్తాను."
            )

        if self.relationship == "friend":
            if self.caller_name:
                if urgent:
                    return (
                        f"నమస్కారం {self.caller_name} గారు! ఇది అర్జెంట్ విషయం కాబట్టి "
                        f"{self.owner_name} గారికి వెంటనే మెసేజ్ పంపాను. "
                        "ఆయన వీలైనంత త్వరగా మీకు కాల్ చేస్తారు."
                    )
                self.relation_greeted = True
                return (
                    f"నమస్కారం {self.caller_name} గారు! మీరు కాల్ చేసిన విషయాన్ని "
                    f"నేను {self.owner_name} గారికి తప్పకుండా తెలియజేస్తాను. "
                    "ఆయన ఖాళీ అవ్వగానే మీకు కాల్ చేస్తారు."
                )
            self.relation_greeted = True
            return (
                f"నమస్కారం అండి! మీరు {self.owner_name} గారి ఫ్రెండ్ అని తెలిసింది. "
                "దయచేసి మీ పేరు ఏమిటో చెప్తారా? నేను మీ పేరు మరియు విషయాన్ని "
                f"{self.owner_name} గారికి తెలియజేస్తాను."
            )

        if self.relationship == "lover":
            name_part = f" {self.caller_name} గారు" if self.caller_name else ""
            if urgent:
                return (
                    f"నమస్కారం{name_part}! మీరు చెప్పిన అత్యవసర విషయాన్ని "
                    f"నేను {self.owner_name} గారికి వెంటనే తెలియజేశాను. "
                    "ఆయన వీలైనంత త్వరగా మీకు కాల్ చేస్తారు."
                )
            self.relation_greeted = True
            return (
                f"నమస్కారం{name_part} అండి! {self.owner_name} గారు ప్రస్తుతం కొంచెం బిజీగా ఉన్నారు. "
                "మీరు చెప్పాలనుకున్న విషయం చెప్తే, నేను గౌరవంగా ఆయనకు వెంటనే తెలియజేస్తాను. "
                "ఆయన త్వరలోనే మీకు కాల్ చేస్తారు."
            )

        if self.relationship == "colleague":
            name_part = f" {self.caller_name} గారు" if self.caller_name else ""
            if urgent:
                return (
                    f"నమస్కారం{name_part}! మీ అత్యవసర విషయాన్ని {self.owner_name} గారికి "
                    "వెంటనే మెసేజ్ ద్వారా తెలియజేశాను."
                )
            self.relation_greeted = True
            return (
                f"నమస్కారం{name_part} అండి! {self.owner_name} గారు ప్రస్తుతం బిజీగా ఉన్నారు. "
                "దయచేసి మీ పేరు మరియు విషయం చెప్తే నేను వెంటనే ఆయనకు తెలియజేస్తాను."
            )

        return None

    def _try_ollama_fallback(self, text: str) -> Optional[str]:
        if not getattr(settings, "use_ollama_fallback", False):
            return None
        try:
            messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self.history[-6:]
            response = httpx.post(
                f"{settings.ollama_base_url.rstrip('/')}/api/chat",
                json={
                    "model": settings.ollama_model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.3},
                },
                timeout=8.0,
            )
            response.raise_for_status()
            content = response.json().get("message", {}).get("content", "").strip()
            return content or None
        except Exception as exc:
            logger.debug("Ollama fallback unavailable: %s", exc)
            return None

    def get_reply(self, telugu_text: str) -> str:
        text = (telugu_text or "").strip()

        if not text:
            raise ValueError("Caller message is empty.")

        prev_relationship = self.relationship
        prev_name = self.caller_name
        self._remember_details(text)
        self.history.append({"role": "user", "content": text})

        urgent = is_urgent(text)

        # 1. Caller asks their own name
        if any(q in text for q in ("నా పేరు ఏమిటి", "నా పేరేంటి", "నా పేరు ఏంటి")):
            if self.caller_name:
                reply = f"మీ పేరు {self.caller_name} గారు."
            else:
                reply = "మీ పేరు ఇంకా నాకు తెలియదు అండి. దయచేసి మీ పేరు చెప్తారా?"

        # 2. Caller asks the requested time
        elif "ఎప్పుడు మాట్లాడాలి" in text or "ఏ సమయానికి" in text:
            if self.requested_time:
                reply = (
                    f"మీరు {self.requested_time} "
                    f"{self.owner_name} గారితో మాట్లాడాలనుకుంటున్నారు."
                )
            else:
                reply = "మీరు ఏ రోజు, ఏ సమయంలో మాట్లాడాలనుకుంటున్నారు అండి?"

        # 3. Caller asks who the assistant is or why assistant is speaking
        elif any(
            q in text
            for q in ("మీరు ఎవరు", "ఎవరండి", "ఎందుకు మాట్లాడారు", "ఎందుకు మాట్లాడుతున్నారు", "మీరు ఎందుకు")
        ):
            reply = (
                f"{self.owner_name} గారు ప్రస్తుతం ఫోన్ ఎత్తలేని బిజీలో ఉన్నారు అండి, "
                "అందుకే నేను ఆయన AI అసిస్టెంట్‌గా కాల్ లిఫ్ట్ చేశాను. "
                f"మీరు ఎవరు మాట్లాడుతున్నారు, {self.owner_name} గారికి ఏమవుతారో చెప్తారా?"
            )

        # 4. Caller asks where Naidu is
        elif "ఎక్కడ ఉన్నారు" in text or "ఎక్కడున్నారు" in text:
            reply = (
                f"{self.owner_name} గారు ప్రస్తుతం కొంచెం బిజీగా ఉన్నారు, ఎక్కడ ఉన్నారో నాకు తెలియదు అండి. "
                "మీరు చెప్పిన విషయాన్ని నేను ఆయనకు వెంటనే తెలియజేస్తాను."
            )

        # 5. Money-related requests (never promise anything)
        elif any(word in text for word in ("డబ్బు", "రూపాయలు", "5000", "money")):
            reply = (
                f"ఆ విషయం గురించి నాకు నిర్ధారణగా తెలియదు అండి. "
                f"{self.owner_name} గారు మీతో మాట్లాడిన తర్వాతే స్పష్టత వస్తుంది."
            )

        # 6. Relationship newly detected or first relational response or urgent + known relation
        elif self.relationship and (
            not self.relation_greeted
            or self.relationship != prev_relationship
            or (self.relationship == "friend" and self.caller_name != prev_name)
            or urgent
        ):
            reply = self._build_relation_reply(urgent=urgent) or (
                f"సరే అండి, నేను {self.owner_name} గారికి తెలియజేస్తాను."
            )

        # 7. Urgent message (unknown relationship)
        elif urgent:
            if not self.urgent_sent:
                if self.caller_name:
                    reply = (
                        f"అర్థమైంది {self.caller_name} గారు! ఇది అత్యవసర విషయం కాబట్టి నేను "
                        f"{self.owner_name} గారికి వెంటనే మెసేజ్ ద్వారా తెలియజేశాను. "
                        "ఆయన వీలైనంత త్వరగా మీకు కాల్ చేస్తారు."
                    )
                else:
                    reply = (
                        "అర్థమైంది అండి! ఇది అత్యవసర విషయం కాబట్టి నేను "
                        f"{self.owner_name} గారికి వెంటనే మెసేజ్ ద్వారా తెలియజేశాను. "
                        "దయచేసి మీ పేరు చెప్తే ఇంకా వేగంగా ఆయనకు పంపిస్తాను."
                    )
            else:
                reply = (
                    f"మీ అత్యవసర విషయం ఇప్పటికే {self.owner_name} గారికి "
                    "తెలియజేశాను అండి. ఆయన త్వరలోనే మీకు కాల్ చేస్తారు."
                )

        # 8. Callback request
        elif any(
            phrase in text.lower()
            for phrase in ("తిరిగి కాల్", "మళ్ళీ కాల్", "మళ్లీ కాల్", "call back", "callback")
        ):
            name_part = f" {self.caller_name} గారు" if self.caller_name else ""
            reply = (
                f"సరే{name_part} అండి. మీకు తిరిగి కాల్ చేయమని "
                f"{self.owner_name} గారికి వెంటనే తెలియజేస్తాను."
            )

        # 9. Greeting / Hello check (never forget already-known caller or relationship!)
        elif any(word in text.lower() for word in ("నమస్కారం", "హలో", "హాయ్", "hello", "hi")):
            if self.caller_name:
                reply = (
                    f"నమస్కారం {self.caller_name} గారు! నేను వింటున్నాను. "
                    f"{self.owner_name} గారికి ఏం విషయం తెలియజేయాలి?"
                )
            elif self.relationship and self.relation_label:
                reply = (
                    f"హలో {self.relation_label}, నేను వింటున్నాను అండి. "
                    f"చెప్పండి, {self.owner_name} గారికి ఏం విషయం తెలియజేయాలి?"
                )
            elif self.greeting_sent:
                reply = (
                    "హలో అండి, నేను వింటున్నాను. "
                    f"దయచేసి మీ పేరు మరియు {self.owner_name} గారికి ఏమవుతారో చెప్తారా?"
                )
            else:
                reply = self.get_greeting()

        # 10. Appointment or meeting request
        elif "మాట్లాడాలి" in text or "అపాయింట్మెంట్" in text or "కలవాలి" in text:
            if self.requested_time:
                reply = (
                    f"సరే అండి. మీరు {self.requested_time} "
                    f"మాట్లాడాలనుకుంటున్నారు. ఈ విషయాన్ని "
                    f"{self.owner_name} గారికి తెలియజేస్తాను."
                )
            elif not self.relationship and not self.caller_name:
                reply = (
                    f"{self.owner_name} గారు ప్రస్తుతం బిజీగా ఉన్నారు అండి. "
                    f"దయచేసి మీరు ఎవరు మాట్లాడుతున్నారు, {self.owner_name} గారికి ఏమవుతారో చెప్తారా?"
                )
            else:
                reply = "సరే అండి, ఏ రోజు లేదా ఏ సమయంలో మాట్లాడాలనుకుంటున్నారో చెప్తారా?"

        # 11. Tiny filler sounds / short acknowledgements
        elif text.strip() in ("ఆ", "ఆఁ", "ఆఁ ఆఁ", "ఉమ్", "అవును", "హా", "uh", "um", "hmm"):
            reply = "చెప్పండి అండి, నేను వింటున్నాను."

        # 12. Closing / Thank you / Nothing else
        elif any(
            word in text.lower()
            for word in (
                "ధన్యవాదాలు",
                "థ్యాంక్స్",
                "సరే అండి",
                "బై",
                "bye",
                "thank",
                "పర్లేదు",
                "పలేదు",
                "ఏం లేదు",
                "చాలు",
                "nothing",
            )
        ) or text.strip() in ("లేదు", "నో", "no"):
            name_part = f" {self.caller_name} గారు" if self.caller_name else ""
            reply = (
                f"ధన్యవాదాలు{name_part}! మీ సమాచారం {self.owner_name} గారికి తెలియజేస్తాను. "
                "మంచిది అండి, నమస్కారం."
            )

        # 12. Default polite response (with optional Ollama fallback)
        else:
            ollama_reply = self._try_ollama_fallback(text)
            if ollama_reply:
                reply = ollama_reply
            elif not self.relationship and not self.caller_name:
                last_assistant = next(
                    (
                        item["content"]
                        for item in reversed(self.history)
                        if item["role"] == "assistant"
                    ),
                    "",
                )
                repeat_prompt = (
                    f"మీరు చెప్పింది విన్నాను అండి. {self.owner_name} గారికి పూర్తి సమాచారం "
                    f"ఇవ్వడానికి, దయచేసి మీ పేరు మరియు {self.owner_name} గారికి ఏమవుతారో చెప్తారా?"
                )
                if last_assistant == repeat_prompt:
                    reply = (
                        f"సరే అండి, నేను నోట్ చేసుకున్నాను. {self.owner_name} గారికి ఏదైనా "
                        "ముఖ్యమైన విషయం చెప్పాలంటే చెప్పండి, నేను వెంటనే తెలియజేస్తాను."
                    )
                else:
                    reply = repeat_prompt
            else:
                name_part = f" {self.caller_name} గారు" if self.caller_name else ""
                reply = (
                    f"సరే{name_part} అండి, మీరు చెప్పిన విషయాన్ని {self.owner_name} గారికి "
                    "తప్పకుండా తెలియజేస్తాను. ఇంకా ఏమైనా చెప్పాలా?"
                )

        if urgent:
            self.urgent_sent = True

        self.history.append({"role": "assistant", "content": reply})
        return reply


_default_engine = LLMEngine()


async def generate_response(user_message: str) -> str:
    return _default_engine.get_reply(user_message)
