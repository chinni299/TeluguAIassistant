# Urgent keywords across Telugu Unicode, Tenglish (transliterated), and English.
URGENT_WORDS = [
    # Telugu
    "అర్జెంట్",
    "అర్జెంటు",
    "అర్జంట్",
    "అర్జెంట్గా",
    "అజ్యంటి",
    "అజెంట్",
    "అజ్జెంట్",
    "అత్యవసరం",
    "అత్యవసర",
    "ఎమర్జెన్సీ",
    "ఎమర్జెంసీ",
    "ఎమర్జెన్సి",
    "వెంటనే",
    "తొందరగా",
    "త్వరగా",
    "ప్రమాదం",
    "యాక్సిడెంట్",
    "ఆసుపత్రి",
    "హాస్పిటల్",
    "ప్రాణాపాయం",
    "అవసరం ఉంది వెంటనే",
    # Tenglish & English
    "urgent",
    "urgently",
    "arjent",
    "arjentga",
    "argnt",
    "emergency",
    "emargency",
    "immediately",
    "asap",
    "accident",
    "hospital",
    "ventane",
    "atyavasaram",
    "pramadam",
    "critical",
]


def is_urgent(text: str) -> bool:
    """Return True if the caller text indicates urgency or emergency."""
    if not text:
        return False
    normalized = text.lower().strip()
    return any(word.lower() in normalized for word in URGENT_WORDS)


def matched_urgent_keywords(text: str) -> list[str]:
    """Return list of urgent keywords detected in the text."""
    if not text:
        return []
    normalized = text.lower().strip()
    return [word for word in URGENT_WORDS if word.lower() in normalized]
