import re

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from app.brain.glossary import PRE, POST

_MODEL = "facebook/nllb-200-distilled-1.3B"

_tokenizer = AutoTokenizer.from_pretrained(_MODEL)
_model = AutoModelForSeq2SeqLM.from_pretrained(_MODEL)


def _translate(text: str, src: str, tgt: str) -> str:
    if not text.strip():
        return ""
    _tokenizer.src_lang = src
    inputs = _tokenizer(text, return_tensors="pt")
    output = _model.generate(
        **inputs,
        forced_bos_token_id=_tokenizer.convert_tokens_to_ids(tgt),
        max_new_tokens=200,
    )
    return _tokenizer.batch_decode(output, skip_special_tokens=True)[0]


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def telugu_to_english(text: str) -> str:
    return _translate(text, "tel_Telu", "eng_Latn")


def english_to_telugu(text: str) -> str:
    for pattern, replacement in PRE:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    sentences = [_translate(s, "eng_Latn", "tel_Telu") for s in _split_sentences(text)]
    result = " ".join(sentences)

    for wrong, correct in sorted(POST, key=lambda p: len(p[0]), reverse=True):
        result = result.replace(wrong, correct)

    result = re.sub(r"గారు(\s*గారు)+", "గారు", result)
    return result