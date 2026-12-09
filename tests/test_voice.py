from app.voice.speech_to_text import transcribe
from app.brain.llm_engine import LLMEngine

text = transcribe("data/call_audio/test.m4a")
print("Caller said:", text)

engine = LLMEngine()
reply = engine.get_reply(text)
print("Assistant reply:", reply)