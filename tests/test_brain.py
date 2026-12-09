from app.brain.llm_engine import LLMEngine

engine = LLMEngine()
print(engine.get_reply("నమస్కారం, మీ పేరు ఏమిటి?"))
print(engine.get_reply("నాకు రేపు అపాయింట్మెంట్ కావాలి"))