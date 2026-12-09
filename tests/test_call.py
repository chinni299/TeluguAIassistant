from app.conversation.call_handler import CallHandler

handler = CallHandler()
caller, reply, path = handler.handle_audio("data/call_audio/test.m4a")
print("Caller said:", caller)
print("Assistant reply:", reply)
print("Voice saved:", path)
