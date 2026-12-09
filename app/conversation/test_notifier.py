from app.conversation.notifier import send_telegram

ok = send_telegram("🚨 URGENT call: Ravi, Naidu garitho arjent ga matladali. (test message)")
print("Sent:", ok)