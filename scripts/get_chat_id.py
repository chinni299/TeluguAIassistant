import requests

token = None
with open(".env", encoding="utf-8-sig") as f:
    for line in f:
        if line.startswith("TELEGRAM_BOT_TOKEN="):
            token = line.strip().split("=", 1)[1]

if not token:
    raise SystemExit("Token .env lo dorakaledu")

url = f"https://api.telegram.org/bot{token}/getUpdates"
data = requests.get(url, timeout=15).json()

found = False
for update in data.get("result", []):
    chat = update.get("message", {}).get("chat")
    if chat:
        print("Chat ID:", chat["id"], "| Name:", chat.get("first_name"))
        found = True

if not found:
    print("Messages emi levu. Bot ki malli 'hi' pampi, malli run cheyandi.")