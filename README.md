# TeluguAICallAssistant

Naidu's local-first Telugu AI Phone Call Assistant. When Naidu is busy and cannot answer his phone, incoming calls are forwarded to this assistant, which greets callers respectfully in Telugu, identifies their relationship and reason for calling, and sends instant **Telegram** / **WhatsApp** alerts when an urgent matter is detected.

## Key Features
- **Respectful Telugu Call Handling**: Greets callers politely, asks who is calling and their relationship to Naidu, and responds appropriately for Mother (`అమ్మగారు`), Sister (`అక్క గారు` - also asks about family/children), Friend (captures name), Partner/Lover, Father, Brother, or general callers.
- **Instant Urgent Alerts**: Detects Telugu, Tenglish, and English urgent keywords (`అర్జెంట్`, `అత్యవసరం`, `ఎమర్జెన్సీ`, `ప్రమాదం`, `urgent`, `emergency`, etc.) and dispatches alerts immediately via **Telegram** and **WhatsApp** (Twilio or CallMeBot) in parallel background threads.
- **Telephony Integration**: Ready-to-use Twilio Voice webhooks (`/api/telephony/twilio/incoming`, `/gather`, `/recording`, `/status`) plus audio upload (`/api/voice/upload`) and local microphone mode (`scripts/live_call.py`).
- **Call History Persistence**: Saves every call, caller phone, relationship, urgency status, summary, and turn-by-turn transcript in `data/calls.db`.

## Running the Server
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000
```

## Linking Your Personal Phone Number (When Busy)
1. Expose your local server publicly using `ngrok`:
   ```powershell
   ngrok http 8000
   ```
2. Set `PUBLIC_BASE_URL` in `.env` to your `https://...ngrok-free.app` URL.
3. In your **Twilio Console** -> Phone Numbers -> Active Numbers -> Voice Configuration:
   - **A call comes in (Webhook)**: `https://<your-ngrok-url>/api/telephony/twilio/incoming` (`HTTP POST`)
   - **Call status changes**: `https://<your-ngrok-url>/api/telephony/twilio/status` (`HTTP POST`)
4. On your personal mobile phone, enable **Conditional Call Forwarding (When Busy / When Unanswered)** to your Twilio phone number (or dial `*67*<TwilioNumber>#` on supported carriers).

## Running Tests
```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\pytest.exe tests/test_config.py tests/test_assistant_e2e.py -v
```
