from pathlib import Path

import httpx
from dotenv import dotenv_values

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def sync_twilio_webhooks() -> None:
    vals = dotenv_values(ENV_PATH)
    sid = (vals.get("TWILIO_ACCOUNT_SID") or "").strip()
    token = (vals.get("TWILIO_AUTH_TOKEN") or "").strip()
    public_url = (vals.get("PUBLIC_BASE_URL") or "").strip().rstrip("/")

    if not sid or not token:
        raise SystemExit("TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN must be set in .env")
    if not public_url:
        raise SystemExit("PUBLIC_BASE_URL must be set in .env before syncing webhooks.")

    resp = httpx.get(
        f"https://api.twilio.com/2010-04-01/Accounts/{sid}/IncomingPhoneNumbers.json",
        auth=(sid, token),
        timeout=15,
    )
    resp.raise_for_status()
    numbers = resp.json().get("incoming_phone_numbers", [])
    if not numbers:
        print("NO_NUMBER_YET: Please click 'Get a Twilio phone number' in Twilio Console first.")
        return

    num = numbers[0]
    phone_sid = num["sid"]
    phone_number = num["phone_number"]

    voice_url = f"{public_url}/api/telephony/twilio/incoming"
    status_url = f"{public_url}/api/telephony/twilio/status"

    upd = httpx.post(
        f"https://api.twilio.com/2010-04-01/Accounts/{sid}/IncomingPhoneNumbers/{phone_sid}.json",
        auth=(sid, token),
        data={
            "VoiceUrl": voice_url,
            "VoiceMethod": "POST",
            "StatusCallback": status_url,
            "StatusCallbackMethod": "POST",
        },
        timeout=15,
    )
    upd.raise_for_status()

    merged = {**vals, "TWILIO_PHONE_NUMBER": phone_number}
    ENV_PATH.write_text(
        "\n".join(f"{k}={v}" for k, v in merged.items() if v is not None) + "\n",
        encoding="utf-8",
    )

    print("TWILIO_SYNCED_OK")
    print("Twilio Number:", phone_number)
    print("VoiceUrl:", voice_url)
    print("StatusCallback:", status_url)


if __name__ == "__main__":
    sync_twilio_webhooks()
