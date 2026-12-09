import logging
import threading
from pathlib import Path

import httpx
from dotenv import dotenv_values

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


def _load_env() -> dict[str, str]:
    if not ENV_FILE.exists():
        return {}
    raw = dotenv_values(ENV_FILE)
    return {k: (v or "").strip() for k, v in raw.items()}


def send_telegram(message: str) -> bool:
    """Send a Telegram message using credentials from the project .env file."""
    if not message or not message.strip():
        return False

    config = _load_env()
    bot_token = config.get("TELEGRAM_BOT_TOKEN")
    chat_id = config.get("TELEGRAM_CHAT_ID")

    if not bot_token or not chat_id:
        logger.warning("Telegram credentials are not configured.")
        return False

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

    try:
        response = httpx.post(
            url,
            json={"chat_id": chat_id, "text": message},
            timeout=10.0,
        )
        response.raise_for_status()
        result = response.json()
        if result.get("ok"):
            logger.info("Telegram notification sent.")
            return True

        logger.error("Telegram API rejected the notification: %s", result)
        return False
    except httpx.HTTPError:
        logger.exception("Telegram notification failed.")
        return False


def send_whatsapp(message: str) -> bool:
    """Send a WhatsApp alert via Twilio WhatsApp API or CallMeBot if configured."""
    if not message or not message.strip():
        return False

    config = _load_env()

    # 1. Twilio WhatsApp API
    account_sid = config.get("TWILIO_ACCOUNT_SID")
    auth_token = config.get("TWILIO_AUTH_TOKEN")
    wa_from = config.get("TWILIO_WHATSAPP_FROM")
    wa_to = config.get("OWNER_WHATSAPP_TO")

    if account_sid and auth_token and wa_from and wa_to:
        from_addr = wa_from if wa_from.startswith("whatsapp:") else f"whatsapp:{wa_from}"
        to_addr = wa_to if wa_to.startswith("whatsapp:") else f"whatsapp:{wa_to}"
        url = f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Messages.json"
        try:
            response = httpx.post(
                url,
                auth=(account_sid, auth_token),
                data={"From": from_addr, "To": to_addr, "Body": message},
                timeout=10.0,
            )
            response.raise_for_status()
            logger.info("Twilio WhatsApp notification sent.")
            return True
        except httpx.HTTPError:
            logger.exception("Twilio WhatsApp notification failed.")
            return False

    # 2. CallMeBot Free Personal WhatsApp API
    phone = config.get("CALLMEBOT_PHONE")
    apikey = config.get("CALLMEBOT_APIKEY")
    if phone and apikey:
        try:
            response = httpx.get(
                "https://api.callmebot.com/whatsapp.php",
                params={"phone": phone, "text": message, "apikey": apikey},
                timeout=10.0,
            )
            response.raise_for_status()
            logger.info("CallMeBot WhatsApp notification sent.")
            return True
        except httpx.HTTPError:
            logger.exception("CallMeBot WhatsApp notification failed.")
            return False

    return False


def send_urgent_alert(
    message: str,
    async_dispatch: bool = True,
) -> dict[str, bool]:
    """Dispatch alert across Telegram and WhatsApp in parallel for minimal delay."""
    results = {"telegram": False, "whatsapp": False}

    def _run_telegram():
        results["telegram"] = send_telegram(message)

    def _run_whatsapp():
        results["whatsapp"] = send_whatsapp(message)

    t_tg = threading.Thread(target=_run_telegram, daemon=True)
    t_wa = threading.Thread(target=_run_whatsapp, daemon=True)
    t_tg.start()
    t_wa.start()

    if not async_dispatch:
        t_tg.join(timeout=12.0)
        t_wa.join(timeout=12.0)

    return results
