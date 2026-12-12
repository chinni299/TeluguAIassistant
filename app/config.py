from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central application configuration."""

    # Application
    app_name: str = "Telugu AI Call Assistant"
    app_version: str = "1.0.0"
    debug: bool = False
    owner_name: str = "నాయుడు"

    # Local AI
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    use_ollama_fallback: bool = False

    # Cloud / Lightweight STT
    enable_local_whisper: bool = True
    groq_api_key: str = ""
    groq_whisper_model: str = "whisper-large-v3-turbo"

    # Audio
    audio_sample_rate: int = 16000
    audio_channels: int = 1

    # Database
    database_url: str = (
        f"sqlite:///{(PROJECT_ROOT / 'data' / 'calls.db').as_posix()}"
    )

    # Notifications - Telegram
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    send_call_summary: bool = True

    # Notifications - WhatsApp (Twilio or CallMeBot)
    twilio_whatsapp_from: str = ""
    owner_whatsapp_to: str = ""
    callmebot_phone: str = ""
    callmebot_apikey: str = ""

    # Telephony - Twilio Voice
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_phone_number: str = ""
    public_base_url: str = ""

    # Logging
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8-sig",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


settings = get_settings()
