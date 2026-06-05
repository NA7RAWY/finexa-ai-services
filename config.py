import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


load_dotenv()


def _default_origins() -> list[str]:
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://stt-git-main-mahmoud-elnahrawys-projects.vercel.app",
    ]


def _split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True, slots=True)
class Settings:
    app_name: str = "Speech & Transaction API"
    app_version: str = "1.0.0"
    app_tz: str = "Africa/Cairo"
    allowed_origins: list[str] = field(default_factory=_default_origins)
    google_api_key: str | None = None
    gemini_api_key: str | None = None
    stt_model: str = "models/gemini-2.5-flash"
    parser_model: str = "models/gemini-flash-lite-latest"
    receipt_model: str = "models/gemini-2.5-flash-lite"
    chat_model: str = "gemini-2.5-flash"
    chat_system_prompt: str = ""


def get_settings() -> Settings:
    origins_from_env = _split_csv(os.getenv("ALLOWED_ORIGINS"))
    return Settings(
        app_name=os.getenv("APP_NAME", "Speech & Transaction API"),
        app_version=os.getenv("APP_VERSION", "1.0.0"),
        app_tz=os.getenv("APP_TZ", "Africa/Cairo"),
        allowed_origins=origins_from_env or _default_origins(),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        stt_model=os.getenv("STT_MODEL", "models/gemini-2.5-flash"),
        parser_model=os.getenv("TX_PARSER_MODEL", "models/gemini-flash-lite-latest"),
        receipt_model=os.getenv("RECEIPT_MODEL", os.getenv("VISION_MODEL", "models/gemini-2.5-flash-lite")),
        chat_model=os.getenv("CHAT_MODEL", "gemini-2.5-flash"),
        chat_system_prompt=os.getenv("CHAT_SYSTEM_PROMPT", ""),
    )
