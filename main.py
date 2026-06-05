from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import ServiceContainer, create_router
from config import get_settings
from services.chat_service import ChatService
from services.parser_service import ParserService
from services.receipt_service import ReceiptService
from services.stt_service import STTService


def create_app() -> FastAPI:
    settings = get_settings()
    api_key = settings.google_api_key or settings.gemini_api_key

    service_container = ServiceContainer(
        stt_service=STTService(model_name=settings.stt_model, api_key=api_key),
        parser_service=ParserService(
            model_name=settings.parser_model,
            app_tz=settings.app_tz,
            api_key=api_key,
        ),
        receipt_service=ReceiptService(model_name=settings.receipt_model, api_key=api_key),
        chat_service=ChatService(
            model_name=settings.chat_model,
            api_key=api_key,
            system_prompt=settings.chat_system_prompt,
        ),
    )

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        redirect_slashes=False,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(create_router(service_container), prefix="/api", tags=["api"])
    return app


app = create_app()
