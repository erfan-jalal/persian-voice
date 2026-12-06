import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .audio import InvalidRecording, RecordingTooLong
from .config import MAX_AUDIO_BYTES, MAX_RECORDING_SECONDS, MAX_TEXT_LENGTH, Settings
from .omni_voice import OmniVoice
from .speech import NoSpeakableText, PersianVoice
from .tiny_ava import TinyAva
from .transcription import PersianTranscriber

logger = logging.getLogger(__name__)
WEB = Path(__file__).with_name("web")

settings = Settings.from_environment()
transcriber = PersianTranscriber(settings)
voice = PersianVoice(settings)
tiny_ava = TinyAva(settings.tiny_ava_dir)
omni_voice = OmniVoice(settings.omnivoice_python, settings.omnivoice_dir)
voice_models = {
    "tiny-ava": (tiny_ava, "tiny-ava", {"parisa": "پریسا", "mana": "مانا"}),
    "omnivoice": (omni_voice, "OmniVoice", {"female": "صدای زن", "male": "صدای مرد"}),
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        yield
    finally:
        await run_in_threadpool(omni_voice.close)


app = FastAPI(title="Persian Voice", docs_url=None, redoc_url=None, lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)
    engine: Literal["tiny-ava", "omnivoice"] | None = None
    speaker: str | None = Field(default=None, max_length=24)


class Transcript(BaseModel):
    text: str
    duration_seconds: float


async def read_body(request: Request, max_bytes: int) -> bytes:
    body = bytearray()
    async for data in request.stream():
        if len(body) + len(data) > max_bytes:
            raise HTTPException(413, "حجم درخواست از حد مجاز بیشتر است.")
        body.extend(data)
    return bytes(body)


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/api/status")
async def status() -> dict:
    return {
        "stt_files_available": settings.has_stt_files(),
        "tts_files_available": settings.has_tts_files(),
        "voice_models": [
            {
                "id": key, "label": label, "available": model.is_available(),
                "speakers": [{"id": speaker, "label": name} for speaker, name in speakers.items()],
            }
            for key, (model, label, speakers) in voice_models.items()
        ],
        "max_recording_seconds": MAX_RECORDING_SECONDS,
        "max_text_length": MAX_TEXT_LENGTH,
    }


@app.post("/api/transcriptions", response_model=Transcript)
async def transcribe(request: Request) -> Transcript:
    if not settings.has_stt_files():
        raise HTTPException(503, "فایل‌های مدل تبدیل صدا به متن آماده نیستند.")
    media_type = request.headers.get("content-type", "").partition(";")[0].lower()
    if not media_type.startswith("audio/") and media_type not in {"video/webm", "video/mp4", "video/ogg"}:
        raise HTTPException(415, "این قالب صوتی پشتیبانی نمی‌شود.")
    data = await read_body(request, MAX_AUDIO_BYTES)
    if not data:
        raise HTTPException(422, "صدایی ضبط نشده است.")
    try:
        text, duration = await run_in_threadpool(transcriber.transcribe, data)
    except RecordingTooLong as exc:
        raise HTTPException(413, "مدت ضبط از حد مجاز بیشتر است.") from exc
    except InvalidRecording as exc:
        raise HTTPException(422, "صدای ضبط‌شده قابل خواندن نیست.") from exc
    except Exception as exc:
        logger.exception("Local speech recognition failed")
        raise HTTPException(503, "تبدیل صدا به متن انجام نشد. خروجی سرور را بررسی کنید.") from exc
    return Transcript(text=text, duration_seconds=duration)


@app.post("/api/speech", response_class=Response)
async def synthesize(request: Request) -> Response:
    if request.headers.get("content-type", "").partition(";")[0].lower() != "application/json":
        raise HTTPException(415, "متن باید در قالب JSON ارسال شود.")
    data = await read_body(request, MAX_TEXT_LENGTH * 12 + 1024)
    try:
        payload = SpeechRequest.model_validate_json(data)
    except ValidationError as exc:
        raise HTTPException(422, "متن یا تنظیمات خوانش معتبر نیست.") from exc

    if payload.engine is None:
        # Preserve text-only requests from clients of the original endpoint.
        if payload.speaker is not None:
            raise HTTPException(422, "برای انتخاب گوینده، مدل خواندن را مشخص کنید.")
        if not settings.has_tts_files():
            raise HTTPException(503, "فایل‌های مدل خواندن متن آماده نیستند.")
        engine, arguments = voice, (payload.text,)
    else:
        engine, label, speakers = voice_models[payload.engine]
        speaker = payload.speaker if payload.speaker is not None else next(iter(speakers))
        if speaker not in speakers:
            raise HTTPException(422, "گویندهٔ انتخاب‌شده برای این مدل وجود ندارد.")
        if not engine.is_available():
            raise HTTPException(503, f"فایل‌های مدل {label} یا محیط اجرای آن آماده نیستند.")
        arguments = (payload.text, speaker)
    try:
        audio = await run_in_threadpool(engine.synthesize, *arguments)
    except NoSpeakableText as exc:
        raise HTTPException(422, "برای ساخت صدا، متن فارسی قابل خواندن وارد کنید.") from exc
    except Exception as exc:
        logger.exception("Local speech synthesis failed")
        raise HTTPException(503, "ساخت صدا انجام نشد. خروجی سرور را بررسی کنید.") from exc
    return Response(audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})
