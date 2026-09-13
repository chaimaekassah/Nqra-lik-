import asyncio
from contextlib import asynccontextmanager
import base64
import os
import tempfile

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent import ask, get_vectorstore, synthesize_speech, transcribe_audio, _ensure_event_loop_policy

_ensure_event_loop_policy()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(get_vectorstore)
    yield


app = FastAPI(title="Nqra lik", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/api/health")
def health():
    return {"ok": True, "name": "نقرأ ليك"}


@app.post("/api/ask")
async def api_ask(
    text: str = Form(default=""),
    audio: UploadFile | None = File(default=None),
):
    query = (text or "").strip()
    temp_audio_path = None

    if audio is not None and audio.filename:
        suffix = os.path.splitext(audio.filename)[1] or ".webm"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as fp:
            temp_audio_path = fp.name
            fp.write(await audio.read())
        query = transcribe_audio(temp_audio_path, filename=audio.filename)

    if not query:
        return {"error": "ما فهمتش السؤال. عاود من فضلك."}

    result = await asyncio.to_thread(ask, query)
    audio_path = await synthesize_speech(result["reply"])
    try:
        with open(audio_path, "rb") as fp:
            audio_b64 = base64.b64encode(fp.read()).decode("ascii")
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)
        if temp_audio_path and os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)

    return {
        "query": result["query"],
        "reply": result["reply"],
        "source": result["source"],
        "audio_base64": audio_b64,
    }


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
