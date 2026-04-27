"""
FastAPI Backend — ShopEase Returns Agent
-----------------------------------------
Serves the web frontend and exposes two API endpoints:
  POST /api/chat   — text conversation
  POST /api/voice  — audio → Whisper STT → agent → ElevenLabs TTS → base64 audio

Run:
    uvicorn server:app --reload --port 8000
Then open:
    http://localhost:8000
"""

import base64
import io
import json
import os
from typing import Any

from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel

from agent import run_agent_turn

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
eleven_client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")

app = FastAPI(title="ShopEase Returns Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    history: list[dict[str, Any]] = []


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html", encoding="utf-8") as f:
        return f.read()


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Text chat endpoint — returns agent reply and updated history."""
    reply, updated_history = run_agent_turn(req.message, req.history)
    return {"reply": reply, "history": updated_history}


@app.post("/api/voice")
async def voice(
    audio: UploadFile = File(...),
    history: str = Form(default="[]"),
):
    """
    Voice endpoint:
    1. Transcribes uploaded audio with OpenAI Whisper
    2. Runs through the returns agent
    3. Synthesises reply with ElevenLabs
    4. Returns transcript, text reply, and base64-encoded MP3 audio
    """
    audio_bytes = await audio.read()

    # --- STT ---
    buffer = io.BytesIO(audio_bytes)
    buffer.name = audio.filename or "recording.webm"

    transcript_result = openai_client.audio.transcriptions.create(
        model="whisper-1",
        file=buffer,
        language="en",
    )
    transcript = transcript_result.text.strip()

    if not transcript:
        return {
            "transcript": "",
            "reply": "Sorry, I didn't catch that. Could you try again?",
            "audio": "",
            "history": json.loads(history),
        }

    # --- Agent ---
    parsed_history = json.loads(history)
    reply, updated_history = run_agent_turn(transcript, parsed_history)

    # --- TTS ---
    audio_stream = eleven_client.text_to_speech.convert(
        voice_id=ELEVENLABS_VOICE_ID,
        text=reply,
        model_id="eleven_flash_v2_5",
        output_format="mp3_44100_128",
    )
    audio_data = b"".join(audio_stream)
    audio_b64 = base64.b64encode(audio_data).decode()

    return {
        "transcript": transcript,
        "reply": reply,
        "audio": audio_b64,
        "history": updated_history,
    }


@app.get("/api/health")
async def health():
    return {"status": "ok"}
