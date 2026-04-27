"""
Local Push-to-Talk Voice Test
-------------------------------
Test the Returns Agent with your real voice — no phone or Twilio needed.

HOW IT WORKS:
  1. Press ENTER to start recording your voice
  2. Press ENTER again to stop recording
  3. OpenAI Whisper transcribes what you said
  4. GPT-4o processes it (calls check_order_status if needed)
  5. ElevenLabs speaks the response through your speakers
  6. Repeat until you type 'quit'

REQUIREMENTS:
  - Microphone connected
  - Speakers / headphones connected
  - .env file with OPENAI_API_KEY and ELEVENLABS_API_KEY set

RUN:
    python voice_test.py
"""

import io
import os
import sys
import tempfile
import threading

import numpy as np
import pygame
import sounddevice as sd
import soundfile as sf
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
from openai import OpenAI

from agent import run_agent_turn

load_dotenv()

# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
eleven_client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
SAMPLE_RATE = 16000  # Hz — optimal for Whisper

# ---------------------------------------------------------------------------
# Audio recording
# ---------------------------------------------------------------------------

def record_until_enter() -> np.ndarray:
    """
    Records audio from the default microphone until the user presses ENTER.
    Returns a numpy array of float32 audio samples.
    """
    print("  [Recording... press ENTER to stop]")
    frames: list[np.ndarray] = []
    stop_event = threading.Event()

    def audio_callback(indata: np.ndarray, frame_count, time_info, status):
        if status:
            print(f"  [Audio warning: {status}]", file=sys.stderr)
        frames.append(indata.copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=audio_callback,
    ):
        input()  # Block until ENTER pressed
        stop_event.set()

    if not frames:
        return np.array([], dtype="float32")

    return np.concatenate(frames, axis=0)


# ---------------------------------------------------------------------------
# Speech-to-Text (OpenAI Whisper)
# ---------------------------------------------------------------------------

def transcribe(audio: np.ndarray) -> str:
    """Send recorded audio to OpenAI Whisper and return the transcript."""
    if audio.size == 0:
        return ""

    # Write to an in-memory WAV buffer
    buffer = io.BytesIO()
    sf.write(buffer, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    buffer.seek(0)
    buffer.name = "audio.wav"  # Whisper needs a filename hint

    transcript = openai_client.audio.transcriptions.create(
        model="whisper-1",
        file=buffer,
        language="en",
    )
    return transcript.text.strip()


# ---------------------------------------------------------------------------
# Text-to-Speech (ElevenLabs)
# ---------------------------------------------------------------------------

def speak(text: str) -> None:
    """Convert text to speech using ElevenLabs and play it through speakers."""
    print(f"  [Speaking...]")

    audio_stream = eleven_client.text_to_speech.convert(
        voice_id=ELEVENLABS_VOICE_ID,
        text=text,
        model_id="eleven_flash_v2_5",  # Lowest-latency ElevenLabs model
        output_format="mp3_44100_128",
    )

    # Collect audio bytes
    audio_bytes = b"".join(audio_stream)

    # Save to a temp file and play with pygame
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        pygame.mixer.music.load(tmp_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.wait(100)
    finally:
        pygame.mixer.music.unload()
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Main voice loop
# ---------------------------------------------------------------------------

def main() -> None:
    pygame.mixer.init()

    print()
    print("=" * 60)
    print("  ShopEase Returns Agent — Voice Test")
    print("  Powered by Whisper STT + GPT-4o + ElevenLabs TTS")
    print("=" * 60)
    print()
    print("  Commands:")
    print("    Press ENTER        → start recording")
    print("    Press ENTER again  → stop and process")
    print("    Type 'quit'        → end session")
    print()

    conversation_history = []

    # Opening greeting (spoken)
    opening_text = (
        "Hello! You've reached ShopEase customer support. "
        "I'm Aria, and I'm here to help you with product returns. "
        "Could you please share your order number?"
    )
    print(f"Aria: {opening_text}\n")
    speak(opening_text)

    while True:
        print("─" * 40)
        user_input = input("Press ENTER to speak (or type 'quit' to exit): ").strip()

        if user_input.lower() in {"quit", "exit", "q"}:
            farewell = "Thank you for calling ShopEase. Have a great day!"
            print(f"\nAria: {farewell}")
            speak(farewell)
            break

        # Record voice
        audio = record_until_enter()

        if audio.size == 0:
            print("  [No audio captured — try again]\n")
            continue

        # Transcribe
        print("  [Transcribing...]")
        transcript = transcribe(audio)

        if not transcript:
            print("  [Could not understand audio — please try again]\n")
            continue

        print(f"\nYou (heard): {transcript}\n")

        # Run agent
        print("  [Thinking...]")
        reply, conversation_history = run_agent_turn(
            transcript, conversation_history=conversation_history
        )

        print(f"Aria: {reply}\n")
        speak(reply)


if __name__ == "__main__":
    main()
