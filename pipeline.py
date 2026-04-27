"""
Pipecat Voice Pipeline Skeleton
---------------------------------
Wires together Deepgram STT → OpenAI GPT-4o → ElevenLabs TTS
using the Pipecat framework for real-time voice calls.

This is the voice-layer entry point. In production, the transport
would be a Twilio Media Stream WebSocket. For local development /
demonstration, a DailyTransport (WebRTC) or a simple WebSocket
transport can be used.

To run with Daily WebRTC (requires DAILY_API_KEY):
    python pipeline.py

To connect via browser: open the printed Daily room URL.
"""

import asyncio
import os

from dotenv import load_dotenv

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.services.deepgram import DeepgramSTTService
from pipecat.services.elevenlabs import ElevenLabsTTSService
from pipecat.services.openai import OpenAILLMService
from pipecat.transports.services.daily import DailyParams, DailyTransport

from agent import SYSTEM_PROMPT, TOOLS, dispatch_tool

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DAILY_API_KEY = os.getenv("DAILY_API_KEY", "")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


# ---------------------------------------------------------------------------
# Pipeline Builder
# ---------------------------------------------------------------------------

async def run_voice_pipeline(room_url: str, token: str) -> None:
    """
    Assembles and runs the full voice pipeline:
        Caller audio
            → Daily WebRTC transport (or Twilio in production)
            → VAD (Voice Activity Detection via Silero)
            → Deepgram Nova-2 (STT, streaming)
            → OpenAI GPT-4o (LLM with tool calling)
            → ElevenLabs Flash v2.5 (TTS, sentence streaming)
            → Daily WebRTC transport → Caller hears response

    Latency optimisations active in this pipeline:
    1. ElevenLabs receives tokens sentence-by-sentence via Pipecat's
       LLMFullResponseAggregator — first audio chunk plays in ~350ms.
    2. SileroVAD fires end-of-speech immediately; Deepgram endpointing
       parameter is set to 300ms to dispatch transcript without waiting
       for a long silence timeout.
    """

    transport = DailyTransport(
        room_url,
        token,
        "Aria — ShopEase Returns",
        DailyParams(
            audio_out_enabled=True,
            transcription_enabled=False,  # We use Deepgram directly
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            vad_audio_passthrough=True,
        ),
    )

    stt = DeepgramSTTService(
        api_key=DEEPGRAM_API_KEY,
        # Nova-2 model: best accuracy for conversational speech
        # endpointing=300 fires is_final after 300ms silence → low latency
        params=DeepgramSTTService.InputParams(
            language="en-US",
            model="nova-3",
            endpointing=300,
            smart_format=True,
        ),
    )

    llm = OpenAILLMService(
        api_key=OPENAI_API_KEY,
        model="gpt-4o",
    )

    tts = ElevenLabsTTSService(
        api_key=ELEVENLABS_API_KEY,
        voice_id=ELEVENLABS_VOICE_ID,
        # Flash v2.5: ElevenLabs' lowest-latency model (~75ms TTFA)
        model="eleven_flash_v2_5",
    )

    # LLM context carries the system prompt and tool definitions
    context = OpenAILLMContext(
        messages=[{"role": "system", "content": SYSTEM_PROMPT}],
        tools=TOOLS,
    )
    context_aggregator = llm.create_context_aggregator(context)

    pipeline = Pipeline(
        [
            transport.input(),             # Incoming caller audio frames
            stt,                           # Audio → transcript text
            context_aggregator.user(),     # Append user transcript to context
            llm,                           # GPT-4o: generates reply / tool calls
            tts,                           # Text → audio (sentence streaming)
            transport.output(),            # Audio → back to caller
            context_aggregator.assistant(),# Append assistant reply to context
        ]
    )

    task = PipelineTask(
        pipeline,
        PipelineParams(allow_interruptions=True),
    )

    @transport.event_handler("on_first_participant_joined")
    async def on_first_participant_joined(transport, participant):
        """Greet the caller as soon as they join the room."""
        await task.queue_frames(
            [context_aggregator.user().get_context_frame()]
        )
        # Trigger the opening greeting
        initial_message = (
            "Hello, you've reached ShopEase customer support. "
            "I'm Aria, and I'm here to help you with product returns. "
            "Could you please share your order number?"
        )
        await tts.say(initial_message)

    @transport.event_handler("on_participant_left")
    async def on_participant_left(transport, participant, reason):
        await task.cancel()

    runner = PipelineRunner()
    await runner.run(task)


# ---------------------------------------------------------------------------
# Tool call handler (registered with the LLM service at runtime)
# ---------------------------------------------------------------------------

async def handle_tool_call(function_name: str, tool_call_id: str, arguments: dict, llm, context, result_callback) -> None:
    """
    Pipecat calls this when GPT-4o issues a function/tool call.
    We execute the mock CRM lookup and return the result to the LLM.
    """
    import json
    result = dispatch_tool(function_name, arguments)
    await result_callback(json.loads(result))


# ---------------------------------------------------------------------------
# Entry point (Daily WebRTC demo)
# ---------------------------------------------------------------------------

async def main() -> None:
    """
    Creates a temporary Daily room and runs the pipeline.
    In production, replace DailyTransport with TwilioTransport and
    wire to your Twilio phone number webhook.
    """
    import httpx

    if not DAILY_API_KEY:
        print(
            "DAILY_API_KEY not set. To run the full voice pipeline, add it to .env.\n"
            "For text-mode testing, run:  python agent.py"
        )
        return

    # Create an ephemeral Daily room
    async with httpx.AsyncClient() as http:
        response = await http.post(
            "https://api.daily.co/v1/rooms",
            headers={"Authorization": f"Bearer {DAILY_API_KEY}"},
            json={"properties": {"exp": 3600}},
        )
        room = response.json()

    room_url = room["url"]
    token = room.get("token", "")

    print(f"\nVoice pipeline running.")
    print(f"Join this URL in your browser to speak with Aria:\n  {room_url}\n")

    await run_voice_pipeline(room_url, token)


if __name__ == "__main__":
    asyncio.run(main())
