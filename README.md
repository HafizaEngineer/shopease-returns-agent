# Voice-Enabled Returns Agent

A voice-based AI assistant for e-commerce returns, built with **Pipecat**, **Deepgram**, **OpenAI GPT-4o**, and **ElevenLabs**.

---

## Part 1: System Architecture & Latency Optimization

### Architecture Overview

The system replaces VAPI with **Pipecat** — an open-source Python framework by Daily.co for composing real-time voice AI pipelines. This choice was made because:

- Full control over every pipeline stage (STT, LLM, TTS) with no vendor lock-in
- Native Python support aligns with the codebase
- Built-in streaming and sentence-boundary chunking for low latency
- Transparent, auditable logic vs a managed black-box

### Voice Call Flow

```
User speaks into phone
        |
        v
  Twilio Media Stream
  (WebSocket audio transport)
        |
        v
  ┌─────────────────────────────────────────────────┐
  │              Pipecat Pipeline                   │
  │                                                 │
  │  Deepgram Nova-3 (STT)                          │
  │  - Real-time streaming transcription            │
  │  - Sends transcript on endpointing signal       │
  │         |                                       │
  │         v                                       │
  │  OpenAI GPT-4o (LLM + Tool Calling)             │
  │  - Extracts Order ID from transcript            │
  │  - Calls check_order_status() tool              │
  │  - Streams response tokens                      │
  │         |              |                        │
  │         |    check_order_status(order_id)        │
  │         |    Mock CRM → JSON result             │
  │         |              |                        │
  │         v              v                        │
  │  ElevenLabs Flash v2.5 (TTS)                    │
  │  - Receives tokens sentence by sentence         │
  │  - Streams audio back immediately               │
  └─────────────────────────────────────────────────┘
        |
        v
  Twilio Media Stream
        |
        v
  User hears response
```

### Mermaid Diagram

```mermaid
flowchart TD
    Caller["Caller on Phone"] -->|"Audio (WebSocket)"| Twilio["Twilio Media Stream"]
    Twilio -->|"Raw audio frames"| Pipeline

    subgraph Pipeline ["Pipecat Pipeline (Python)"]
        direction TB
        STT["Deepgram Nova-3\nSTT — streaming"]
        LLM["OpenAI GPT-4o\nLLM + Tool Calling"]
        CRM["check_order_status\nMock CRM Tool"]
        TTS["ElevenLabs Flash v2.5\nTTS — sentence streaming"]

        STT -->|"Final transcript"| LLM
        LLM -->|"tool_call"| CRM
        CRM -->|"JSON result"| LLM
        LLM -->|"Streaming tokens"| TTS
    end

    Pipeline -->|"Audio output"| Twilio
    Twilio -->|"Voice response"| Caller
```

---

### Latency Optimization Techniques

#### Technique 1: Streaming Tokens with Sentence-Boundary TTS Chunking

Instead of waiting for the full LLM response before synthesizing speech, Pipecat forwards GPT-4o's token stream to ElevenLabs the moment a sentence boundary is detected (`.`, `?`, `!` or after ~15 tokens of silence).

**Impact:** Cuts time-to-first-audio from ~2,000ms to ~350–500ms. The caller hears the start of the response while the LLM is still generating the rest.

#### Technique 2: Deepgram Endpointing (End-of-Speech Detection)

Deepgram's `endpointing` parameter fires an `is_final` event as soon as it detects the caller has stopped speaking, without waiting for a silence timeout. This transcript is immediately dispatched to GPT-4o.

**Impact:** Removes 300–500ms of silence-detection delay per conversational turn. At a typical 300ms endpointing threshold vs a 700ms VAD silence timeout, this saves ~400ms every turn — critical for natural conversation pacing.

---

## Part 2: Core Agent Logic

See [`agent.py`](agent.py) — implements the full system prompt, `check_order_status` tool, OpenAI GPT-4o tool calling loop, and mock CRM responses.

### Quick Demo (no interaction needed)

Runs the exact assessment scenario plus all edge cases with visible tool call output:

```bash
python demo.py
```

**Sample output:**

```
SCENARIO: Assessment example - eligible return
User  : Hi, I need to return the shoes I bought, my order number is 99124.

[Tool called] : check_order_status({'order_id': '99124'})
[CRM response]: {
    "order_id": "99124",
    "status": "delivered",
    "days_since_delivery": 15,
    "eligible_for_return": true,
    "item_description": "Running Shoes (Size 10)"
}

Aria  : Your Running Shoes, delivered 15 days ago, are eligible for return.
        You will receive a return shipping label by email within 24 hours.
```

### Interactive CLI

```bash
python agent.py
```

### Voice Test (microphone + speakers)

```bash
python voice_test.py
```

---

## Part 3: Automated Testing Strategy

See [`tests/test_agent.py`](tests/test_agent.py).

**Run tests:**

```bash
pytest tests/ -v
```

### Anti-Hallucination Strategy

Testing non-deterministic LLMs requires a two-layer approach:

1. **Structural assertions (deterministic):** Assert that the LLM called the tool with the correct `order_id` extracted from the user's message. This does not depend on LLM phrasing.
2. **Content assertions (policy enforcement):** Assert that the final response reflects the mock CRM result — e.g., if the mock says `eligible_for_return: false`, the response must NOT claim the return is approved. Uses keyword matching rather than exact string comparison.

---

## Setup

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd returns-agent

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API keys
copy .env.example .env        # Windows
# cp .env.example .env        # macOS/Linux
# Then open .env and fill in your real keys:
#   OPENAI_API_KEY=sk-...
#   DEEPGRAM_API_KEY=...
#   ELEVENLABS_API_KEY=...
```

---

## Running the Project

### Option 1 — Web Frontend (Voice + Chat UI)

The easiest way to interact with the agent. Opens a browser interface with a voice tab and a chat tab.

```bash
uvicorn server:app --reload --port 8080
```

Then open **[http://localhost:8080](http://localhost:8080)** in your browser.

**Voice tab:**
- Click the glowing mic button to start recording
- Click again to stop — Whisper transcribes, GPT-4o processes, ElevenLabs speaks the reply
- Live waveform visualization while recording
- Conversation log shows transcript + reply

**Chat tab:**
- Type a message and press Enter or click Send
- Full multi-turn conversation with typing indicator

---

### Option 2 — Demo Script (no interaction needed)

Runs the exact assessment scenario plus all edge cases with tool call output visible in the terminal. Best for quick grading.

```bash
python demo.py
```

---

### Option 3 — Interactive CLI (text mode)

```bash
python agent.py
```

---

### Option 4 — Local Voice Test (mic + speakers, no browser needed)

```bash
python voice_test.py
```

Press Enter to start recording, press Enter again to stop. Requires microphone and speakers.

---

### Run Tests

```bash
pytest tests/ -v
```

16 tests — 7 unit tests (no API key needed) + 5 integration tests (requires `OPENAI_API_KEY`) + 4 mock-based structural tests.

---

## Assumptions

| Assumption | Reason |
|---|---|
| Return window is **30 days** from delivery date | Standard e-commerce policy; not specified in brief |
| Phone transport is **Twilio** | Pipecat's most production-ready transport; described architecturally, not fully coded |
| Calls are **English only** | Deepgram Nova-2 default; multi-language is a config change |
| Mock CRM is an **in-process Python function** | Brief explicitly allows mocks |
| ElevenLabs voice: `Rachel` (voice ID: 21m00Tcm4TlvDq8ikWAM) | Natural, clear voice suited for customer service |
| `agent.py` runs in **text/CLI mode** for demonstration | Actual voice integration requires a running Twilio phone number |

---

## Technology Stack Summary

| Layer | Technology | Justification |
|---|---|---|
| Voice orchestration | Pipecat (open-source) | Python-native, full pipeline control, streaming built-in |
| STT | Deepgram Nova-3 | Real-time streaming, highest accuracy, endpointing support |
| LLM | OpenAI GPT-4o | Best tool-calling reliability, streaming support |
| TTS | ElevenLabs Flash v2.5 | Lowest latency ElevenLabs model, sentence streaming |
| Core language | Python 3.11+ | Requested in assessment |
| Tests | pytest | Requested in assessment |

---

## Design Decisions & Alternatives Considered

This section documents why each technology was chosen over common alternatives.

---

### Decision 1: Pipecat instead of VAPI

**VAPI** is named in the assessment brief. The decision was made to replace it with **Pipecat** for the following reasons:

| Factor | VAPI | Pipecat |
|---|---|---|
| Source model | Closed / managed SaaS | Open-source (MIT) |
| Pipeline visibility | Black-box — internals not auditable | Full control over every stage |
| Vendor lock-in | Yes — depends on VAPI's infrastructure | None — swap any component freely |
| Latency tuning | Limited — configured via dashboard | Deep — tune endpointing, chunking, VAD directly in code |
| Python integration | SDK only | Native Python framework |
| Cost at scale | Per-minute pricing | Only pay for underlying services |

**Conclusion:** VAPI is excellent for rapid prototyping with minimal code, but for a production system where latency, cost, and auditability matter, Pipecat gives full control without sacrificing developer experience.

---

### Decision 2: Pipecat instead of LiveKit Agents

**LiveKit** is a strong alternative and was explicitly evaluated. The decision favoured Pipecat because:

**Latency is not determined by the framework — it is determined by the services and streaming strategy.**

Both Pipecat and LiveKit use the same underlying services:
- STT: Deepgram Nova-2 (identical latency)
- LLM: OpenAI GPT-4o (identical latency)
- TTS: ElevenLabs Flash v2.5 (identical latency)

The framework's own contribution to latency is in the range of microseconds — negligible.

Where Pipecat wins on latency is in what it provides **out of the box**:

| Latency Feature | Pipecat | LiveKit Agents |
|---|---|---|
| Sentence-boundary TTS chunking | Built-in, automatic | Must be implemented manually |
| VAD + Deepgram endpointing | Built-in, one config line | Requires custom integration |
| First audio chunk time | ~350ms (sentence streaming auto-enabled) | Same — only if manually implemented correctly |

**LiveKit's primary strength** is general-purpose real-time communication: video rooms, multi-party calls, SFU media routing, screen sharing. For a focused voice-only AI agent, this added infrastructure is unnecessary complexity.

**Conclusion:** For a pure voice AI pipeline, Pipecat's purpose-built, opinionated design delivers the same (or better) latency with significantly less boilerplate than LiveKit Agents.

---

### Decision 3: Deepgram Nova-3 instead of OpenAI Whisper for STT

| Factor | Deepgram Nova-3 | OpenAI Whisper API |
|---|---|---|
| Streaming | Real-time WebSocket streaming | File-based only (no streaming) |
| Latency | ~200–300ms first word | ~1,000–2,000ms (full file upload) |
| Endpointing | Built-in (`endpointing` param) | Not available |
| Accuracy | State-of-the-art for conversational speech | Excellent for pre-recorded audio |
| Voice AI fit | Designed for real-time voice | Designed for audio file transcription |

**Whisper is used in `voice_test.py`** (local push-to-talk demo) because it only needs to process a complete recorded clip — file-based is acceptable there. In the live pipeline (`pipeline.py`), Deepgram Nova-3 is used because real-time streaming is non-negotiable for natural conversation.

---

### Decision 4: ElevenLabs Flash v2.5 instead of OpenAI TTS

| Factor | ElevenLabs Flash v2.5 | OpenAI TTS (tts-1) |
|---|---|---|
| Time-to-first-audio | ~75ms | ~300–400ms |
| Voice quality | High — natural prosody | Good — slightly robotic |
| Sentence streaming | Native support | Supported but less optimised |
| Voice customisation | Wide voice library + cloning | Limited voice selection |

For a voice assistant where the caller's experience depends on natural-sounding, fast responses, ElevenLabs Flash v2.5 is the better choice. OpenAI TTS would be a valid fallback if ElevenLabs is unavailable.

---

### Decision 5: In-process mock CRM instead of a local HTTP server

The assessment explicitly allows mocks. Two approaches were considered:

1. **Local FastAPI server** returning mock JSON via HTTP
2. **In-process Python function** returning mock JSON directly

Option 2 was chosen because:
- Zero additional infrastructure (no server to start/stop)
- Tests run fully in-process — no network dependency, no flakiness
- The function signature mirrors what a real HTTP CRM client would expose — swapping to a real API requires only changing the function body, not the interface

In production, `check_order_status` would be replaced with an authenticated `httpx` call to the CRM REST API with no changes to the agent logic.
