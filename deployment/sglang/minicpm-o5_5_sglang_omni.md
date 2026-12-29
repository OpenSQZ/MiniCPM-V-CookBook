# MiniCPM-o 5.5 — SGLang-Omni Deployment (Chat / Speech / Realtime / FC Agent)

**SGLang-Omni** serves the full MiniCPM-o 5.5 omni stack on one HTTP/WebSocket server:

| Mode | Endpoint | What it does |
|---|---|---|
| Chat | `/v1/chat/completions` | One request, one reply — text or text + speech |
| Text to speech | `/v1/audio/speech` | Synthesize speech from text |
| Full duplex | `/v1/realtime` (WebSocket) | Live voice/video call — listen and speak in 1-second units |
| Full-duplex Agent (FC) | `/v1/realtime` (WebSocket) | Live call with client tool calling (FC slot protocol) |

> [!NOTE]
> MiniCPM-o 5.5 support was merged in upstream SGLang-Omni ([PR #5927](https://github.com/sgl-project/sglang-omni/pull/5927)). The upstream cookbook is `docs/cookbook/minicpm_o.md`; this page summarizes the 5.5 deployment paths and the FC Omni Agent protocol.

## 1. Installation

```bash
git clone https://github.com/sgl-project/sglang-omni.git
cd sglang-omni

# Source install with the MiniCPM-o extra (text, vision, speech, realtime)
uv pip install --prerelease=allow -e '.[minicpm-o]'
```

The default speech-enabled server needs the host's **FFmpeg** shared libraries available.

Run all commands from the repository root. Check readiness in another terminal:

```bash
curl -fS http://localhost:8000/health
```

The server is ready when this returns HTTP 200 with `"status": "healthy"`. During startup it may return HTTP 503 or refuse the connection.

## 2. Example Configurations

MiniCPM-o 5.5 is a 35B-A3B hybrid (linear-attention) MoE model, so a BF16 checkpoint needs ~72 GB for weights. SGLang-Omni ships 5.5 example configs under `examples/configs/`:

| Config | Purpose | Hardware |
|---|---|---|
| `minicpm_o5_5_chat.yaml` | Simplex multimodal chat, text output | One >80 GB GPU |
| `minicpm_o5_5_chat_tp2.yaml` | Simplex chat, text output | 2× 80 GB GPU (TP=2 thinker) |
| `minicpm_o5_5_speech.yaml` | Simplex chat with speech output | One >80 GB GPU |
| `minicpm_o5_5_speech_tp2.yaml` | Simplex chat with speech output | 2× 80 GB GPU |
| `minicpm_o5_5_session.yaml` | Native full-duplex session | 2× 80 GB GPU (thinker GPU 0, perception/talker/speech GPU 1) |
| `minicpm_o5_5_duplex_fc.yaml` | Full-duplex FC Omni Agent | 2× 80 GB GPU (thinker GPU 0, rest GPU 1) |
| `minicpm_o5_5_duplex_fc_tp2.yaml` | Full-duplex FC Omni Agent | 2× H100 80 GB (TP=2, EP=2 thinker across both GPUs) |

Edit `model_path` in the chosen YAML to point at your local `MiniCPM-o-5_5` directory (and `reference_audio` to the checkpoint's audio asset). The chat and speech configs set `downsample_mode: "4x"` to match the vision evaluation setup; remove that line for the default 16× downsampling. For FC configs, set `max_sessions: 1` when a lock-step client drives one conversation at a time.

### 2.1 Chat (text output)

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_chat_tp2.yaml --port 8000
```

Add `--text-only` if you start from `--model-path` instead of a config and only need text.

### 2.2 Speech (text + audio output)

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_speech_tp2.yaml --port 8000
```

### 2.3 Full-Duplex Session

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_session.yaml \
    --enable-realtime --port 8000
```

Readiness check:

```bash
curl --fail http://localhost:8000/v1/realtime/capabilities
# expect JSON containing "native_full_duplex":true
```

### 2.4 Full-Duplex Agent (FC)

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_duplex_fc.yaml \
    --enable-realtime --port 8000
```

On 2× H100 80 GB, use `examples/configs/minicpm_o5_5_duplex_fc_tp2.yaml`: the thinker runs as one TP=2, EP=2 engine across both GPUs; perception and speech share GPU 0 with thinker rank 0, and the talker runs alone on GPU 1. `mps` stays off because colocated stages time-slice the GPUs without an MPS daemon.

## 3. Chat and Speech API

### 3.1 Text reply

```bash
curl -fS http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Please say hello."}],
    "modalities": ["text"]
  }'
```

The answer is in `choices[0].message.content`.

### 3.2 Spoken reply

```json
{
  "messages": [{"role": "user", "content": "Please say hello."}],
  "modalities": ["text", "audio"],
  "audio": {"format": "wav"}
}
```

The reply contains base64-encoded WAV audio in `message.audio.data` and a transcript in `message.audio.transcript`. To clone a voice, add `audio.ref_audio` as a base64 audio data URI.

For video input, use inline `video_url` content parts or the top-level `videos` field. To include the video's audio, set `use_audio` (inline) or `use_audio_in_video` (top-level).

### 3.3 Text to Speech

Use `/v1/audio/speech` with the served model; omit Qwen3-TTS-specific `model` / `voice` fields, set `language` to `Chinese` for Chinese text, or pass `ref_audio` as a base64 data URI for voice cloning. Output is **non-streaming**; sampling fields (`temperature`, `top_p`, `max_new_tokens`) apply to the Talker.

## 4. Full-Duplex Agent (FC) Protocol

The FC protocol adds a tool-calling loop to `/v1/realtime` using the **FC slot protocol**. Each 1-second unit contains:

1. **Spoken slot** `<ai_spoken_slot> ... </ai_spoken_slot>` — starts with `<|listen|>` or `<|speak|>`; spoken content after it goes to the talker/speech stages and its text is the response transcript.
2. **Non-spoken slot** `<ai_non_spoken_slot> ... </ai_non_spoken_slot>` — reasoning and `<tool_call>` blocks. Budget is 45 tokens while listening and 25 while speaking; reaching it emits `<|non_spoken_budget_reached|>` and closes the slot. `<|no_action|>`, `<|non_spoken_eos|>`, `<|non_spoken_hold|>`, `<|non_spoken_abort|>` close it early.

`<tool_call>` blocks can span units; the adapter buffers partial blocks and emits the call when `</tool_call>` arrives. Inside the block, MiniCPM4 XML names the tool with `<function name="NAME">` and arguments with `<param name="KEY">VALUE</param>`; legacy Qwen-style `<function=NAME><parameter=KEY>VALUE</parameter></function>` is also accepted. Arguments are typed/validated against the matching `session.tools` schema.

### 4.1 FC sampling settings

The FC config uses `MiniCPMODuplexPipelineConfig` with:

```yaml
sampling:
  duplex_protocol: fc
  greedy: true
  max_new_tokens_per_unit: 24
  non_spoken_budget_while_listening: 45
  non_spoken_budget_while_speaking: 25
  tts_pad_protocol: revised
  force_listen_count: 0
  strict_unit: true
  log_prob: true
  listen_speak_decision_mode: binary
  speak_threshold: 0.3
speech:
  n_timesteps: 5
```

| Setting | Meaning |
|---|---|
| `duplex_protocol: fc` | Selects the FC prompt layout, slot sampler, tool-call parser, and enables client tool schemas in `session.tools` |
| `greedy` | Draw each FC token greedily |
| `max_new_tokens_per_unit` | Spoken-slot content budget per unit (the thinker can still write up to the active non-spoken budget) |
| `non_spoken_budget_while_listening` / `..._speaking` | Non-spoken slot (think + tool_call) token budgets |
| `tts_pad_protocol: revised` | Keeps the spoken slot open on `<tts_pad>` (`legacy` closes at first pad) |
| `listen_speak_decision_mode: binary` | Compares P(speak) over `{<|listen|>, <|speak|>}` with `speak_threshold`; locks `<|speak|>` while a turn is open |
| `speak_threshold: 0.3` | P(speak) threshold for `<|speak|>` in binary mode |
| `speech.n_timesteps: 5` | Flow-matching steps per speech chunk; must match the checkpoint |

### 4.2 Session configuration and tool flow

An FC session receives its prompt around the reference audio in `session.update`:

| Session field | Role in FC |
|---|---|
| `instructions` | Prefix text placed after `<|im_start|>system\n`, before the reference audio |
| `sglang.reference_audio` | Input reference audio (base64 PCM16 WAV); falls back to deployment `reference_audio` |
| `sglang.post_audio_instructions` | Task prompt and tool definitions placed after the reference audio, before `<|im_end|>` |
| `sglang.tts_reference_audio` | Output voice reference; falls back to `reference_audio` |
| `session.tools` | JSON schemas for client tools; accepted only on an FC deployment |
| `sglang.sampling` | FC sampling settings above (fixed when the session opens) |

Put the tool definitions the model should read in the prompt text (`instructions` or `sglang.post_audio_instructions`) and declare the same functions in `session.tools`; the server does **not** render `session.tools` into the prompt.

Flow per unit:

1. Send one unit's audio (`input_audio_buffer.append` in 160 ms frames, 1280 PCM16 samples @16 kHz).
2. Wait for `response.function_call_arguments.done` events; run each tool locally and return `conversation.item.create` with item type `function_call_output`, the same `call_id`, and a non-blank `output` (≤ 3000 chars).
3. The server queues tool results and inserts them in the next unit's input after that unit's audio and before its spoken slot, inside `<input_event_slot>` with `<tool_response_event>`, `<tool_call_id>`, `<tool_response>`.
4. Wait for `sglang.unit.done` before sending the next unit. FC is **lock-step**.

### 4.3 Minimal WebSocket client

The client uses the same `/v1/realtime` endpoint and events as the continuous-stream protocol (`run_tool` and `play_pcm` helpers omitted):

```python
import asyncio, base64, json, websockets

async def run_unit(ws, unit_pcm16_16k):
    seq = 0
    for offset in range(0, len(unit_pcm16_16k), 1280):
        frame = unit_pcm16_16k[offset: offset + 1280]
        await ws.send(json.dumps({
            "type": "input_audio_buffer.append",
            "event_id": f"audio-{seq}",
            "audio": base64.b64encode(frame).decode(),
            "sglang": {"seq": seq, "t_start_ms": offset / 32},
        }))
        seq += 1
    while True:
        event = json.loads(await ws.recv())
        kind = event["type"]
        if kind == "response.function_call_arguments.done":
            output = run_tool(event["name"], json.loads(event["arguments"]))
            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "event_id": f"tool-{event['call_id']}",
                "item": {
                    "type": "function_call_output",
                    "call_id": event["call_id"],
                    "output": output,
                },
            }))
        elif kind == "response.output_audio.delta":
            play_pcm(base64.b64decode(event["delta"]))  # 24 kHz mono PCM16
        elif kind == "response.output_text.delta":
            print(event["delta"], end="")
        elif kind == "sglang.unit.decision":
            pass  # speak_probability, is_listen, end_of_turn
        elif kind == "sglang.unit.done":
            return
        elif kind == "error":
            raise RuntimeError(event["error"])

async def main(unit_pcm16_16k, reference_wav, voice_wav):
    async with websockets.connect("ws://localhost:8000/v1/realtime") as ws:
        assert json.loads(await ws.recv())["type"] == "session.created"
        await ws.send(json.dumps({
            "type": "session.update",
            "event_id": "cfg-1",
            "session": {
                "instructions": "You are a helpful voice agent.",
                "output_modalities": ["audio", "text"],
                "tools": [{
                    "type": "function",
                    "name": "get_weather",
                    "description": "Look up the weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }],
                "sglang": {
                    "post_audio_instructions": "<task prompt and tool definitions>",
                    "reference_audio": {
                        "media_type": "audio/wav",
                        "data": base64.b64encode(reference_wav).decode(),
                    },
                    "tts_reference_audio": {
                        "media_type": "audio/wav",
                        "data": base64.b64encode(voice_wav).decode(),
                    },
                    "sampling": {
                        "duplex_protocol": "fc",
                        "greedy": True,
                        "max_new_tokens_per_unit": 24,
                        "non_spoken_budget_while_listening": 45,
                        "non_spoken_budget_while_speaking": 25,
                        "tts_pad_protocol": "revised",
                        "force_listen_count": 0,
                        "strict_unit": True,
                        "log_prob": True,
                        "listen_speak_decision_mode": "binary",
                        "speak_threshold": 0.3,
                    },
                },
            },
        }))
        assert json.loads(await ws.recv())["type"] == "session.updated"
        await run_unit(ws, unit_pcm16_16k)
        await ws.send(json.dumps({"type": "sglang.input_audio.end", "event_id": "end-1"}))
        while True:
            event = json.loads(await ws.recv())
            if event["type"] == "sglang.input_audio.drained":
                break
        await ws.send(json.dumps({"type": "session.close", "event_id": "close-1"}))
```

Key events:

- `response.function_call_arguments.done` — completed tool call (`call_id`, `name`, JSON `arguments`).
- `conversation.item.create` with `item.type = "function_call_output"` — tool result returned to the session.
- `response.output_audio.delta` / `response.output_text.delta` — streamed audio / text.
- `sglang.unit.decision` — `speak_probability`, `is_listen`, `end_of_turn` (`is_listen` absent for an empty turn end).
- `sglang.unit.done` — unit finished; send the next unit.

## 5. Notes and Limitations

1. **FC vs continuous stream** — use the ordinary full-duplex protocol for conversation and narration; use the FC agent protocol only with a checkpoint whose tokenizer carries the FC slot tokens (`<ai_non_spoken_slot>`, `<input_event_slot>`, `<tool_call>`, etc.) and a deployment whose sampling sets `duplex_protocol: fc`.
2. **Lock-step FC** — send one unit, wait for events and `sglang.unit.done`, answer tool calls, then send the next unit. Keep `max_sessions: 1` for a lock-step client.
3. **Hybrid backbone** — linear-attention state cannot be restored from radix cache, so 5.5 configs disable radix cache on thinker/talker.
4. **Speech output** — `/v1/audio/speech` is non-streaming.
5. **Related pages** — [SGLang (SRT)](minicpm-o5_5_sglang.md) for plain vision-language serving; [vLLM-Omni](../vllm/minicpm-o5_5_vllm_omni.md) for the alternative realtime stack.
