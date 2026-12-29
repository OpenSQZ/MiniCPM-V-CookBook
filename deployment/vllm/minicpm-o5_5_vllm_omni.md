# MiniCPM-o 5.5 — vLLM-Omni Realtime Duplex Deployment

Plain vLLM covers simplex multimodal understanding → text. **vLLM-Omni** adds the realtime WebSocket `/v1/realtime` path: full-duplex 1-second audio units (optionally paired with video frames), listen/speak decisions, text output, speech synthesis, and function calling.

> [!NOTE]
> Merged in upstream vLLM-Omni ([PR #12930](https://github.com/vllm-project/vllm-omni/pull/12930), [#13183](https://github.com/vllm-project/vllm-omni/pull/13183)). The recipe lives at `recipes/OpenBMB/MiniCPM-o-5_5-H100.md`, and the API contract is documented at `docs/serving/realtime_duplex_api.md#minicpm-o-55`.

## 1. Checkpoint and Software Requirements

Set `MODEL_PATH` to a local snapshot of `openbmb/MiniCPM-o-5_5`. The config must specify `text_model_type = qwen3_5_moe_text` and 16× vision downsampling; the tokenizer/processor must support duplex sessions.

| Component | Requirement |
|---|---|
| vLLM | A build providing `MiniCPMO5_5` in `vllm.model_executor.models.minicpmo5_5` |
| vLLM-Omni | A checkout containing both deploy profiles (Thinker + Speech) with the CUDA runtime installed |
| Speech profile only | Causal StepAudio2 from `minicpmo-utils[tts]>=2.0.2`, a working WAV decoder, and `assets/token2wav_causal_vocoder` under the checkpoint |

The stock **vLLM 0.35.0** build lacks this model. Until a compatible release is available, use a build containing [vLLM PR #76852](https://github.com/vllm-project/vllm/pull/76852). The default CUDA image alone is insufficient — verify both versions and the model import before allocating devices:

```bash
python -m pip show vllm vllm-omni
python -c "from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5"
```

For the speech profile, also verify that StepAudio2 imports and the reference WAV decodes:

```bash
python -c "from stepaudio2 import Token2wav; import torchaudio; torchaudio.load('reference.wav')"
```

> If your `torchaudio` build uses TorchCodec, make sure it can load the FFmpeg shared libraries.

## 2. Profiles and Hardware Placement

Both profiles use **2× 80 GB NVIDIA H100** with TP2:

| Profile | H100 placement | Settings |
|---|---|---|
| **Thinker** (`vllm_omni/deploy/minicpmo_5_5.yaml`) | GPUs 0 and 1 | BF16, TP2, up to 8 sessions |
| **Speech** (`vllm_omni/deploy/minicpmo_5_5_audio.yaml`) | Thinker on GPUs 0 and 1, Talker on GPU 0, vocoder on GPU 1 | BF16 Thinker, TP2, up to 8 sessions |

The TP2 speech profile sets `gpu_memory_utilization` to 0.67 per Thinker rank, 0.15 for the Talker, and 0.18 for the vocoder. When running multiple instances, assign each instance a separate pair of visible GPUs.

> [!IMPORTANT]
> Launching **without** either profile selector defaults to a different three-stage deployment that requires the unsharded Thinker, caches, and graphs to fit on GPU 0. Use the commands below for 2× H100.

Run from the vLLM-Omni repository root. Use **one profile at a time**.

```bash
export MODEL_PATH=/path/to/MiniCPM-o-5_5
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$HOME/.cache/flashinfer}"
```

### 2.1 Thinker-only Profile (Text)

```bash
VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=thinker \
    vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800
```

Allow up to **30 minutes** for cold initialization; reuse a writable FlashInfer cache across launches with the same CUDA / GPU configuration.

### 2.2 Speech Profile (Text + Speech)

```bash
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800 \
    --deploy-config vllm_omni/deploy/minicpmo_5_5_audio.yaml
```

## 3. Verification

```bash
curl -fsS http://127.0.0.1:8099/health
```

- **Text:** open a duplex session against `ws://127.0.0.1:8099/v1/realtime` using the served model name and `create_duplex_session_config(modalities=("text",))`, send a spoken question, and inspect the response text when the model speaks.
- **Speech:** run the shared interruption client in a second terminal with the same `MODEL_PATH`, providing two mono 16 kHz PCM16 input files and a reference voice (the MiniCPM-o 4.5 preset configures the shared audio transport):

```bash
python examples/online_serving/barge_in_client.py \
    --url ws://127.0.0.1:8099/v1/realtime --model "$MODEL_PATH" \
    --preset minicpmo_4_5 --ref-audio reference.wav \
    --question-wav question.wav --interrupt-wav follow_up.wav \
    --output-dir ./duplex_out
```

Check that spoken responses produce playable 24 kHz WAV files and that the session closes. A **Listen** decision alone produces no waveform. Repeat without `--ref-audio` to use the bundled `assets/ref_audio_en.wav` (or `assets/ref_audio_zh.wav` when absent). On explicit cancellation the runner discards the interrupted request and starts a new epoch; do not assume the old request's KV cache survives cancellation.

## 4. Supported Features

| Feature | Status |
|---|---|
| Realtime duplex (`/v1/realtime`) | Both profiles use the realtime WebSocket endpoint |
| Canvas positions & turn policy | Unsliced frames, fixed slot protocol per session, sliding window **off** |
| Function calling | Declare tools at session creation and return each result **before** sending the next observation |
| Speech synthesis | Three-stage profile only, with a 4,096-position Talker budget per turn |
| Offline inference, HTTP chat completions, action capture | Outside these profiles (use plain vLLM for simplex chat) |

## 5. Notes

1. **Cold start** — model loading and graph capture can take tens of minutes; keep `--stage-init-timeout 1800 --init-timeout 1800`, and keep the FlashInfer cache directory writable and persistent.
2. **Sessions** — each profile supports up to 8 concurrent sessions; multi-instance deployments must pin each instance to its own GPU pair.
3. **Tool-calling** — declare tool schemas at session creation; the client runs each tool and sends the result back before the next observation. Do not batch tool results across observations.
4. **Data flow** — input is mono 16 kHz PCM16 in one-second units (optionally with a video frame); output speech is mono 24 kHz PCM16.
5. **Related pages** — [vLLM](minicpm-o5_5_vllm.md) for simplex offline / HTTP serving; [SGLang-Omni](../sglang/minicpm-o5_5_sglang_omni.md) for the alternative realtime stack.
