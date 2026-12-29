# MiniCPM-o 5.5 — Overview

> The first **native full-duplex omnimodal agent model**: a **35B-A3B MoE** that listens, watches, speaks, reasons, and calls tools on a single timeline.

## Highlights

- **Full-duplex tool calling (OmniAgent-Flow).** Audio/video input, speech output, reasoning, and tool calls share one time-multiplexed timeline. The model can hear new instructions while speaking and keep talking while tools run.
- **DuFlex.** Developers can customize camera/screen input, what changes the model watches, when it speaks or acts silently, which tools it may call, and how results are presented (spoken, highlighted, or dynamic UI cards).
- **LES 2.0 on-device acceleration.** Lookahead Expert Scheduling now covers prefill as well as decode. Combined with layer-wise expert pruning, inter-layer parallelism, mixed-precision quantization, and NPU/GPU co-execution, memory drops from 42.4 GiB to **7.58 GiB** and frame-level P95 decision latency drops from 2.28 s to **0.88 s** on an iPad prototype.
- **Strong simplex performance.** 70.8 average on 74 visual-understanding benchmarks, 56.5 average on omnimodal understanding, 88.6 on VoiceBench, and 1.0% CER / 2.2% WER on Seed-TTS-Eval.
- **CPM-o Desktop.** A desktop full-duplex agent framework optimized for MiniCPM-o 5.5; see [`OpenBMB/CPM-o-Desktop`](https://github.com/OpenBMB/CPM-o-Desktop).

## Architecture

| Component | Details |
|---|---|
| Language backbone | Qwen3.5 MoE (`qwen3_5_moe_text`), 35B total / A3B active, 40 layers, 256 routed experts (top-8), hybrid Gated Delta Net linear attention + full attention, 256K context |
| Vision | SigLIP tower (27 layers, window-attention `vit_merger` inserted at layer 6) + `DownsampleMLP`; **canvas M-RoPE** (`rope.section_order = zyxt`); 16× default / 4× optional downsampling |
| Audio & speech | Streaming audio encoder (`MiniCPMOAudioMixin`), streaming Talker, causal StepAudio2 / Code2Wav vocoder (flow matching + HiFT) |
| Full-duplex protocol | Per 1-second unit: `<ai_spoken_slot>` (listen/speak decision + speech tokens) and `<ai_non_spoken_slot>` (reasoning + `<tool_call>`); tool results return through `<input_event_slot>` / `<tool_response_event>` |

## Engine support

| Engine | What it serves | Upstream PR | Guide |
|---|---|---|---|
| **vLLM** | Text, image, video, and audio input → **text output** (simplex) | [#76852](https://github.com/vllm-project/vllm/pull/76852) (merged) | [vLLM](deployment/vllm.html) |
| **vLLM-Omni** | Realtime `/v1/realtime` WebSocket: full-duplex audio/video in, text + speech out, FC tools | [#12930](https://github.com/vllm-project/vllm-omni/pull/12930), [#13183](https://github.com/vllm-project/vllm-omni/pull/13183) (merged) | [vLLM-Omni](deployment/vllm-omni.html) |
| **SGLang** | Vision-language simplex (image / multi-image / sliced image → text), TP=2 | [#61203](https://github.com/sgl-project/sglang/pull/61203), [#62405](https://github.com/sgl-project/sglang/pull/62405) (open) | [SGLang](deployment/sglang.html) |
| **SGLang-Omni** | Chat, `/v1/audio/speech`, realtime full-duplex, FC Omni Agent | [#5927](https://github.com/sgl-project/sglang-omni/pull/5927) (merged) | [SGLang-Omni](deployment/sglang-omni.html) |
| **llama.cpp** | GGUF conversion + `llama-mtmd-cli` for **text + vision** | [#35686](https://github.com/ggml-org/llama.cpp/pull/35686) (merged) | [llama.cpp](deployment/llamacpp.html) |
| **llama.cpp-omni** | Full-stack C++ realtime duplex (LLM + vision + audio + TTS + Token2Wav) on Apple Silicon | [#207](https://github.com/tc-mb/llama.cpp-omni/pull/207), [#215](https://github.com/tc-mb/llama.cpp-omni/pull/215) (merged) | [llama.cpp-omni](deployment/llama-cpp-omni.html) |

> [!NOTE]
> As of the 2026-12-29 release, engine support has different scopes:
>
> - Plain **vLLM** and **SGLang** are simplex understanding with **text output** only. **Audio/TTS, full-duplex streaming, and FC tool calling** require **vLLM-Omni**, **SGLang-Omni**, or **llama.cpp-omni**.
> - The stock vLLM 0.35.0 build does not include MiniCPM-o 5.5 yet; build from a commit containing PR #76852 until a release ships with it. SGLang support is still pending merge.
> - Upstream **llama.cpp** converts only the language model and vision projector; audio and TTS parts are not converted.
> - **Transformers** inference code for MiniCPM-o 5.5 is not published yet.

## Model repositories

- Base checkpoint: [`openbmb/MiniCPM-o-5_5`](https://huggingface.co/openbmb/MiniCPM-o-5_5) · [`OpenBMB/MiniCPM-o-5_5`](https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5)
- GGUF release: `MiniCPM-o-5_5-gguf` on Hugging Face / ModelScope, laid out for `llama.cpp-omni` (`audio/`, `vision/`, `tts/`, `token2wav-gguf/`); see [llama.cpp-omni](deployment/llama-cpp-omni.html#2-weights-download-verify-and-layout).
- Official repositories: [`OpenBMB/MiniCPM-o`](https://github.com/OpenBMB/MiniCPM-o) · [`OpenBMB/MiniCPM-o-Demo`](https://github.com/OpenBMB/MiniCPM-o-Demo) (`o5.5` branch for the 5.5 web stack)

## Quick starts

- **vLLM** — multimodal chat / offline inference: [vLLM](deployment/vllm.html)
- **vLLM-Omni** — realtime full-duplex speech and FC tools on H100: [vLLM-Omni](deployment/vllm-omni.html)
- **SGLang / SGLang-Omni** — native vision serving (PR pending) and full omni + FC serving: [SGLang](deployment/sglang.html), [SGLang-Omni](deployment/sglang-omni.html)
- **llama.cpp** — convert to GGUF and run text + vision locally: [llama.cpp](deployment/llamacpp.html)
- **llama.cpp-omni** — on-device full stack (Apple Silicon): [llama.cpp-omni](deployment/llama-cpp-omni.html)
