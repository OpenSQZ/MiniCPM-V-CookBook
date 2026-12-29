# MiniCPM-V & o Cookbook

Cook up amazing AI applications effortlessly with **MiniCPM-V**, **MiniCPM-o**, and the **MiniCPM LLM** series — bringing text, vision, speech, and live-streaming capabilities right to your fingertips.

## What's new

- 🎉 **MiniCPM-o 5.5** released — the first **native full-duplex omnimodal agent model**: **35B-A3B MoE** (Qwen3.5 hybrid backbone), SigLIP canvas M-RoPE vision, streaming audio + TTS, and full-duplex **Function Calling** (FC Omni Agent) on a 1-second slot timeline.
  - Overview: [MiniCPM-o 5.5](o5.5/overview.html)
  - Deployment: [vLLM](o5.5/deployment/vllm.html) · [vLLM-Omni](o5.5/deployment/vllm-omni.html) · [SGLang](o5.5/deployment/sglang.html) · [SGLang-Omni](o5.5/deployment/sglang-omni.html) · [llama.cpp](o5.5/deployment/llamacpp.html) · [llama.cpp-omni](o5.5/deployment/llama-cpp-omni.html)
  - Quantization: [GGUF](o5.5/quantization/gguf.html) · [AWQ](o5.5/quantization/awq.html) · [GPTQ](o5.5/quantization/gptq.html)
- 🎉 **MiniCPM-V 4.7** released — two sizes (**1B** dense + **35B-A3B** MoE), SigLIP **canvas M-RoPE** vision tower, 256K context.
  - Inference: [Single-image QA](v4.7/inference/single-image.html) · [Multi-image QA](v4.7/inference/multi-images.html) · [Video](v4.7/inference/video-understanding.html) · [OCR](v4.7/inference/ocr.html) · [PDF](v4.7/inference/pdf-parse.html) · [Grounding](v4.7/inference/grounding.html)
  - Deployment: [vLLM](v4.7/deployment/vllm.html) · [SGLang](v4.7/deployment/sglang.html) · [llama.cpp](v4.7/deployment/llamacpp.html) · [Ollama](v4.7/deployment/ollama.html)
  - Quantization: [GGUF](v4.7/quantization/gguf.html) · [BNB](v4.7/quantization/bnb.html) · [AWQ](v4.7/quantization/awq.html) · [FP8 / INT4](v4.7/quantization/llmcompressor.html)

## Pick the right recipe

### Individuals

Effortless inference on your own machine — runs on **CPU + GPU**, **macOS / Linux / Windows**, even on phones.

- [Ollama](v4.7/deployment/ollama.html) — easiest setup
- [llama.cpp](v4.7/deployment/llamacpp.html) — fastest CPU inference
- [iOS demo](shared/demos/ios.html) — runs on iPhone / iPad

### Enterprises

High-throughput, scalable serving:

- [vLLM](v4.7/deployment/vllm.html) — production-grade GPU inference
- [SGLang](v4.7/deployment/sglang.html) — high-throughput GPU inference

### Researchers

Train / fine-tune / customize:

- [Transformers full / LoRA](shared/finetune/full.html)
- [LLaMA-Factory](shared/finetune/llamafactory.html)
- [SWIFT](shared/finetune/swift.html)
- [Align-anything](shared/finetune/align-anything.html)

## Versions

This cookbook tracks all currently supported MiniCPM releases:

### MiniCPM-V

| Version | Status | Modality | Size | Highlights | Context |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **4.7** *(latest)* | Recommended | Image, Video | 1B / 35B-A3B | Two sizes (dense + MoE), canvas M-RoPE vision tower | 256K |
| 4.6 | Stable | Image, Video | ~1.2B | Phone-ready edge MLLM, LLaVA-UHD v4 vision tower | 256K |
| 4.5 | Stable | Image, Video | 9B | Image + video understanding, optional thinking mode | 32K |

### MiniCPM-o

| Version | Status | Modality | Size | Highlights | Context |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **5.5** *(latest)* | Recommended | Image, Video, Audio, Speech | 35B-A3B | Native full-duplex omnimodal agent, FC tool calling, LES 2.0 on-device | 256K |
| 4.5 | Stable | Image, Video, Audio | 9B | End-to-end omnimodal (vision + speech + TTS), full-duplex streaming | 32K |

### MiniCPM (LLM)

| Version | Status | Modality | Size | Highlights | Context |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **4.1** *(latest)* | Recommended | Text | 8B | Hybrid reasoning, EAGLE3, InfLLM-V2 | 128K |
| 4 | Stable | Text | 0.5B / 8B | InfLLM-V2, FRSpec speculative decoding | 128K |
| SALA | Research | Text | 8B | Sparse + linear hybrid attention | 1M+ |

Use the **version switcher** in the sidebar to jump between releases.

## Resources

- 🤗 [HuggingFace](https://huggingface.co/openbmb)
- 🤖 [ModelScope](https://modelscope.cn/organization/OpenBMB)
- 📖 [Technical Blog](https://huggingface.co/papers/2509.18154)
- 💬 [Discord](https://discord.gg/rftuRMbqzf)
- 🐛 [Open an Issue](https://github.com/OpenBMB/MiniCPM-o/issues)
