# MiniCPM-o 5.5 — vLLM Deployment Guide

This guide covers serving MiniCPM-o 5.5 with **plain vLLM** for offline inference and OpenAI-compatible APIs.

> [!NOTE]
> MiniCPM-o 5.5 support has been merged into upstream vLLM ([PR #76852](https://github.com/vllm-project/vllm/pull/76852)), but the stock **vLLM 0.35.0** build does not include it yet. Build from a commit containing that PR until a release ships with it.

## 1. Environment Setup

### 1.1 Install vLLM

```bash
# Create a clean conda environment
conda create -n vllm-o55 python=3.12
conda activate vllm-o55

# Clone and build vLLM (use a commit containing PR #76852)
git clone https://github.com/vllm-project/vllm.git
cd vllm
MAX_JOBS=6 VLLM_USE_PRECOMPILED=1 pip install --editable . -v --progress-bar=on

# Optional multimodal extras
pip install "vllm[video]"
pip install "vllm[audio]"
```

Verify that the model class is importable in the serving environment:

```bash
python -c "from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5; print('ok')"
```

> [!TIP]
> The BF16 language backbone has 35B total / A3B active parameters (~72 GB of weights). One 80 GB GPU (e.g. H100) is the practical minimum; use `--tensor-parallel-size 2` or a pre-quantized checkpoint (`openbmb/MiniCPM-o-5_5-AWQ` / `-GPTQ`) when memory is tight.

## 2. API Service Deployment

### 2.1 Launch API Service

```bash
vllm serve openbmb/MiniCPM-o-5_5 \
    --dtype auto \
    --max-model-len 4096 \
    --api-key token-abc123 \
    --gpu-memory-utilization 0.9 \
    --trust-remote-code \
    --limit-mm-per-prompt '{"image": 5, "video": 2, "audio": 2}'
```

If the model does not fit on one GPU:

```bash
vllm serve openbmb/MiniCPM-o-5_5 \
    --tensor-parallel-size 2 \
    --dtype auto \
    --max-model-len 4096 \
    --api-key token-abc123 \
    --gpu-memory-utilization 0.9 \
    --trust-remote-code
```

**Parameter description:**

- `<model_path>` / `openbmb/MiniCPM-o-5_5`: Hugging Face ID or local path to the checkpoint
- `--tensor-parallel-size`: Number of GPUs to shard the model across (35B-A3B MoE also benefits from expert parallelism via `--enable-expert-parallel`)
- `--max-model-len`: Maximum context length
- `--gpu-memory-utilization`: Fraction of GPU memory for weights and KV cache
- `--trust-remote-code`: Required to load the checkpoint modeling code
- `--limit-mm-per-prompt`: Maximum number of media items per prompt

The chat template disables thinking by default (`enable_thinking=false`). Enable it at launch with `--chat-template-kwargs '{"enable_thinking": true}'`, or per request via `extra_body={"chat_template_kwargs": {"enable_thinking": true}}`.

### 2.2 Image Inference

```python
from openai import OpenAI
import base64

openai_api_key = "token-abc123"
openai_api_base = "http://localhost:8000/v1"

client = OpenAI(api_key=openai_api_key, base_url=openai_api_base)

with open("./assets/airplane.jpeg", "rb") as file:
    image = "data:image/jpeg;base64," + base64.b64encode(file.read()).decode("utf-8")

chat_response = client.chat.completions.create(
    model="openbmb/MiniCPM-o-5_5",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Please describe this image"},
            {"type": "image_url", "image_url": {"url": image}},
        ],
    }],
    extra_body={"stop_token_ids": [248044, 248046]},
)

print(chat_response.choices[0].message.content)
```

### 2.3 Audio Inference

```python
from openai import OpenAI
import base64

client = OpenAI(api_key="token-abc123", base_url="http://localhost:8000/v1")

with open("./audio/audio.wav", "rb") as audio_file:
    audio_base64 = base64.b64encode(audio_file.read()).decode("utf-8")

chat_response = client.chat.completions.create(
    model="openbmb/MiniCPM-o-5_5",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Please transcribe and describe this audio"},
            {
                "type": "audio_url",
                "audio_url": {"url": f"data:audio/wav;base64,{audio_base64}"},
            },
        ],
    }],
    extra_body={"stop_token_ids": [248044, 248046]},
)

print(chat_response.choices[0].message.content)
```

### 2.4 Video Inference

```python
from openai import OpenAI
import base64

client = OpenAI(api_key="token-abc123", base_url="http://localhost:8000/v1")

with open("./videos/video.mp4", "rb") as video_file:
    video_base64 = base64.b64encode(video_file.read()).decode("utf-8")

chat_response = client.chat.completions.create(
    model="openbmb/MiniCPM-o-5_5",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Please describe this video"},
            {
                "type": "video_url",
                "video_url": {"url": f"data:video/mp4;base64,{video_base64}"},
            },
        ],
    }],
    extra_body={"stop_token_ids": [248044, 248046]},
)

print(chat_response.choices[0].message.content)
```

### 2.5 Interleaved Multimodal Input

MiniCPM-o 5.5 supports text, image, video, and audio in a single prompt. The original media order is preserved:

```python
chat_response = client.chat.completions.create(
    model="openbmb/MiniCPM-o-5_5",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Here is a reference audio, an image, and a video:"},
            {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{audio_base64}"}},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
            {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{video_base64}"}},
            {"type": "text", "text": "Summarize how they relate to each other."},
        ],
    }],
    extra_body={"stop_token_ids": [248044, 248046]},
)
```

### 2.6 Multi-turn Conversation

For multi-turn multimodal sessions, raise the per-prompt media limits at launch, e.g.:

```bash
vllm serve openbmb/MiniCPM-o-5_5 \
    --trust-remote-code --max-model-len 4096 \
    --limit-mm-per-prompt '{"image": 5, "video": 2, "audio": 2}'
```

Then append `assistant` messages to `messages` between turns as in the standard OpenAI chat loop.

## 3. Offline Inference

```python
from vllm import LLM, SamplingParams

MODEL = "openbmb/MiniCPM-o-5_5"

llm = LLM(
    model=MODEL,
    max_model_len=4096,
    trust_remote_code=True,
    limit_mm_per_prompt={"image": 5, "video": 2, "audio": 2},
)

messages = [{
    "role": "user",
    "content": [
        {"type": "text", "text": "Please describe this image"},
        {"type": "image_url", "image_url": {"url": "file://./assets/airplane.jpeg"}},
    ],
}]

outputs = llm.chat(
    messages,
    sampling_params=SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=1024,
        stop_token_ids=[248044, 248046],
    ),
)
print(outputs[0].outputs[0].text)
```

`LLM.chat` and `LLM.generate` produce identical prompt token IDs for this checkpoint; with `LLM.generate` pass the rendered prompt and `multi_modal_data={"image": image}` / `{"audio": ...}` / `{"video": ...}` as usual.

## 4. Notes

1. **Text output only.** Plain vLLM is simplex multimodal understanding → **text**. Speech synthesis, full-duplex streaming, and FC tool calling need **vLLM-Omni**, **SGLang-Omni**, or **llama.cpp-omni**.
2. **Model path** — replace IDs with a local path if you run offline.
3. **Media limits** — set `--limit-mm-per-prompt` for multi-image / multi-turn workloads.
4. **Recommended sampling** — the checkpoint's `generation_config.json` uses `temperature=0.6`, `top_p=0.95`, `top_k=20`.
5. **Quantized checkpoints** — `openbmb/MiniCPM-o-5_5-AWQ` and `openbmb/MiniCPM-o-5_5-GPTQ` (compressed-tensors W4A16) load with the same commands and require the same vLLM build containing PR #76852.
