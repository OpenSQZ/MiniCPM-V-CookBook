# MiniCPM-o 5.5 — SGLang (SRT) Deployment

This page covers **plain SGLang (SRT)** serving of MiniCPM-o 5.5 for vision-language understanding with text output. For speech, realtime full-duplex, and FC tool calling, see [SGLang-Omni](minicpm-o5_5_sglang_omni.md).

> [!NOTE]
> MiniCPM-o 5.5 support is **not yet merged into upstream SGLang** ([PR #61203](https://github.com/sgl-project/sglang/pull/61203), [#62405](https://github.com/sgl-project/sglang/pull/62405)). Build from a branch containing both PRs until maintainers merge them.
>
> Scope of this path: MiniCPM-o 5.5 keeps the flat `MiniCPMO` checkpoint config with `text_model_type = qwen3_5_moe_text`, reuses the MiniCPM-V 4.7 vision stack / Qwen3.5 hybrid MoE LLM / canvas M-RoPE, and **skips audio and TTS weights**. Audio and video inputs are rejected in this path.

## 1. Installing SGLang

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang

# Fetch and switch to a build containing PR #61203 and #62405
git fetch origin pull/61203/head:o55-pr61203 pull/62405/head:o55-pr62405
git checkout -B minicpmo5_5 o55-pr61203
git merge o55-pr62405   # if #61203 does not already contain #62405

pip install --upgrade pip
pip install -e "python[all]"
```

Install FlashInfer matching your `(torch, CUDA)` combination (see the [FlashInfer wheel index](https://flashinfer.ai/whl/) / [SGLang install guide](https://docs.sglang.ai/start/install.html)).

## 2. Launching the Server

MiniCPM-o 5.5 is a 35B-A3B MoE model (~72 GB BF16 weights). The PR was validated with **TP=2** on two 80 GB GPUs:

```bash
python -m sglang.launch_server \
    --model-path openbmb/MiniCPM-o-5_5 \
    --port 30000 \
    --trust-remote-code \
    --tp-size 2
```

Local checkpoint:

```bash
python -m sglang.launch_server \
    --model-path /path/to/MiniCPM-o-5_5 \
    --port 30000 \
    --trust-remote-code \
    --tp-size 2
```

Notes:

- The checkpoint's own `chat_template.jinja` is used (legacy `minicpmo` template matching excludes 4.6+ / 5.5 paths).
- The hybrid GDN (linear attention) backbone enables the mamba radix-cache path automatically.
- Vision uses the MiniCPM-V 4.7 pipeline with **16×** downsampling by default and optional **4×** mode (4× more visual tokens).

## 3. Calling the Service

### 3.1 Single Image (curl)

```bash
curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiniCPM-o-5_5",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "What is in this image?"},
        {
          "type": "image_url",
          "image_url": {
            "url": "https://github.com/OpenSQZ/MiniCPM-V-CookBook/blob/main/inference/assets/airplane.jpeg?raw=true"
          }
        }
      ]
    }],
    "max_tokens": 300
  }'
```

### 3.2 Single / Multi-image (OpenAI client)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="None")

response = client.chat.completions.create(
    model="MiniCPM-o-5_5",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Compare these two images."},
            {"type": "image_url", "image_url": {"url": "./assets/airplane.jpeg"}},
            {"type": "image_url", "image_url": {"url": "./assets/car.png"}},
        ],
    }],
    max_tokens=512,
    extra_body={
        "stop_token_ids": [248044, 248046],
        "chat_template_kwargs": {"enable_thinking": False},
    },
)

print(response.choices[0].message.content)
```

- Local paths and base64 data URLs are both accepted for `image_url`.
- High-resolution / sliced images and multi-image prompts use the same 4.7 image pipeline.
- Thinking is disabled by default; enable with `chat_template_kwargs={"enable_thinking": True}`.
- Recommended sampling: `temperature=0.6`, `top_p=0.95`, `top_k=20` (checkpoint `generation_config.json`).

> Audio input, speech output, full-duplex streaming, and FC tool calling are **not** supported by this plain SGLang path — use [SGLang-Omni](minicpm-o5_5_sglang_omni.md).
