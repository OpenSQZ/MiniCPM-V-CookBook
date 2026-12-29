# AWQ

> [!NOTE]
> **Support:** MiniCPM-o 5.5 (35B-A3B)

> [!NOTE]
> **Use `llm-compressor` for a clean 4-bit checkpoint.** MiniCPM-o 5.5 **35B-A3B** keeps its MoE
> routed experts as fused 3D parameters; plain AutoAWQ only quantizes `nn.Linear` and would skip
> them (~94% of params). The published `-AWQ` checkpoint is a **`compressed-tensors` W4A16**
> checkpoint produced with `llm-compressor` (only the routed experts `gate_proj` / `up_proj` /
> `down_proj` are quantized; vision tower, audio encoder, merger/resampler, TTS, audio projection
> layer, embeddings, `lm_head`, attention / linear-attention, router `gate`, and shared experts
> stay BF16). It loads directly with vLLM.

## Method 1 — Use the pre-quantized checkpoint with vLLM

### 1. Download

```bash
# HuggingFace
git clone https://huggingface.co/openbmb/MiniCPM-o-5_5-AWQ
# ModelScope
modelscope download --model OpenBMB/MiniCPM-o-5_5-AWQ --local_dir ./MiniCPM-o-5_5-AWQ
```

### 2. Run with vLLM

Requires a vLLM build containing [PR #76852](https://github.com/vllm-project/vllm/pull/76852) (stock 0.35.0 lacks MiniCPM-o 5.5).

```python
from openai import OpenAI
import base64

client = OpenAI(api_key="token-abc123", base_url="http://localhost:8000/v1")

with open("./assets/airplane.jpeg", "rb") as f:
    image = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("utf-8")

resp = client.chat.completions.create(
    model="openbmb/MiniCPM-o-5_5-AWQ",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Please describe this image"},
            {"type": "image_url", "image_url": {"url": image}},
        ],
    }],
    extra_body={"stop_token_ids": [248044, 248046]},
)
print(resp.choices[0].message.content)
```

Launch the server the same way as the BF16 checkpoint (see [vLLM deployment](../../deployment/vllm/minicpm-o5_5_vllm.md)):

```bash
vllm serve openbmb/MiniCPM-o-5_5-AWQ --trust-remote-code --max-model-len 4096 --dtype auto
```

An offline example with `vllm.LLM`:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openbmb/MiniCPM-o-5_5-AWQ",
    max_model_len=4096,
    trust_remote_code=True,
    limit_mm_per_prompt={"image": 5},
)
out = llm.chat(
    [{"role": "user", "content": [{"type": "text", "text": "(<image>./</image>)\nPlease describe this image"}]}],
    sampling_params=SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=1024,
                                   stop_token_ids=[248044, 248046]),
)
print(out[0].outputs[0].text)
```

## Method 2 — Quantize yourself with llm-compressor

### 1. Install

```bash
pip install llmcompressor
```

> MiniCPM-o's dynamic modeling code imports `librosa` / `soundfile` in audio paths even for
> text-only quantization. Either install them, or stub them out (`transformers` import checker
> must not reject the dynamic module) as in the `llm-compressor` recipe below.

### 2. Recipe

The recipe targets only the routed MoE expert `nn.Linear` modules and keeps everything else in BF16:

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset

MODEL = "openbmb/MiniCPM-o-5_5"
SAVE = "./MiniCPM-o-5_5-AWQ"

# 30,720 routed-expert linears: 40 layers x 256 experts x (gate_proj, up_proj, down_proj)
EXPERT_TARGETS = r"re:^llm\.model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"

IGNORE = [
    r"re:^llm\.lm_head.*",
    r"re:^llm\.model\.embed_tokens.*",
    r"re:^vpm\..*",
    r"re:^vit_merger\..*",
    r"re:^resampler\..*",
    r"re:^apm\..*",
    r"re:^audio_projection_layer\..*",
    r"re:^audio_avg_pooler\..*",
    r"re:^tts\..*",
    r"re:^llm\.model\.layers\.\d+\.self_attn\..*",
    r"re:^llm\.model\.layers\.\d+\.linear_attn\..*",
    r"re:^llm\.model\.layers\.\d+\.mlp\.gate$",
    r"re:^llm\.model\.layers\.\d+\.mlp\.shared_expert.*",
]

model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

# Calibration: tatsu-lab/alpaca formatted with the MiniCPM-o chat template
# (system/user/assistant, add_generation_prompt=True), 32 samples x 256 tokens
ds = load_dataset("tatsu-lab/alpaca", split="train")
calib = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": x["instruction"]}],
        tokenize=False, add_generation_prompt=True,
    )
    for x in ds.select(range(32))
]

recipe = QuantizationModifier(
    targets="Linear",
    scheme="W4A16",
    group_size=128,
    ignore=IGNORE,
)
# Use the llm-compressor AWQ mapping path (duo_scaling="both", n_grid=10),
# scoped to llm.model.* routed experts.
oneshot(
    model=model,
    recipe=recipe,
    dataset=calib,
    num_calibration_samples=32,
    max_seq_length=256,
)

model.save_pretrained(SAVE, save_compressed=True)
tokenizer.save_pretrained(SAVE)
```

> The exact recipe used for the released `-AWQ` checkpoint is shipped as `recipe.yaml` in that
> repository (`method: AWQ`, `scheme: W4A16`, `format: pack-quantized`, `group_size: 128`,
> `num_bits: 4`, `symmetric: true`).

### Recommended sampling parameters

`temperature=0.6`, `top_p=0.95`, `top_k=20`, `stop_token_ids=[248044, 248046]`.
