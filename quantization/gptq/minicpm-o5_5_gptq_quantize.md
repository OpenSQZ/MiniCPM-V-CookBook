# GPTQ

> [!NOTE]
> **Support:** MiniCPM-o 5.5 (35B-A3B)

> [!NOTE]
> **Use `llm-compressor` for a clean 4-bit checkpoint.** MiniCPM-o 5.5 **35B-A3B** stores its MoE
> routed experts as fused parameters, which AutoGPTQ cannot quantize (it only handles `nn.Linear`).
> The published `-GPTQ` checkpoint is a **`compressed-tensors` W4A16** checkpoint produced with
> `llm-compressor` (only the routed experts are quantized; all multimodal / attention / router /
> shared-expert weights stay BF16) and loads directly with vLLM. For GGUF variants see the
> [GGUF guide](../gguf/minicpm-o5_5_gguf_quantize.md).

## Method 1 — Use the pre-quantized checkpoint with vLLM

### 1. Download

```bash
# HuggingFace
git clone https://huggingface.co/openbmb/MiniCPM-o-5_5-GPTQ
# ModelScope
modelscope download --model OpenBMB/MiniCPM-o-5_5-GPTQ --local_dir ./MiniCPM-o-5_5-GPTQ
```

### 2. Run with vLLM

Requires a vLLM build containing [PR #76852](https://github.com/vllm-project/vllm/pull/76852) (stock 0.35.0 lacks MiniCPM-o 5.5).

```bash
vllm serve openbmb/MiniCPM-o-5_5-GPTQ --trust-remote-code --max-model-len 4096 --dtype auto
```

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openbmb/MiniCPM-o-5_5-GPTQ",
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

### 2. Recipe

Same scope as AWQ: only the 30,720 routed-expert `nn.Linear` modules are quantized, everything
else in BF16. Calibration uses `tatsu-lab/alpaca` with the MiniCPM-o chat template
(512 samples × 2048 tokens for GPTQ), `block_size=128`, `dampening_frac=0.01`.

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset

MODEL = "openbmb/MiniCPM-o-5_5"
SAVE = "./MiniCPM-o-5_5-GPTQ"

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

ds = load_dataset("tatsu-lab/alpaca", split="train")
calib = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": x["instruction"]}],
        tokenize=False, add_generation_prompt=True,
    )
    for x in ds.select(range(512))
]

recipe = GPTQModifier(
    targets="Linear",
    scheme="W4A16",
    group_size=128,
    ignore=IGNORE,
    dampening_frac=0.01,
)
oneshot(
    model=model,
    recipe=recipe,
    dataset=calib,
    num_calibration_samples=512,
    max_seq_length=2048,
)

model.save_pretrained(SAVE, save_compressed=True)
tokenizer.save_pretrained(SAVE)
```

> The exact recipe used for the released `-GPTQ` checkpoint is shipped as `recipe.yaml` in that
> repository (`method: GPTQ`, `scheme: W4A16`, `format: pack-quantized`, `group_size: 128`,
> `num_bits: 4`, `symmetric: true`, `block_size: 128`, `dampening_frac: 0.01`).

### Recommended sampling parameters

`temperature=0.6`, `top_p=0.95`, `top_k=20`, `stop_token_ids=[248044, 248046]`.
