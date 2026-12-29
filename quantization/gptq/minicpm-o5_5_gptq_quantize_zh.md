# GPTQ

> [!NOTE]
> **支持：** MiniCPM-o 5.5（35B-A3B）

> [!NOTE]
> **4-bit 量化请使用 `llm-compressor`。** MiniCPM-o 5.5 **35B-A3B** 的路由专家以融合参数存放，
> AutoGPTQ 只能量化 `nn.Linear`，无法处理。发布的 `-GPTQ` 权重是用 `llm-compressor` 生成的
> **`compressed-tensors` W4A16** 权重（仅量化路由专家；多模态 / 注意力 / router / shared expert
> 保持 BF16），可直接由 vLLM 加载。GGUF 变体见 [GGUF 指南](../gguf/minicpm-o5_5_gguf_quantize.md)。

## 方式一 —— 使用预量化权重 + vLLM

### 1. 下载

```bash
# HuggingFace
git clone https://huggingface.co/openbmb/MiniCPM-o-5_5-GPTQ
# ModelScope
modelscope download --model OpenBMB/MiniCPM-o-5_5-GPTQ --local_dir ./MiniCPM-o-5_5-GPTQ
```

### 2. 使用 vLLM 运行

需要包含 [PR #76852](https://github.com/vllm-project/vllm/pull/76852) 的 vLLM 构建（官方 0.35.0 尚未支持 MiniCPM-o 5.5）。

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
    [{"role": "user", "content": [{"type": "text", "text": "(<image>./</image>)\n请描述这张图片"}]}],
    sampling_params=SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=1024,
                                   stop_token_ids=[248044, 248046]),
)
print(out[0].outputs[0].text)
```

## 方式二 —— 使用 llm-compressor 自行量化

### 1. 安装

```bash
pip install llmcompressor
```

### 2. 配方

量化范围与 AWQ 相同：仅 30,720 个路由专家 `nn.Linear`，其余保持 BF16。校准数据为
`tatsu-lab/alpaca` + MiniCPM-o 对话模板（GPTQ 用 512 条 × 2048 tokens），`block_size=128`、
`dampening_frac=0.01`。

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

> 发布版 `-GPTQ` 使用的完整配方随仓库提供（`recipe.yaml`：`method: GPTQ`、`scheme: W4A16`、
> `format: pack-quantized`、`group_size: 128`、`num_bits: 4`、`symmetric: true`、
> `block_size: 128`、`dampening_frac: 0.01`）。

### 推荐采样参数

`temperature=0.6`、`top_p=0.95`、`top_k=20`、`stop_token_ids=[248044, 248046]`。
