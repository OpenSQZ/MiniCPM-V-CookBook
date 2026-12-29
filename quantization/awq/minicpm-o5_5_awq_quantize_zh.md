# AWQ

> [!NOTE]
> **支持：** MiniCPM-o 5.5（35B-A3B）

> [!NOTE]
> **4-bit 量化请使用 `llm-compressor`。** MiniCPM-o 5.5 **35B-A3B** 的路由专家以融合 3D 参数存放，
> 普通 AutoAWQ 只能量化 `nn.Linear`，会跳过它们（约占 94% 参数）。发布的 `-AWQ` 权重是用
> `llm-compressor` 生成的 **`compressed-tensors` W4A16** 权重（仅量化路由专家 `gate_proj` / `up_proj` /
> `down_proj`；视觉塔、音频编码器、merger/resampler、TTS、audio_projection_layer、embedding、
> `lm_head`、注意力 / 线性注意力、router `gate` 与 shared experts 保持 BF16），可直接由 vLLM 加载。

## 方式一 —— 使用预量化权重 + vLLM

### 1. 下载

```bash
# HuggingFace
git clone https://huggingface.co/openbmb/MiniCPM-o-5_5-AWQ
# ModelScope
modelscope download --model OpenBMB/MiniCPM-o-5_5-AWQ --local_dir ./MiniCPM-o-5_5-AWQ
```

### 2. 使用 vLLM 运行

需要包含 [PR #76852](https://github.com/vllm-project/vllm/pull/76852) 的 vLLM 构建（官方 0.35.0 尚未支持 MiniCPM-o 5.5）。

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
            {"type": "text", "text": "请描述这张图片"},
            {"type": "image_url", "image_url": {"url": image}},
        ],
    }],
    extra_body={"stop_token_ids": [248044, 248046]},
)
print(resp.choices[0].message.content)
```

服务启动方式与 BF16 权重相同（见 [vLLM 部署](../../deployment/vllm/minicpm-o5_5_vllm.md)）：

```bash
vllm serve openbmb/MiniCPM-o-5_5-AWQ --trust-remote-code --max-model-len 4096 --dtype auto
```

使用 `vllm.LLM` 的离线示例：

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openbmb/MiniCPM-o-5_5-AWQ",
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

> MiniCPM-o 的动态建模代码在音频路径会导入 `librosa` / `soundfile`，即使只做文本量化也会触发
> 导入检查。可以安装它们，或按下面配方在导入前做 stub。

### 2. 配方

配方仅量化路由 MoE 专家的 `nn.Linear`，其余全部保持 BF16：

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset

MODEL = "openbmb/MiniCPM-o-5_5"
SAVE = "./MiniCPM-o-5_5-AWQ"

# 30,720 个路由专家 linear：40 层 x 256 专家 x (gate_proj, up_proj, down_proj)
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

# 校准数据：用 MiniCPM-o 对话模板（system/user/assistant, add_generation_prompt=True）
# 格式化 tatsu-lab/alpaca，32 条样本 x 256 tokens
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
# 使用 llm-compressor 的 AWQ 映射路径（duo_scaling="both", n_grid=10），
# 作用域限制在 llm.model.* 的路由专家。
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

> 发布版 `-AWQ` 使用的完整配方随仓库提供（`recipe.yaml`：`method: AWQ`、`scheme: W4A16`、
> `format: pack-quantized`、`group_size: 128`、`num_bits: 4`、`symmetric: true`）。

### 推荐采样参数

`temperature=0.6`、`top_p=0.95`、`top_k=20`、`stop_token_ids=[248044, 248046]`。
