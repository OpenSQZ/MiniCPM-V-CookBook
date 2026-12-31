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

## 方式二 —— 使用 llm-compressor 量化路由专家

### 1. 准备独立环境

请在支持 CUDA 的 Linux 机器上使用全新的 Python 3.12 环境，在空目录中操作。
为原始权重、量化权重和配套资源预留磁盘空间。
显存需要能容纳 BF16 模型和校准缓冲区。启用 `trust_remote_code` 前，请先检查指定版本的模型代码。

Transformers 加载模型时会检查 `minicpmo`。由于 `minicpmo-utils` 2.0.5 固定使用 Pillow 10.4.0，
而 llmcompressor 0.16.0 要求 Pillow 12 或以上版本，文本校准时把工具包单独安装到一个目录，
跳过其多媒体依赖。推理请另用独立环境。

```bash
python -m pip install "llmcompressor==0.16.0" "transformers==5.27.0" "datasets==5.2.0" \
    "torch==2.14.0" "accelerate==1.15.0" librosa soundfile
python -m pip install --no-deps --target ./.o55-imports "minicpmo-utils==2.0.5"
hf download openbmb/MiniCPM-o-5_5 --revision 18ef3e5c94ad00c99fe984c8c111eda0d83c0152 \
    --local-dir ./MiniCPM-o-5_5
```

### 2. 校准语言模型并保存完整权重

[发布版 AWQ 参数](https://huggingface.co/openbmb/MiniCPM-o-5_5-AWQ/blob/a1b37521fc2b1d51a04392cca903d697b2373fae/recipe.yaml)
提到四组自定义映射，未列出具体匹配规则。示例只在每个路由专家内部做一组
`up_proj` 到 `down_proj` 的平滑，不改动共享的归一化层和路由器，也不复现发布版的导出后修正。
如需使用发布版权重，请按方式一操作。

把分词后的 `Dataset` 传给 `oneshot`。文本批次可直接传给 `model.llm`，因此目标模块名从
`model.layers` 开始匹配。只有路由专家的三个投影使用 W4A16，该预设的分组大小已经是 128。
在外层模型上注册保存钩子，将各模态权重和压缩配置一起导出。

将以下代码保存为当前目录下的 `quantize_awq.py`。

```python
from pathlib import Path
from shutil import copy2, copytree

from datasets import Dataset, load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQMapping, AWQModifier
from llmcompressor.transformers.compression.compressed_tensors_utils import modify_save_pretrained
from transformers import AutoModel, AutoTokenizer

MODEL = Path("MiniCPM-o-5_5")
SAVE = Path("MiniCPM-o-5_5-AWQ-custom")
if SAVE.exists():
    raise FileExistsError(SAVE)

model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
text_model = model.llm
text_model.config.name_or_path = str(MODEL)

num_samples, max_length = 32, 256
ds = load_dataset("tatsu-lab/alpaca", split="train")
prompts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": row["instruction"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    for row in ds.select(range(num_samples))
]
calib = Dataset.from_dict(
    tokenizer(prompts, add_special_tokens=False, truncation=True, max_length=max_length)
)

EXPERT = r"re:^model\.layers\.\d+\.mlp\.experts\.\d+\."
targets = [EXPERT + r"(gate_proj|up_proj|down_proj)$"]
recipe = [
    AWQModifier(
        mappings=[AWQMapping(EXPERT + "up_proj$", [EXPERT + "down_proj$"])],
        duo_scaling="both",
        n_grid=10,
    ),
    QuantizationModifier(targets=targets, scheme="W4A16"),
]

oneshot(
    model=text_model,
    processor=tokenizer,
    trust_remote_code_model=True,
    recipe=recipe,
    dataset=calib,
    num_calibration_samples=num_samples,
    max_seq_length=max_length,
)

modify_save_pretrained(model)
model.save_pretrained(SAVE, save_compressed=True)
tokenizer.save_pretrained(SAVE)
for name in ("preprocessor_config.json", "special_tokens_map.json", "chat_template.jinja"):
    copy2(MODEL / name, SAVE / name)
copytree(MODEL / "assets", SAVE / "assets")
```

运行时用 `PYTHONPATH` 指定工具包目录。设置 `USE_HUB_KERNELS=0`，可在校准时跳过可选内核的下载。

```bash
USE_HUB_KERNELS=0 PYTHONPATH="$PWD/.o55-imports" python quantize_awq.py
```

### 推荐采样参数

`temperature=0.6`、`top_p=0.95`、`top_k=20`、`stop_token_ids=[248044, 248046]`。
