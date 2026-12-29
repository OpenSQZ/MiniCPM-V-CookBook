# MiniCPM-o 5.5 — vLLM 部署指南

本文档介绍如何使用**原生 vLLM** 部署 MiniCPM-o 5.5，覆盖离线推理与 OpenAI 兼容 API 服务。

> [!NOTE]
> MiniCPM-o 5.5 支持已合入上游 vLLM（[PR #76852](https://github.com/vllm-project/vllm/pull/76852)），但官方 **vLLM 0.35.0** 尚未包含。请先从包含该 PR 的提交构建，等待后续版本发布。

## 1. 环境准备

### 1.1 安装 vLLM

```bash
# 创建干净的 conda 环境
conda create -n vllm-o55 python=3.12
conda activate vllm-o55

# 克隆并构建 vLLM（使用包含 PR #76852 的提交）
git clone https://github.com/vllm-project/vllm.git
cd vllm
MAX_JOBS=6 VLLM_USE_PRECOMPILED=1 pip install --editable . -v --progress-bar=on

# 可选的多模态依赖
pip install "vllm[video]"
pip install "vllm[audio]"
```

在服务环境中验证模型类可导入：

```bash
python -c "from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5; print('ok')"
```

> [!TIP]
> BF16 语言骨干为 35B 总参 / A3B 激活（权重约 72 GB）。单卡 80 GB（如 H100）是实际最低门槛；显存紧张时使用 `--tensor-parallel-size 2` 或预量化权重（`openbmb/MiniCPM-o-5_5-AWQ` / `-GPTQ`）。

## 2. API 服务部署

### 2.1 启动 API 服务

```bash
vllm serve openbmb/MiniCPM-o-5_5 \
    --dtype auto \
    --max-model-len 4096 \
    --api-key token-abc123 \
    --gpu-memory-utilization 0.9 \
    --trust-remote-code \
    --limit-mm-per-prompt '{"image": 5, "video": 2, "audio": 2}'
```

若单卡放不下：

```bash
vllm serve openbmb/MiniCPM-o-5_5 \
    --tensor-parallel-size 2 \
    --dtype auto \
    --max-model-len 4096 \
    --api-key token-abc123 \
    --gpu-memory-utilization 0.9 \
    --trust-remote-code
```

**参数说明：**

- `<model_path>` / `openbmb/MiniCPM-o-5_5`：Hugging Face 模型 ID 或本地权重路径
- `--tensor-parallel-size`：张量并行 GPU 数（35B-A3B MoE 也可通过 `--enable-expert-parallel` 启用专家并行）
- `--max-model-len`：最大上下文长度
- `--gpu-memory-utilization`：权重与 KV cache 可用的显存比例
- `--trust-remote-code`：加载 checkpoint 自带建模代码
- `--limit-mm-per-prompt`：单条 prompt 允许的最大媒体数量

对话模板默认关闭思考模式（`enable_thinking=false`）。启动时可通过 `--chat-template-kwargs '{"enable_thinking": true}'` 开启，或请求级传入 `extra_body={"chat_template_kwargs": {"enable_thinking": true}}`。

### 2.2 图像推理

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
            {"type": "text", "text": "请描述这张图片"},
            {"type": "image_url", "image_url": {"url": image}},
        ],
    }],
    extra_body={"stop_token_ids": [248044, 248046]},
)

print(chat_response.choices[0].message.content)
```

### 2.3 音频推理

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
            {"type": "text", "text": "请转写并描述这段音频"},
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

### 2.4 视频推理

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
            {"type": "text", "text": "请描述这个视频"},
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

### 2.5 图文音视频交错输入

MiniCPM-o 5.5 支持在单条 prompt 中混合文本、图像、视频与音频，并保持原始媒体顺序：

```python
chat_response = client.chat.completions.create(
    model="openbmb/MiniCPM-o-5_5",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "这里有一段参考音频、一张图片和一段视频："},
            {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{audio_base64}"}},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
            {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{video_base64}"}},
            {"type": "text", "text": "请总结它们之间的关系。"},
        ],
    }],
    extra_body={"stop_token_ids": [248044, 248046]},
)
```

### 2.6 多轮对话

多轮多模态会话需在启动时放宽单 prompt 媒体上限，例如：

```bash
vllm serve openbmb/MiniCPM-o-5_5 \
    --trust-remote-code --max-model-len 4096 \
    --limit-mm-per-prompt '{"image": 5, "video": 2, "audio": 2}'
```

随后按标准 OpenAI 对话循环，在 `messages` 中追加 `assistant` 回复即可。

## 3. 离线推理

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
        {"type": "text", "text": "请描述这张图片"},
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

该 checkpoint 下 `LLM.chat` 与 `LLM.generate` 的 prompt token IDs 完全一致；使用 `LLM.generate` 时按常规方式传入渲染后的 prompt 与 `multi_modal_data={"image": image}` / `{"audio": ...}` / `{"video": ...}` 即可。

## 4. 注意事项

1. **仅文本输出**：原生 vLLM 只支持单工多模态理解 → **文本**。语音合成、全双工流式与 FC 工具调用需使用 **vLLM-Omni**、**SGLang-Omni** 或 **llama.cpp-omni**。
2. **模型路径**：离线使用时将模型 ID 替换为本地路径。
3. **媒体上限**：多图 / 多轮场景请设置 `--limit-mm-per-prompt`。
4. **推荐采样参数**：checkpoint 自带的 `generation_config.json` 使用 `temperature=0.6`、`top_p=0.95`、`top_k=20`。
5. **量化权重**：`openbmb/MiniCPM-o-5_5-AWQ` 与 `openbmb/MiniCPM-o-5_5-GPTQ`（compressed-tensors W4A16）可沿用相同启动命令，同样需要包含 PR #76852 的 vLLM 构建。
