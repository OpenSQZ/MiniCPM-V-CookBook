# MiniCPM-o 5.5 — SGLang（SRT）部署

本文档介绍使用**原生 SGLang（SRT）** 部署 MiniCPM-o 5.5 进行视觉语言理解（文本输出）。语音合成、实时全双工与 FC 工具调用请使用 [SGLang-Omni](minicpm-o5_5_sglang_omni.md)。

> [!NOTE]
> MiniCPM-o 5.5 支持**尚未合入上游 SGLang**（[PR #61203](https://github.com/sgl-project/sglang/pull/61203)、[#62405](https://github.com/sgl-project/sglang/pull/62405)）。在合入前请使用包含这两个 PR 的分支构建。
>
> 该路径的范围：MiniCPM-o 5.5 沿用扁平的 `MiniCPMO` checkpoint 配置（`text_model_type = qwen3_5_moe_text`），复用 MiniCPM-V 4.7 视觉栈 / Qwen3.5 混合 MoE 语言模型 / canvas M-RoPE，并**跳过音频与 TTS 权重**。该路径会拒绝音频与视频输入。

## 1. 安装 SGLang

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang

# 拉取包含 PR #61203 与 #62405 的构建
git fetch origin pull/61203/head:o55-pr61203 pull/62405/head:o55-pr62405
git checkout -B minicpmo5_5 o55-pr61203
git merge o55-pr62405   # 若 #61203 尚未包含 #62405

pip install --upgrade pip
pip install -e "python[all]"
```

按自己的 `(torch, CUDA)` 组合安装匹配的 FlashInfer（索引见 [FlashInfer wheel](https://flashinfer.ai/whl/) 与 [SGLang 安装文档](https://docs.sglang.ai/start/install.html)）。

## 2. 启动服务

MiniCPM-o 5.5 是 35B-A3B MoE 模型（BF16 权重约 72 GB）。PR 在两块 80 GB GPU 上以 **TP=2** 验证：

```bash
python -m sglang.launch_server \
    --model-path openbmb/MiniCPM-o-5_5 \
    --port 30000 \
    --trust-remote-code \
    --tp-size 2
```

使用本地权重：

```bash
python -m sglang.launch_server \
    --model-path /path/to/MiniCPM-o-5_5 \
    --port 30000 \
    --trust-remote-code \
    --tp-size 2
```

说明：

- 使用 checkpoint 自带的 `chat_template.jinja`（旧版 `minicpmo` 模板匹配会排除 4.6+ / 5.5 路径）。
- 混合 GDN（线性注意力）骨干会自动启用 mamba radix-cache 路径。
- 视觉复用 MiniCPM-V 4.7 图像流水线，默认 **16×** 下采样，可选 **4×** 模式（视觉 token 数约 4 倍）。

## 3. 调用服务

### 3.1 单图（curl）

```bash
curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiniCPM-o-5_5",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "图片里是什么？"},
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

### 3.2 单图 / 多图（OpenAI 客户端）

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="None")

response = client.chat.completions.create(
    model="MiniCPM-o-5_5",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "对比这两张图片。"},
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

- `image_url` 支持本地路径与 base64 data URL。
- 高分辨率 / 切片图与多图 prompt 复用 4.7 图像流水线。
- 默认关闭思考模式；可通过 `chat_template_kwargs={"enable_thinking": True}` 开启。
- 推荐采样：`temperature=0.6`、`top_p=0.95`、`top_k=20`（见 checkpoint 的 `generation_config.json`）。

> 该原生 SGLang 路径**不支持**音频输入、语音输出、全双工流式与 FC 工具调用，请使用 [SGLang-Omni](minicpm-o5_5_sglang_omni.md)。
