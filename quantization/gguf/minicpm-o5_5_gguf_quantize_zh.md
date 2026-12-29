# MiniCPM-o 5.5 — GGUF 量化指南

本文档介绍如何将 MiniCPM-o 5.5 PyTorch 模型转换为 GGUF 并量化。产出的 LLM GGUF 可用于 [`llama.cpp`](../../deployment/llama.cpp/minicpm-o5_5_llamacpp.md)（文本 + 视觉）以及 [`llama.cpp-omni`](../../deployment/llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md)（完整全模态栈）。

> [!NOTE]
> **预转换 GGUF** 已发布于 `openbmb/MiniCPM-o-5_5-gguf`（Hugging Face / ModelScope），目录布局如下：
>
> - LLM：`MiniCPM-o-5_5-Q4_K_M.gguf`（约 20 GB）、`MiniCPM-o-5_5-Q3_K_M-imatrix.gguf`（约 15.6 GiB）、`MiniCPM-o-5_5-Q8_0.gguf`、`MiniCPM-o-5_5-BF16.gguf-*-of-00004.gguf`
> - 子模型：`vision/…-vision-F16.gguf`、`audio/…-audio-F16.gguf`、`tts/…-tts-F16.gguf`、`tts/…-projector-F16.gguf`
> - Token2Wav：`token2wav-gguf/{encoder,flow_matching,flow_extra,causal_hift,prompt_cache}.gguf`
>
> 请使用 **5 步** `prompt_cache.gguf`（10 步缓存会报 `incompatible prompt cache for 5 DiT steps`）。

### 1. 下载 PyTorch 模型

- HuggingFace：<https://huggingface.co/openbmb/MiniCPM-o-5_5>
- ModelScope：<https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5>

### 2. 转换为 GGUF

在较新的 `llama.cpp` 仓库根目录执行（需包含 [PR #35686](https://github.com/ggml-org/llama.cpp/pull/35686)）：

```bash
# 第 1 步 —— 语言模型（llm.* 下的 Qwen3.5 MoE 塔）
python ./convert_hf_to_gguf.py /path/to/MiniCPM-o-5_5 \
    --outfile /path/to/MiniCPM-o-5_5/ggml-model-f16.gguf

# 第 2 步 —— 多模态投影器（SigLIP + vit_merger + DownsampleMLP）
python ./convert_hf_to_gguf.py /path/to/MiniCPM-o-5_5 \
    --mmproj \
    --outfile /path/to/MiniCPM-o-5_5/mmproj-model-f16.gguf
```

说明：

- 默认投影器按 **16×** 合并（4×4 patch 合成一个 token）。需要 **4×**（视觉 token 约 4 倍）时，复制模型目录，在副本的 `preprocessor_config.json` 中设置 `"downsample_mode": "4x"`，再执行 `--mmproj` 转换。
- 文本转换会自动写入 canvas M-RoPE 所需的 `rope.section_order = zyxt`，请勿删除。
- 投影器类型为 `minicpmo5_5`，复用 MiniCPM-V 4.7 的图像预处理与 prompt 标记。

### 3. 量化到 INT4

```bash
./build/bin/llama-quantize \
    /path/to/MiniCPM-o-5_5/ggml-model-f16.gguf \
    /path/to/MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf \
    Q4_K_M
```

其他常用量化类型：`Q5_K_M`、`Q6_K`、`Q8_0`。mmproj 保持 `F16` 并与所选 LLM 量化版本搭配即可。

### 4. 35B-A3B 的 imatrix 量化

35B-A3B 的路由专家占权重的大头。基于 imatrix 的量化（如 `Q3_K_M`，或 `Q4_K_M` 混合 `ffn_(gate|up|down)_exps=Q3_K`）可在显著降低体积的同时保持质量：

```bash
# 1) 校准 imatrix（例如 wikitext-2）
./build/bin/llama-imatrix \
    -m /path/to/MiniCPM-o-5_5/ggml-model-f16.gguf \
    -f ./calib.txt \
    -o /path/to/MiniCPM-o-5_5/o5.imatrix.gguf

# 2) 使用 imatrix 量化
./build/bin/llama-quantize \
    --imatrix /path/to/MiniCPM-o-5_5/o5.imatrix.gguf \
    /path/to/MiniCPM-o-5_5/ggml-model-f16.gguf \
    /path/to/MiniCPM-o-5_5/ggml-model-Q3_K_M-imatrix.gguf \
    Q3_K_M
```

混合精度专家量化可创建 `tensor-types.txt`（先匹配先生效）：

```text
ffn_(gate|up|down)_exps=Q3_K
```

并在 `Q4_K_M` 基础类型上附加 `--tensor-type-file ./tensor-types.txt`。

### 5. 全模态 GGUF 布局（llama.cpp-omni）

音频 / TTS / Token2Wav 子模型**不会**由上游 `convert_hf_to_gguf.py` 生成，请直接使用预发布的 `MiniCPM-o-5_5-gguf`（或用 `llama.cpp-omni` 的转换脚本），与 LLM GGUF 放在同一目录：

```text
MiniCPM-o-5_5-gguf/
├── MiniCPM-o-5_5-Q4_K_M.gguf          # 或 Q3_K_M-imatrix / Q8_0 / BF16
├── audio/MiniCPM-o-5_5-audio-F16.gguf
├── vision/MiniCPM-o-5_5-vision-F16.gguf
├── tts/MiniCPM-o-5_5-tts-F16.gguf
├── tts/MiniCPM-o-5_5-projector-F16.gguf
└── token2wav-gguf/
    ├── encoder.gguf
    ├── flow_matching.gguf
    ├── flow_extra.gguf
    ├── causal_hift.gguf
    └── prompt_cache.gguf
```

完整栈的启动方式见 [llama.cpp-omni 部署](../../deployment/llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md)。

### 推荐采样参数

checkpoint 的 `generation_config.json` 使用 `temperature=0.6`、`top_p=0.95`、`top_k=20`（默认 `enable_thinking=false`）。
