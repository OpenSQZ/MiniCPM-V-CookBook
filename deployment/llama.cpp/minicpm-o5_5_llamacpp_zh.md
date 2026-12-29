# MiniCPM-o 5.5 — llama.cpp 使用指南

> [!IMPORTANT]
> 上游 **llama.cpp** 目前仅支持 MiniCPM-o 5.5 的**文本与视觉**部分，**音频与 TTS** 暂未转换。需要完整全模态实时栈请使用 [llama.cpp-omni](../llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md) 或 [SGLang-Omni](../sglang/minicpm-o5_5_sglang_omni.md)。

## 1. 准备模型与代码

将 [MiniCPM-o-5_5](https://huggingface.co/openbmb/MiniCPM-o-5_5) PyTorch 权重下载到 `MiniCPM-o-5_5` 目录。

语言模型是存放在 `llm.*` 下的 Qwen3.5 MoE 塔；视觉塔与 MiniCPM-V 4.6/4.7 相同：SigLIP 编码器、第 6 层插入的 window-attention `vit_merger` 以及末尾的 `DownsampleMLP` 融合层。checkpoint 的 `config.json` 中架构名为 `MiniCPMO`，`vision_config` 描述 SigLIP 塔，`preprocessor_config.json` 包含 `scale_resolution` 与 `max_slice_nums`。

## 2. 编译 llama.cpp

各平台编译选项见官方[构建文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)。

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp

cmake -B build
cmake --build build --config Release
```

## 3. 转换为 GGUF

MiniCPM-o 5.5 直接通过 `convert_hf_to_gguf.py` 转换。对同一个 Hugging Face 目录调用两次：一次生成语言模型，一次加 `--mmproj` 生成多模态投影器。

```bash
# 语言模型
python ./convert_hf_to_gguf.py ../MiniCPM-o-5_5 --outfile ../MiniCPM-o-5_5/ggml-model-f16.gguf

# 多模态投影器（视觉塔 + window-attention vit_merger + DownsampleMLP）
python ./convert_hf_to_gguf.py ../MiniCPM-o-5_5 --mmproj --outfile ../MiniCPM-o-5_5/mmproj-model-f16.gguf

# 可选：量化到 Q4_K_M
./build/bin/llama-quantize ../MiniCPM-o-5_5/ggml-model-f16.gguf ../MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf Q4_K_M
```

说明：

- 默认投影器按 **16×** 合并（4×4 patch 合成一个 token）。若需要 **4× 更多视觉 token**，复制模型目录并在副本的 `preprocessor_config.json` 中设置 `"downsample_mode": "4x"`，再执行 `--mmproj` 转换；加载器会读取 `clip.vision.projector.scale_factor` 选择计算图。
- 转换后的投影器使用 `minicpmo5_5` 类型，并复用 MiniCPM-V 4.7 的图像预处理、canvas M-RoPE 布局与 prompt 标记（`<image_id>`、`<image>`、`</image>`、`<slice>`、`</slice>`）。
- canvas 布局把 KV cache 位置放在 slot `t`，图像时间坐标放在 slot `z`，因此文本 GGUF 必须设置 `rope.section_order = zyxt`（例如 `qwen35moe.rope.section_order = zyxt`）；文本转换会自动写入。

## 4. 推理

```bash
# 单轮
./build/bin/llama-mtmd-cli \
    -m ../MiniCPM-o-5_5/ggml-model-f16.gguf \
    --mmproj ../MiniCPM-o-5_5/mmproj-model-f16.gguf \
    -c 4096 --jinja \
    --image xx.jpg -p "What is in the image?"

# 对话模式（量化权重）
./build/bin/llama-mtmd-cli \
    -m ../MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf \
    --mmproj ../MiniCPM-o-5_5/mmproj-model-f16.gguf \
    --jinja
```

**参数说明：**

| 参数 | `-m, --model` | `--mmproj` | `--image` | `-p, --prompt` | `-c, --ctx-size` | `--jinja` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 说明 | 语言模型 GGUF | 多模态投影器 GGUF | 输入图像 | 提示词 | 最大上下文长度 | 启用 Jinja 对话模板渲染 |

对话模板**默认关闭思考模式**。开启方式：

```bash
./build/bin/llama-mtmd-cli \
    -m ../MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf \
    --mmproj ../MiniCPM-o-5_5/mmproj-model-f16.gguf \
    -c 4096 --jinja \
    --chat-template-kwargs '{"enable_thinking": true}' \
    --image xx.jpg -p "What is in the image?"
```

更多量化类型与 imatrix 用法见 [GGUF 量化](../../quantization/gguf/minicpm-o5_5_gguf_quantize.md)；音频、语音合成与全双工流式见 [llama.cpp-omni](../llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md)。
