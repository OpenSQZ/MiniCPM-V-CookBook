# MiniCPM-o 5.5 — 概览

> 全球首个**原生全双工全模态智能体模型**：**35B-A3B MoE** 架构，在同一条时间线上边听、边看、边说、边思考、边调用工具。

## 主要特性

- **全双工原生工具调用（OmniAgent-Flow）。** 音视频输入、语音输出、思考与工具调用通过时分复用共享同一条时间线。模型在说话时仍能听到新的指令，工具执行期间也能继续交谈。
- **DuFlex。** 开发者可以定制摄像头/屏幕输入、关注的变化、何时语音交互或静默执行、可用工具及结果呈现方式（语音播报、画面高亮或动态 UI 卡片）。
- **LES 2.0 端侧加速。** 前瞻专家调度从解码扩展到预填充阶段；结合分层专家剪枝、层间并行、混合量化与 NPU/GPU 协同，iPad 原型内存占用从 42.4 GiB 降至 **7.58 GiB**，整帧判定 P95 延迟从 2.28 秒降至 **0.88 秒**。
- **单工能力保持领先。** 74 项视觉理解评测均分 70.8，全模态理解均分 56.5，VoiceBench 88.6，Seed-TTS-Eval 中文 CER 1.0% / 英文 WER 2.2%。
- **CPM-o Desktop。** 面向 MiniCPM-o 5.5 优化的桌面端全双工智能体框架，见 [`OpenBMB/CPM-o-Desktop`](https://github.com/OpenBMB/CPM-o-Desktop)。

## 模型结构

| 组件 | 说明 |
|---|---|
| 语言骨干 | Qwen3.5 MoE（`qwen3_5_moe_text`），35B 总参 / A3B 激活，40 层，256 路由专家（top-8），Gated Delta Net 线性注意力 + 全注意力混合，256K 上下文 |
| 视觉 | SigLIP 视觉塔（27 层，第 6 层插入 window-attention `vit_merger`）+ `DownsampleMLP`；**canvas M-RoPE**（`rope.section_order = zyxt`）；默认 16× / 可选 4× 下采样 |
| 音频与语音 | 流式音频编码器（`MiniCPMOAudioMixin`）、流式 Talker、因果 StepAudio2 / Code2Wav 声码器（flow matching + HiFT） |
| 全双工协议 | 每个 1 秒时间片包含 `<ai_spoken_slot>`（听/说决策 + 语音 token）与 `<ai_non_spoken_slot>`（思考 + `<tool_call>`）；工具结果通过 `<input_event_slot>` / `<tool_response_event>` 回传 |

## 引擎支持

| 引擎 | 能力 | 上游 PR | 指南 |
|---|---|---|---|
| **vLLM** | 文本、图像、视频、音频输入 → **文本输出**（单工） | [#76852](https://github.com/vllm-project/vllm/pull/76852)（已合入） | [vLLM](deployment/vllm.html) |
| **vLLM-Omni** | 实时 `/v1/realtime` WebSocket：全双工音视频输入、文本 + 语音输出、FC 工具调用 | [#12930](https://github.com/vllm-project/vllm-omni/pull/12930)、[#13183](https://github.com/vllm-project/vllm-omni/pull/13183)（已合入） | [vLLM-Omni](deployment/vllm-omni.html) |
| **SGLang** | 视觉语言单工（单图 / 多图 / 切片图 → 文本），TP=2 | [#61203](https://github.com/sgl-project/sglang/pull/61203)、[#62405](https://github.com/sgl-project/sglang/pull/62405)（待合入） | [SGLang](deployment/sglang.html) |
| **SGLang-Omni** | Chat、`/v1/audio/speech`、实时全双工、FC Omni Agent | [#5927](https://github.com/sgl-project/sglang-omni/pull/5927)（已合入） | [SGLang-Omni](deployment/sglang-omni.html) |
| **llama.cpp** | GGUF 转换 + `llama-mtmd-cli`，支持**文本 + 视觉** | [#35686](https://github.com/ggml-org/llama.cpp/pull/35686)（已合入） | [llama.cpp](deployment/llamacpp.html) |
| **llama.cpp-omni** | Apple Silicon 端侧 C++ 全栈实时双工（LLM + 视觉 + 音频 + TTS + Token2Wav） | [#207](https://github.com/tc-mb/llama.cpp-omni/pull/207)、[#215](https://github.com/tc-mb/llama.cpp-omni/pull/215)（已合入） | [llama.cpp-omni](deployment/llama-cpp-omni.html) |

> [!NOTE]
> 截至 2026-12-29 发布，各引擎支持范围不同：
>
> - 原生 **vLLM** 与 **SGLang** 仅支持单工理解与**文本输出**；**音频/TTS、全双工流式与 FC 工具调用**需要使用 **vLLM-Omni**、**SGLang-Omni** 或 **llama.cpp-omni**。
> - 官方 vLLM 0.35.0 尚未包含 MiniCPM-o 5.5，需先从包含 PR #76852 的提交构建；SGLang 上游支持仍待合入。
> - 上游 **llama.cpp** 只转换语言模型与视觉投影器，暂不支持音频与 TTS。
> - MiniCPM-o 5.5 的 **Transformers** 推理代码尚未发布。

## 模型仓库

- 基座权重：[`openbmb/MiniCPM-o-5_5`](https://huggingface.co/openbmb/MiniCPM-o-5_5) · [`OpenBMB/MiniCPM-o-5_5`](https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5)
- GGUF 权重：Hugging Face / ModelScope 上的 `MiniCPM-o-5_5-gguf`，按 `llama.cpp-omni` 布局提供 `audio/`、`vision/`、`tts/`、`token2wav-gguf/` 子目录，见 [llama.cpp-omni](deployment/llama-cpp-omni.html#2-weights-download-verify-and-layout)。
- 官方仓库：[`OpenBMB/MiniCPM-o`](https://github.com/OpenBMB/MiniCPM-o) · [`OpenBMB/MiniCPM-o-Demo`](https://github.com/OpenBMB/MiniCPM-o-Demo)（5.5 web 栈使用 `o5.5` 分支）

## 快速入口

- **vLLM** —— 多模态对话 / 离线推理：[vLLM](deployment/vllm.html)
- **vLLM-Omni** —— H100 上实时全双工语音与 FC 工具调用：[vLLM-Omni](deployment/vllm-omni.html)
- **SGLang / SGLang-Omni** —— 原生视觉服务（PR 待合入）与全模态 + FC 服务：[SGLang](deployment/sglang.html)、[SGLang-Omni](deployment/sglang-omni.html)
- **llama.cpp** —— 转换 GGUF 并本地运行文本 + 视觉：[llama.cpp](deployment/llamacpp.html)
- **llama.cpp-omni** —— 端侧全栈（Apple Silicon）：[llama.cpp-omni](deployment/llama-cpp-omni.html)
