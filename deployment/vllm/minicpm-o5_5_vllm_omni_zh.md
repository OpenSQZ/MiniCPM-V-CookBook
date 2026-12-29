# MiniCPM-o 5.5 — vLLM-Omni 实时双工部署

原生 vLLM 只覆盖单工多模态理解 → 文本。**vLLM-Omni** 增加了实时 WebSocket `/v1/realtime` 链路：全双工 1 秒音频单元（可选附带视频帧）、听/说决策、文本输出、语音合成与函数调用。

> [!NOTE]
> 已合入上游 vLLM-Omni（[PR #12930](https://github.com/vllm-project/vllm-omni/pull/12930)、[#13183](https://github.com/vllm-project/vllm-omni/pull/13183)）。部署配方见 `recipes/OpenBMB/MiniCPM-o-5_5-H100.md`，API 约定见 `docs/serving/realtime_duplex_api.md#minicpm-o-55`。

## 1. 权重与软件要求

将 `MODEL_PATH` 指向 `openbmb/MiniCPM-o-5_5` 的本地快照。配置必须声明 `text_model_type = qwen3_5_moe_text` 与 16× 视觉下采样，tokenizer / processor 需支持双工会话。

| 组件 | 要求 |
|---|---|
| vLLM | 在 `vllm.model_executor.models.minicpmo5_5` 中提供 `MiniCPMO5_5` 的构建 |
| vLLM-Omni | 包含上述两个部署配置（Thinker / Speech）且已安装 CUDA 运行时的代码库 |
| 仅 Speech 配置 | 来自 `minicpmo-utils[tts]>=2.0.2` 的因果 StepAudio2、可用的 WAV 解码器、checkpoint 下的 `assets/token2wav_causal_vocoder` |

官方 **vLLM 0.35.0** 尚未包含该模型，需使用包含 [vLLM PR #76852](https://github.com/vllm-project/vllm/pull/76852) 的构建。仅默认 CUDA 镜像不够，请在分配 GPU 前确认版本与模型可导入：

```bash
python -m pip show vllm vllm-omni
python -c "from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5"
```

Speech 配置还需确认 StepAudio2 可导入、参考 WAV 可解码：

```bash
python -c "from stepaudio2 import Token2wav; import torchaudio; torchaudio.load('reference.wav')"
```

> 若 `torchaudio` 使用 TorchCodec 后端，需保证其能加载 FFmpeg 动态库。

## 2. 配置档与硬件分配

两个配置档均基于 **2× 80 GB NVIDIA H100** 的 TP2 部署：

| 配置档 | H100 分配 | 关键设置 |
|---|---|---|
| **Thinker**（`vllm_omni/deploy/minicpmo_5_5.yaml`） | GPU 0、1 | BF16，TP2，最多 8 个会话 |
| **Speech**（`vllm_omni/deploy/minicpmo_5_5_audio.yaml`） | Thinker 在 GPU 0、1，Talker 在 GPU 0，vocoder 在 GPU 1 | BF16 Thinker，TP2，最多 8 个会话 |

TP2 Speech 配置中，两个 Thinker rank 的 `gpu_memory_utilization` 为 0.67，Talker 为 0.15，vocoder 为 0.18。运行多个实例时，请为每个实例分配独立的 GPU 对。

> [!IMPORTANT]
> 不带配置档选择器启动会进入另一套三阶段部署，要求**未分片**的 Thinker、缓存与计算图全部放进 GPU 0。2× H100 请使用下列命令。

命令在 vLLM-Omni 仓库根目录执行，**一次只启动一个配置档**。

```bash
export MODEL_PATH=/path/to/MiniCPM-o-5_5
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$HOME/.cache/flashinfer}"
```

### 2.1 仅 Thinker（文本）

```bash
VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=thinker \
    vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800
```

冷启动最长可能耗时 **30 分钟**；相同 CUDA / GPU 配置下复用可写的 FlashInfer 缓存可加快后续启动。

### 2.2 Speech 配置（文本 + 语音）

```bash
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800 \
    --deploy-config vllm_omni/deploy/minicpmo_5_5_audio.yaml
```

## 3. 验证

```bash
curl -fsS http://127.0.0.1:8099/health
```

- **文本**：使用服务模型名与 `create_duplex_session_config(modalities=("text",))` 连接 `ws://127.0.0.1:8099/v1/realtime`，发送语音问题后检查模型说话时的响应文本。
- **语音**：另开终端，用同一 `MODEL_PATH` 运行共享打断测试客户端，准备两段单声道 16 kHz PCM16 输入与一段参考音色（MiniCPM-o 4.5 预设会配置共享音频链路）：

```bash
python examples/online_serving/barge_in_client.py \
    --url ws://127.0.0.1:8099/v1/realtime --model "$MODEL_PATH" \
    --preset minicpmo_4_5 --ref-audio reference.wav \
    --question-wav question.wav --interrupt-wav follow_up.wav \
    --output-dir ./duplex_out
```

确认语音回复生成可播放的 24 kHz WAV 且会话正常关闭。仅 **Listen** 决策不会产生波形。去掉 `--ref-audio` 时默认使用 checkpoint 内自带的 `assets/ref_audio_en.wav`（不存在时回退 `assets/ref_audio_zh.wav`）。显式取消时客户端会丢弃被打断的请求并开启新 epoch，不要假设旧请求的 KV cache 仍然有效。

## 4. 支持特性

| 特性 | 状态 |
|---|---|
| 实时双工（`/v1/realtime`） | 两个配置档均使用实时 WebSocket 端点 |
| Canvas 位置与轮次策略 | 不切图（unsliced frames）、会话内固定 slot 协议、关闭滑动窗口 |
| 函数调用 | 在创建会话时声明工具，并在发送下一次观测**之前**回传每个工具结果 |
| 语音合成 | 仅三阶段配置支持，每轮 Talker 预算 4096 positions |
| 离线推理、HTTP chat completions、动作采集 | 不在上述配置范围内（单工对话请使用原生 vLLM） |

## 5. 注意事项

1. **冷启动** — 加载模型与捕获计算图可能需要数十分钟；保留 `--stage-init-timeout 1800 --init-timeout 1800`，并将 FlashInfer 缓存目录设为可写、持久。
2. **会话数** — 每个配置档最多 8 个并发会话；多实例部署时每个实例固定使用独立 GPU 对。
3. **工具调用** — 工具 schema 在创建会话时声明；客户端执行工具后需在下一次观测前回传结果，不要把多个观测的工具结果批量合并。
4. **数据流** — 输入为单声道 16 kHz PCM16，按 1 秒单元发送（可选附带视频帧）；输出语音为单声道 24 kHz PCM16。
5. **相关页面** — 单工离线 / HTTP 服务见 [vLLM](minicpm-o5_5_vllm.md)；另一套实时栈见 [SGLang-Omni](../sglang/minicpm-o5_5_sglang_omni.md)。
