# MiniCPM-o 5.5 — SGLang-Omni 部署（Chat / Speech / 实时 / FC Agent）

**SGLang-Omni** 在一个 HTTP/WebSocket 服务中提供 MiniCPM-o 5.5 全模态栈：

| 模式 | 端点 | 用途 |
|---|---|---|
| Chat | `/v1/chat/completions` | 单次请求单次回复 —— 文本或文本 + 语音 |
| 文本转语音 | `/v1/audio/speech` | 文本合成语音 |
| 全双工 | `/v1/realtime`（WebSocket） | 实时语音/视频通话 —— 以 1 秒单元边听边说 |
| 全双工 Agent（FC） | `/v1/realtime`（WebSocket） | 支持客户端工具调用的实时通话（FC slot 协议） |

> [!NOTE]
> MiniCPM-o 5.5 支持已合入上游 SGLang-Omni（[PR #5927](https://github.com/sgl-project/sglang-omni/pull/5927)）。上游文档为 `docs/cookbook/minicpm_o.md`；本页汇总 5.5 的部署路径与 FC Omni Agent 协议。

## 1. 安装

```bash
git clone https://github.com/sgl-project/sglang-omni.git
cd sglang-omni

# 源码安装并启用 MiniCPM-o 附加依赖（文本、视觉、语音、实时）
uv pip install --prerelease=allow -e '.[minicpm-o]'
```

默认启用语音的服务需要宿主机可用的 **FFmpeg** 动态库。

以下命令都在仓库根目录执行。另开终端检查就绪状态：

```bash
curl -fS http://localhost:8000/health
```

返回 HTTP 200 且 `"status": "healthy"` 即就绪；启动期间可能返回 503 或拒绝连接。

## 2. 示例配置

MiniCPM-o 5.5 是 35B-A3B 混合（线性注意力）MoE 模型，BF16 权重约占 72 GB。SGLang-Omni 在 `examples/configs/` 下提供了 5.5 示例配置：

| 配置 | 用途 | 硬件 |
|---|---|---|
| `minicpm_o5_5_chat.yaml` | 单工多模态对话，文本输出 | 单卡 >80 GB |
| `minicpm_o5_5_chat_tp2.yaml` | 单工对话，文本输出 | 2× 80 GB（TP=2 thinker） |
| `minicpm_o5_5_speech.yaml` | 单工对话，带语音输出 | 单卡 >80 GB |
| `minicpm_o5_5_speech_tp2.yaml` | 单工对话，带语音输出 | 2× 80 GB |
| `minicpm_o5_5_session.yaml` | 原生全双工会话 | 2× 80 GB（thinker 在 GPU 0，perception/talker/speech 在 GPU 1） |
| `minicpm_o5_5_duplex_fc.yaml` | 全双工 FC Omni Agent | 2× 80 GB（thinker 在 GPU 0，其余在 GPU 1） |
| `minicpm_o5_5_duplex_fc_tp2.yaml` | 全双工 FC Omni Agent | 2× H100 80 GB（TP=2、EP=2 thinker 跨两张 GPU） |

修改所选 YAML 中的 `model_path` 指向本地 `MiniCPM-o-5_5` 目录（以及 `reference_audio` 指向 checkpoint 内的音频素材）。chat / speech 配置默认设置 `downsample_mode: "4x"` 以对齐视觉评测；如需默认 16× 下采样删除该行。FC 配置下若由 lock-step 客户端单会话驱动，将 `max_sessions` 设为 1。

### 2.1 Chat（文本输出）

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_chat_tp2.yaml --port 8000
```

若直接用 `--model-path` 启动且只需要文本输出，可加 `--text-only`。

### 2.2 Speech（文本 + 语音输出）

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_speech_tp2.yaml --port 8000
```

### 2.3 全双工会话

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_session.yaml \
    --enable-realtime --port 8000
```

就绪检查：

```bash
curl --fail http://localhost:8000/v1/realtime/capabilities
# 期望 JSON 中包含 "native_full_duplex":true
```

### 2.4 全双工 Agent（FC）

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_duplex_fc.yaml \
    --enable-realtime --port 8000
```

2× H100 80 GB 请使用 `examples/configs/minicpm_o5_5_duplex_fc_tp2.yaml`：thinker 以 TP=2、EP=2 跨两卡运行；perception 与 speech 与 thinker rank 0 共享 GPU 0，talker 独占 GPU 1；`mps` 保持关闭，同卡阶段通过 CUDA 时间片共享。

## 3. Chat 与 Speech API

### 3.1 文本回复

```bash
curl -fS http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "请打个招呼。"}],
    "modalities": ["text"]
  }'
```

答案位于 `choices[0].message.content`。

### 3.2 语音回复

```json
{
  "messages": [{"role": "user", "content": "请打个招呼。"}],
  "modalities": ["text", "audio"],
  "audio": {"format": "wav"}
}
```

回复中 `message.audio.data` 为 base64 编码的 WAV 音频，`message.audio.transcript` 为文本转写。语音克隆可在 `audio.ref_audio` 传入 base64 音频 data URI。

视频输入可使用内联 `video_url`，或顶层 `videos` 字段；需要视频内音频时设置 `use_audio`（内联）或 `use_audio_in_video`（顶层）。

### 3.3 文本转语音

调用 `/v1/audio/speech` 时使用已服务的模型；省略 Qwen3-TTS 专用的 `model` / `voice` 字段，中文文本设置 `language: "Chinese"`，或传入 `ref_audio`（base64 data URI）做语音克隆。输出为**非流式**；`temperature`、`top_p`、`max_new_tokens` 等采样参数作用于 Talker。

## 4. 全双工 Agent（FC）协议

FC 协议在 `/v1/realtime` 上通过 **FC slot 协议**加入工具调用循环。每个 1 秒单元包含：

1. **Spoken slot** `<ai_spoken_slot> ... </ai_spoken_slot>` —— 以 `<|listen|>` 或 `<|speak|>` 开头；其后的内容送往 talker/speech 阶段，文本即响应转写。
2. **Non-spoken slot** `<ai_non_spoken_slot> ... </ai_non_spoken_slot>` —— 思考与 `<tool_call>` 块。听状态下预算 45 token、说状态下 25 token；达到预算会输出 `<|non_spoken_budget_reached|>` 并关闭 slot；`<|no_action|>`、`<|non_spoken_eos|>`、`<|non_spoken_hold|>`、`<|non_spoken_abort|>` 可提前关闭。

`<tool_call>` 块可跨单元；适配器会缓存不完整块，在 `</tool_call>` 到达后发出调用。块内采用 MiniCPM4 XML 格式：`<function name="NAME">` 与 `<param name="KEY">VALUE</param>`，同时兼容旧版 Qwen 风格 `<function=NAME><parameter=KEY>VALUE</parameter></function>`。参数会按 `session.tools` 中同名 schema 转换/校验。

### 4.1 FC 采样设置

FC 配置使用 `MiniCPMODuplexPipelineConfig`：

```yaml
sampling:
  duplex_protocol: fc
  greedy: true
  max_new_tokens_per_unit: 24
  non_spoken_budget_while_listening: 45
  non_spoken_budget_while_speaking: 25
  tts_pad_protocol: revised
  force_listen_count: 0
  strict_unit: true
  log_prob: true
  listen_speak_decision_mode: binary
  speak_threshold: 0.3
speech:
  n_timesteps: 5
```

| 设置 | 含义 |
|---|---|
| `duplex_protocol: fc` | 选择 FC prompt 布局、slot 采样器与工具调用解析器，并使部署接受 `session.tools` 中的客户端工具 schema |
| `greedy` | FC token 贪心采样 |
| `max_new_tokens_per_unit` | 每单元 spoken slot 内容预算（thinker 仍可在同一单元写入当前 non-spoken 预算） |
| `non_spoken_budget_while_listening` / `..._speaking` | non-spoken slot（思考 + tool_call）的 token 预算 |
| `tts_pad_protocol: revised` | 遇到 `<tts_pad>` 时保持 spoken slot 开启（`legacy` 在首个 pad 关闭） |
| `listen_speak_decision_mode: binary` | 比较 `{<|listen|>, <|speak|>}` 的 P(speak) 与 `speak_threshold`；轮次开启期间锁定 `<|speak|>` |
| `speak_threshold: 0.3` | binary 模式下选择 `<|speak|>` 的 P(speak) 阈值 |
| `speech.n_timesteps: 5` | 每个语音块的 flow-matching 步数，需与 checkpoint 一致 |

### 4.2 会话配置与工具调用流程

FC 会话在 `session.update` 中围绕参考音频构造 prompt：

| 会话字段 | 在 FC 中的作用 |
|---|---|
| `instructions` | 放在 `<|im_start|>system\n` 之后、参考音频之前的系统前缀 |
| `sglang.reference_audio` | 输入参考音频（base64 PCM16 WAV）；缺省使用部署的 `reference_audio` |
| `sglang.post_audio_instructions` | 放在参考音频之后、`<|im_end|>` 之前的任务提示与工具定义 |
| `sglang.tts_reference_audio` | 输出音色参考；缺省回退 `reference_audio` |
| `session.tools` | 客户端工具的 JSON schema；仅在 FC 部署被接受 |
| `sglang.sampling` | 上述 FC 采样设置（会话打开时固定） |

请把模型需要读取的工具定义写进 prompt 文本（`instructions` 或 `sglang.post_audio_instructions`），同时在 `session.tools` 中声明同名函数 JSON schema；服务端**不会**把 `session.tools` 渲染进 prompt。

每单元流程：

1. 发送 1 秒音频（`input_audio_buffer.append`，按 160 ms 帧、16 kHz 下 1280 个 PCM16 采样）。
2. 等待 `response.function_call_arguments.done`；本地执行工具后发送 `conversation.item.create`，`item.type = "function_call_output"`，携带同一 `call_id` 与非空 `output`（≤ 3000 字符）。
3. 服务端缓存工具结果，并在下一单元输入的音频之后、spoken slot 之前，通过 `<input_event_slot>`（含 `<tool_response_event>`、`<tool_call_id>`、`<tool_response>`）插入。
4. 等待 `sglang.unit.done` 再发送下一单元。FC 是 **lock-step** 的。

### 4.3 最小 WebSocket 客户端

事件端点与连续流协议相同（省略 `run_tool` / `play_pcm` 辅助函数）：

```python
import asyncio, base64, json, websockets

async def run_unit(ws, unit_pcm16_16k):
    seq = 0
    for offset in range(0, len(unit_pcm16_16k), 1280):
        frame = unit_pcm16_16k[offset: offset + 1280]
        await ws.send(json.dumps({
            "type": "input_audio_buffer.append",
            "event_id": f"audio-{seq}",
            "audio": base64.b64encode(frame).decode(),
            "sglang": {"seq": seq, "t_start_ms": offset / 32},
        }))
        seq += 1
    while True:
        event = json.loads(await ws.recv())
        kind = event["type"]
        if kind == "response.function_call_arguments.done":
            output = run_tool(event["name"], json.loads(event["arguments"]))
            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "event_id": f"tool-{event['call_id']}",
                "item": {
                    "type": "function_call_output",
                    "call_id": event["call_id"],
                    "output": output,
                },
            }))
        elif kind == "response.output_audio.delta":
            play_pcm(base64.b64decode(event["delta"]))  # 24 kHz 单声道 PCM16
        elif kind == "response.output_text.delta":
            print(event["delta"], end="")
        elif kind == "sglang.unit.decision":
            pass  # speak_probability, is_listen, end_of_turn
        elif kind == "sglang.unit.done":
            return
        elif kind == "error":
            raise RuntimeError(event["error"])

async def main(unit_pcm16_16k, reference_wav, voice_wav):
    async with websockets.connect("ws://localhost:8000/v1/realtime") as ws:
        assert json.loads(await ws.recv())["type"] == "session.created"
        await ws.send(json.dumps({
            "type": "session.update",
            "event_id": "cfg-1",
            "session": {
                "instructions": "You are a helpful voice agent.",
                "output_modalities": ["audio", "text"],
                "tools": [{
                    "type": "function",
                    "name": "get_weather",
                    "description": "Look up the weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }],
                "sglang": {
                    "post_audio_instructions": "<任务提示与工具定义>",
                    "reference_audio": {
                        "media_type": "audio/wav",
                        "data": base64.b64encode(reference_wav).decode(),
                    },
                    "tts_reference_audio": {
                        "media_type": "audio/wav",
                        "data": base64.b64encode(voice_wav).decode(),
                    },
                    "sampling": {
                        "duplex_protocol": "fc",
                        "greedy": True,
                        "max_new_tokens_per_unit": 24,
                        "non_spoken_budget_while_listening": 45,
                        "non_spoken_budget_while_speaking": 25,
                        "tts_pad_protocol": "revised",
                        "force_listen_count": 0,
                        "strict_unit": True,
                        "log_prob": True,
                        "listen_speak_decision_mode": "binary",
                        "speak_threshold": 0.3,
                    },
                },
            },
        }))
        assert json.loads(await ws.recv())["type"] == "session.updated"
        await run_unit(ws, unit_pcm16_16k)
        await ws.send(json.dumps({"type": "sglang.input_audio.end", "event_id": "end-1"}))
        while True:
            event = json.loads(await ws.recv())
            if event["type"] == "sglang.input_audio.drained":
                break
        await ws.send(json.dumps({"type": "session.close", "event_id": "close-1"}))
```

关键事件：

- `response.function_call_arguments.done` —— 完整的工具调用（`call_id`、`name`、JSON `arguments`）。
- `conversation.item.create`（`item.type = "function_call_output"`）—— 回传工具结果。
- `response.output_audio.delta` / `response.output_text.delta` —— 流式音频 / 文本。
- `sglang.unit.decision` —— `speak_probability`、`is_listen`、`end_of_turn`（空轮次结束时没有 `is_listen`）。
- `sglang.unit.done` —— 单元结束，可发送下一单元。

## 5. 注意事项与限制

1. **FC 与连续流** —— 普通对话/旁白使用常规全双工协议；FC agent 协议仅适用于 tokenizer 含 FC slot token（`<ai_non_spoken_slot>`、`<input_event_slot>`、`<tool_call>` 等）且采样设置 `duplex_protocol: fc` 的部署。
2. **FC 为 lock-step** —— 发送一个单元，等待事件与 `sglang.unit.done`，回传工具结果后再发下一单元。lock-step 客户端请保持 `max_sessions: 1`。
3. **混合骨干** —— 线性注意力状态无法从 radix cache 恢复，因此 5.5 配置在 thinker / talker 上关闭 radix cache。
4. **语音输出** —— `/v1/audio/speech` 为非流式。
5. **相关页面** —— 原生 [SGLang（SRT）](minicpm-o5_5_sglang.md) 用于单工视觉语言服务；另一套实时栈见 [vLLM-Omni](../vllm/minicpm-o5_5_vllm_omni.md)。
