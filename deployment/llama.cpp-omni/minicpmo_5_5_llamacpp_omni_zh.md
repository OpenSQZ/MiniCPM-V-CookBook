# MiniCPM-o 5.5 · llama.cpp-omni 使用指南

本文档介绍如何基于公开的 **llama.cpp-omni** 引擎运行 **MiniCPM-o 5.5 全栈**（LLM + 视觉 + 音频 + TTS + Token2Wav），遵循其 `docs/SKILL_cn.md` 中的部署路径（Apple Silicon / Metal，含 LES 2.0 专家调度）。

> 以下示例面向 Apple Silicon Mac（在 M5 32 GB 上验证）。引擎本身是标准 CMake 工程，也可在 Linux + CUDA 上编译；差异仅在 Metal 相关调优项。

推理链路分三层，**按顺序部署**：

```
浏览器 → MiniCPM-o 5.5 前端（页面 + 代理）→ gateway/worker（调度）→ llama-omni-server（引擎）
```

| 层 | 来源 | 默认端口 |
|---|---|---|
| 引擎 | [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni)，编译为 `llama-omni-server` | 19095 |
| Gateway + worker | MiniCPM-o 5.5 web 栈（`gateway.py` + `worker.py`） | 8066/8067、22465 |
| 前端 | [`OpenBMB/MiniCPM-o-Demo`](https://github.com/OpenBMB/MiniCPM-o-Demo) 的 `o5.5` 分支，`app/start.sh` | 9529（可配置） |

示例以 `<work>` 作为部署工作目录，本仓库位于其根目录。端口可改，但三层需保持一致。

## 1. 前置条件

- Apple Silicon Mac（在 M5 32 GB 上验证；Q4_K_M 权重约 20 GB，建议 ≥32 GB 内存，**同一时间只运行一个引擎实例**）。
- Xcode Command Line Tools、CMake + Ninja、Node.js ≥24。
- ≥35 GB 磁盘（权重 + 编译产物）。
- Python 3.12 虚拟环境（gateway/worker 与前端场景服务共用）。

版本对齐（部署前检查，以仓库自身声明为准）：

| 组件 | 当前来源 / 版本 |
|---|---|
| 引擎 | 本仓库（含解码专家缓存复用、双工语音优先级与 KV surgery token 阈值 —— PR [#207](https://github.com/tc-mb/llama.cpp-omni/pull/207)、[#215](https://github.com/tc-mb/llama.cpp-omni/pull/215)） |
| 前端 | `MiniCPM-o-Demo` `o5.5` 分支（含 `--disable-fc` 启动参数） |
| 权重 | MiniCPM-o 5.5 GGUF 发布包，布局见第 2 节 |

## 2. 权重下载、校验与目录布局

从官方 ModelScope / HuggingFace 发布页将 MiniCPM-o 5.5 GGUF 权重下载到 `<work>/models/`：

```bash
# HuggingFace
huggingface-cli download openbmb/MiniCPM-o-5_5-gguf --local-dir <work>/models

# 或 ModelScope
modelscope download --model OpenBMB/MiniCPM-o-5_5-gguf --local_dir <work>/models
```

必须保留目录布局（注意目录名严格为 `token2wav-gguf/`）：

```
<work>/models/
├── MiniCPM-o-5_5-Q4_K_M.gguf           # LLM 权重（约 20 GB；另有 Q8_0 / BF16）
├── audio/MiniCPM-o-5_5-audio-F16.gguf
├── vision/MiniCPM-o-5_5-vision-F16.gguf
├── tts/MiniCPM-o-5_5-tts-F16.gguf
├── tts/MiniCPM-o-5_5-projector-F16.gguf
└── token2wav-gguf/
    ├── encoder.gguf
    ├── flow_matching.gguf
    ├── flow_extra.gguf
    ├── causal_hift.gguf
    └── prompt_cache.gguf               # 5-step 默认音色缓存
```

说明：

- `prompt_cache.gguf` 必须匹配 **5 步** DiT 配置；10 步缓存会在启动时报错 `incompatible prompt cache for 5 DiT steps`。
- 视觉使用 GGUF + Metal；CoreML / ANE 包在该机器上更慢且 ANE 编译失败，无需使用。
- `audio/`、`vision/`、`tts/` 会根据 `-m` 传入的 LLM 路径自动发现。

## 3. 编译引擎

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build          # 产物：build/bin/llama-omni-server、libomni.dylib 等
```

## 4. 启动引擎（19095）

```bash
./build/bin/llama-omni-server -m <work>/models/MiniCPM-o-5_5-Q4_K_M.gguf \
  --moe-slot-bank 256 --moe-decode-window 48 -ngl 99 -c 16384 -b 2048 -ub 512 \
  -t 4 --seed 123 --host 127.0.0.1 --port 19095
```

`--moe-slot-bank` / `--moe-decode-window` 用于在 35B-A3B MoE 骨干上启用 **LES 2.0** 前瞻专家调度与 slot-bank 复用。

关键环境变量（实测调优，缺少任一项都会影响流畅度）：

| 变量 | 值 | 作用 |
|---|---|---|
| `OMNI_TTS_RETRY_FIRST` | 1 | 首音优化：在第二个单元边界刷出较短首窗（首音 2.1 s → 0.9 s，**请勿关闭**） |
| `LLAMA_MOE_KEEP_DECODE` | 1 | 解码专家跨帧缓存复用（命中率 77% → 93%） |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH` / `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` | 1 / 8 | 跨层专家预测与预取（深度变量名保留 `_PREFETCH_`） |
| `LLAMA_MOE_IO_THREADS` | 8 | 专家读取线程数 |
| `LLAMA_MOE_F_NOCACHE` | 0 | 与上述解码专家缓存复用配合 |
| `OMNI_O5_WINDOW_MODE` | capacity | 滑动窗口模式；使用下面两个变量做 token 阈值触发时设为 `kv_surgery` |
| `OMNI_O5_CONTEXT_MAX_TOKENS` / `OMNI_O5_CONTEXT_LOW_TOKENS` | 默认均为 0（按单元数触发） | `kv_surgery` 的 token 阈值：活跃 KV 超过 MAX 时滑动，降到 LOW 以下；需为 `n_ctx` 留余量 |
| `OMNI_O5_EAGER_PCM` | 1 | 提前发送整秒 PCM |
| `OMNI_O5_AUDIO_GRACE_MS` | 120 | 音频宽限期 |
| `OMNI_O5_REQUIRE_PROMPT_CACHE` | 1 | 要求 5 步音色缓存 |

服务起来后**必须先 POST 一次 `omni_init`** —— 否则引擎不会创建推理上下文（加载模型约需 1–2 分钟；成功返回 `"success": true`）：

```bash
curl -fsS --max-time 300 -H 'Content-Type: application/json' \
  -d '{"media_type":2,"duplex_mode":true,"use_tts":true,"fc_mode":false,"vision_backend":"metal","vision_coreml_model_path":"","output_dir":"<work>/output"}' \
  http://127.0.0.1:19095/v1/stream/omni_init
# 日志成功标记："=== omni_init success"
```

仅在需要运行 FC 会话时设置 `"fc_mode":true`（见第 6 节）。

## 5. 启动 gateway / worker（8066/8067 + 22465）

使用 Python 3.12 虚拟环境：

```bash
export O5_DEMO_CONFIG_PATH=<web-stack>/config.json
python gateway.py --host 127.0.0.1 --port 8066 --internal-host 127.0.0.1 --internal-port 8067 --http &
python worker.py  --host 127.0.0.1 --port 22465 --backend-server-url http://127.0.0.1:19095 &
```

在 gateway 内部端口上注册 worker。要点：

- **`model_id` 必须为 `MiniCPM-o-5.5`** —— 前端硬编码了该模型名，gateway 目录必须匹配，否则 WebSocket 会被拒绝。
- **显式声明 `capabilities`**：不能跑 FC 的机器不要带 `omni_fc`（前端会自动隐藏工具场景）；支持 FC 的部署加上 `omni_fc` 即可，无需改前端。

```bash
# worker 在 127.0.0.1:22465，引擎在 19095
curl -fsS -X PUT -H 'Content-Type: application/json' -d '{
  "endpoint":"127.0.0.1:22465","gpu_group":"metal",
  "labels":{"model":"MiniCPM-o-5.5","runtime":"cpp"},
  "model_id":"MiniCPM-o-5.5",
  "model_info":{"model_id":"MiniCPM-o-5.5","runtime":"cpp","precision":"Q4_K_M"},
  "capabilities":["chat","streaming","half_duplex_audio","audio_duplex","omni_duplex"]
}' http://127.0.0.1:8067/internal/workers/<worker-name>
```

worker 为单会话：同一时间只服务一个通话；打开的浏览器标签页会一直占用它。

## 6. 启动前端（MiniCPM-o 5.5；FC 开关在这里）

```bash
git clone -b o5.5 https://github.com/OpenBMB/MiniCPM-o-Demo.git
cd MiniCPM-o-Demo/app
bash scripts/prepare-gallery.sh        # 场景服务依赖（会创建 .venv）
cd playground && npm ci && cd ..
./start.sh local 9529 ws://127.0.0.1:8066/v1/realtime              # 完整模式
./start.sh local 9529 ws://127.0.0.1:8066/v1/realtime --disable-fc  # 无 FC 模式
```

- `--disable-fc` 是**命令行参数**（构建时注入 `VITE_PLAYGROUND_ALLOW_FC=0`）：隐藏工具开关与 FC 场景，只保留自然对话 / 视频双工。
- **32 GB 的 Mac 必须使用 `--disable-fc`**：FC 会话每秒约需 1.25 s 计算量（超出实时预算 25%，语音会卡顿）；普通双工路径约 0.8 s/s，可保持流畅。
- 未带 gateway URL 时在页面连接设置中填写；带了则页面会代理到该 gateway（页面可为 HTTPS，gateway 可为 WS）。
- 启动脚本会处理端口选择（被占用时自动递增）、场景服务（默认 10032）、`vite build` 与 `vite preview`。

## 7. 验证

```bash
curl -s http://127.0.0.1:19095/health    # {"engine":"comni","status":"ok"}
curl -s http://127.0.0.1:22465/health    # "worker_status":"idle"
curl -s http://127.0.0.1:8066/v1/models  # id=MiniCPM-o-5.5, capabilities.request_types
curl -s http://127.0.0.1:9529/           # 页面可加载
```

在浏览器中开始对话后，引擎日志应出现 `create_session_octx: ... duplex=1, fc=0`（FC 会话为 `fc=1`）；模型回复包含音频（`response.output.delta`，`kind=audio`）。

## 8. 故障排查

| 现象 | 原因与处理 |
|---|---|
| `incompatible prompt cache for 5 DiT steps` | 使用了 10 步缓存；改用 5 步 `prompt_cache.gguf`（第 2 节） |
| 前端提示 "当前只支持 MiniCPM-o-5.5" | gateway 注册的 `model_id` 不是 `MiniCPM-o-5.5`；修正注册（第 5 节） |
| 语音卡顿 | ① 会话跑在 FC 模式（引擎日志 `fc=1` → 前端使用 `--disable-fc`）② 缺少引擎环境变量（第 4 节）③ prompt cache 不是 5 步 |
| 新会话一直排队 | worker 被占用：`curl :22465/health` 显示 `duplex_active`；让占用者关闭标签页，或重启 gateway 栈 |
| `ps eww` 看不到引擎环境变量 | macOS 会截断显示；以启动脚本 / plist 为准 |
| 内存不足以再开一个引擎 | 32 GB 机器只运行一个引擎实例 |

## 参考资料

- 引擎：<https://github.com/tc-mb/llama.cpp-omni>（部署说明：`docs/SKILL.md` / `docs/SKILL_cn.md`）
- 模型（PyTorch）：<https://huggingface.co/openbmb/MiniCPM-o-5_5> · <https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5>
- 模型（GGUF）：<https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf> · <https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-gguf>
- 前端 / Demo：<https://github.com/OpenBMB/MiniCPM-o-Demo>（`o5.5` 分支）
- 上游 llama.cpp 文本 + 视觉指南：[llama.cpp](../llama.cpp/minicpm-o5_5_llamacpp.md)
