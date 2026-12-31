# MiniCPM-V 4.6 - llama.cpp

> [!NOTE]
> MiniCPM-V 4.6 已合并到官方 `llama.cpp`（[PR #22529](https://github.com/ggml-org/llama.cpp/pull/22529)），从 release [`b9049`](https://github.com/ggml-org/llama.cpp/releases/tag/b9049) 开始包含。
>
> 与 v4.5 相比，v4.6 重做了视觉塔（resampler 被替换为新的 merger 结构，提升 ViT 推理效率），并且 GGUF 转换合并到了标准的 `convert_hf_to_gguf.py` 流程中 —— **不再需要专用的 surgery 脚本**。

## 1. 编译安装 llama.cpp

克隆 llama.cpp 代码仓库（需要 release `b9049` 及之后的提交）：

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
```

使用 `CMake` 构建（详见[构建文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)）：

**CPU / Metal：**

```bash
cmake -B build
cmake --build build --config Release
```

**CUDA：**

```bash
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release
```

## 2. 获取 GGUF 权重

### 方法一：下载官方 GGUF 文件

从仓库中下载语言模型文件（如 `MiniCPM-V-4_6-Q4_K_M.gguf`）与视觉模型文件（`mmproj-model-f16.gguf`，默认 16x 版本）：

- HuggingFace：<https://huggingface.co/openbmb/MiniCPM-V-4.6-gguf>
- 魔搭社区：<https://modelscope.cn/models/OpenBMB/MiniCPM-V-4.6-gguf>

Thinking 版本在以下仓库单独发布：

- HuggingFace：<https://huggingface.co/openbmb/MiniCPM-V-4.6-Thinking-gguf>
- 魔搭社区：<https://modelscope.cn/models/OpenBMB/MiniCPM-V-4.6-Thinking-gguf>

> [!NOTE]
> 官方 GGUF 仓库只提供默认的 **16x** 视觉模型文件（`mmproj-model-f16.gguf`），**没有预编译的 4x mmproj**。如需 4x 版本，请参考下文第 4 节，从 PyTorch 模型自行导出。

### 方法二：从 PyTorch 模型转换

下载 PyTorch 模型：

- HuggingFace：<https://huggingface.co/openbmb/MiniCPM-V-4.6>（或 `MiniCPM-V-4.6-Thinking`）
- 魔搭社区：<https://modelscope.cn/models/OpenBMB/MiniCPM-V-4.6>

用 `llama.cpp` 仓库自带的标准脚本 `convert_hf_to_gguf.py` 直接转换：

```bash
# 1) 将语言模型 + 视觉 merger 转为 GGUF
python ./convert_hf_to_gguf.py /path/to/MiniCPM-V-4.6 \
    --outfile /path/to/MiniCPM-V-4.6/MiniCPM-V-4_6-F16.gguf \
    --outtype f16

# 2) 转换视觉 projector（mmproj）
python ./convert_hf_to_gguf.py /path/to/MiniCPM-V-4.6 \
    --mmproj \
    --outfile /path/to/MiniCPM-V-4.6/mmproj-model-f16.gguf
```

`convert_hf_to_gguf.py` 会从 `config.json` 自动识别 `MiniCPMV4_6ForConditionalGeneration`，同时输出 LM 与视觉塔。第 2 步生成的是默认的 16x 版本；如需 4x 版本，请参考下文第 4 节。

> v4.6 不再需要 `legacy-models/minicpmv-surgery.py` + `minicpmv-convert-image-encoder-to-gguf.py` 这套两步流程。如果您在跟随旧的 v4.5 文档，请忽略这些脚本。

## 3. 模型推理

> [!IMPORTANT]
> 新版 llama.cpp（[PR #20606](https://github.com/ggml-org/llama.cpp/pull/20606) 之后）的 `--reasoning` 默认值为 `auto`，会从 chat template 自动启用 thinking。**v4.6 Instruct 模型本身不输出 `<think>` 块**，但其模板默认会开启 thinking，导致 Instruct 推理输出异常。**请在所有 Instruct 推理命令中显式加 `--reasoning off` 关闭。** Thinking 模型则保留默认或显式 `--reasoning on`。

```bash
cd build/bin/

# F16 版本
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6/MiniCPM-V-4_6-F16.gguf \
    --mmproj /path/to/MiniCPM-V-4.6/mmproj-model-f16.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --reasoning off \
    --image xx.jpg -p "请描述这张图片"

# INT4 量化版本
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6/MiniCPM-V-4_6-Q4_K_M.gguf \
    --mmproj /path/to/MiniCPM-V-4.6/mmproj-model-f16.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --reasoning off \
    --image xx.jpg -p "请描述这张图片"

# 交互模式
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6/MiniCPM-V-4_6-Q4_K_M.gguf \
    --mmproj /path/to/MiniCPM-V-4.6/mmproj-model-f16.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --reasoning off \
    --image xx.jpg -i
```

部署 **Thinking** 模型时，可通过 `--jinja` + `--reasoning-budget` 控制思考预算（`--reasoning` 默认 `auto`，对 Thinking 模型会自动开启）：

```bash
# Thinking 模型 - 不限制思考输出
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6-Thinking/MiniCPM-V-4_6-Thinking-Q4_K_M.gguf \
    --mmproj /path/to/MiniCPM-V-4.6-Thinking/mmproj-model-f16.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --image xx.jpg --jinja --reasoning-budget -1 -p "图中有什么？"

# Thinking 模型 - 跳过开头的 <think> 块（直接出答案）
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6-Thinking/MiniCPM-V-4_6-Thinking-Q4_K_M.gguf \
    --mmproj /path/to/MiniCPM-V-4.6-Thinking/mmproj-model-f16.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --image xx.jpg --jinja --reasoning-budget 0 -p "图中有什么？"
```

Instruct 模型本身不会生成 `<think>` 块，因此 `--reasoning-budget` 在它上面是无效的。

**命令行参数说明：**

| 参数 | 含义 |
| :--- | :--- |
| `-m, --model` | 语言模型路径 |
| `--mmproj` | 视觉模型路径 |
| `--image` | 输入图片路径 |
| `-p, --prompt` | 提示词 |
| `-c, --ctx-size` | 输入上下文最大长度 |
| `-rea, --reasoning [on\|off\|auto]` | 是否启用思考；默认 `auto`，会从 chat template 推断。**Instruct 模型必须显式 `off`**，Thinking 模型可保留默认或显式 `on` |
| `--reasoning-budget` | 最大思考输出 token 数（`-1` 无限制，`0` 立即结束）；仅在 Thinking 模型有效 |
| `--jinja` | 使用模型自带的 Jinja chat template（新版 llama.cpp 默认已启用） |

## 4. 视觉 token 压缩（`downsample_mode`：16x / 4x）

MiniCPM-V 4.6 支持两种视觉 token 压缩模式，由 `downsample_mode` 指定（默认 `16x`）：

- **`16x`**（默认）：压缩更激进，视觉 token 更少，prefill 更快、显存占用更低。官方 GGUF 仓库提供的就是这一版本。
- **`4x`**：每张图片的视觉 token 数量约为 16x 的 4 倍，更适合细粒度文字 / OCR 类输入，代价是上下文更长、prefill 更慢。

> [!IMPORTANT]
> 在 llama.cpp 中，`downsample_mode` 是在**转换时写入 mmproj GGUF 的**，不是请求级参数：
>
> - `--mmproj` 转换会读取 PyTorch 模型目录下 `preprocessor_config.json` 里的 `downsample_mode`，并把 `clip.vision.projector.scale_factor` 写入 mmproj（`4` 表示 16x，`2` 表示 4x）。
> - 推理时 mtmd 加载器完全根据这个 `clip.vision.projector.scale_factor` 选择视觉计算图。LM GGUF 不受影响，无需重新转换。
> - 在 OpenAI 兼容接口的请求体里传 `"downsample_mode": "4x"`（例如客户端的「自定义 JSON」字段）**不会生效** —— llama.cpp 不解析该字段，请求仍然按已加载 mmproj 对应的模式运行。
> - 按请求切换 `downsample_mode` 只有 Transformers 原生支持（`apply_chat_template(..., downsample_mode=...)` / `generate(..., downsample_mode=...)`）。

### 导出 4x mmproj

官方 PyTorch 模型（`openbmb/MiniCPM-V-4_6` 与 `openbmb/MiniCPM-V-4_6-Thinking`）的 `preprocessor_config.json` 中**没有** `downsample_mode` 字段（缺省按 `16x` 处理），因此需要先手动添加再转换：

```bash
# 1) 复制 PyTorch 模型目录（Thinking 版本把源目录换成 MiniCPM-V-4_6-Thinking）
cp -r /path/to/MiniCPM-V-4.6 /path/to/MiniCPM-V-4.6-4x

# 2) 在副本的 preprocessor_config.json 中添加 "downsample_mode": "4x"
python - <<'EOF'
import json
p = "/path/to/MiniCPM-V-4.6-4x/preprocessor_config.json"
cfg = json.load(open(p))
cfg["downsample_mode"] = "4x"
json.dump(cfg, open(p, "w"), indent=2)
EOF

# 3) 只重新转换视觉 projector（需要 llama.cpp >= release b9049）
python ./convert_hf_to_gguf.py /path/to/MiniCPM-V-4.6-4x \
    --mmproj \
    --outfile /path/to/MiniCPM-V-4.6/mmproj-model-f16-4x.gguf
```

然后用同一个 LM GGUF 搭配 4x projector 运行（Instruct 模型保留 `--reasoning off`，Thinking 模型不要加 —— 见第 3 节）：

```bash
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6/MiniCPM-V-4_6-Q4_K_M.gguf \
    --mmproj /path/to/MiniCPM-V-4.6/mmproj-model-f16-4x.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --reasoning off \
    --image xx.jpg -p "请描述这张图片"
```

### 验证 4x projector

检查 mmproj 里写入的元数据（`scale_factor` 为 `2` 表示 4x，`4` 表示 16x）：

```bash
python ./gguf-py/gguf/scripts/gguf_dump.py --no-tensors mmproj-model-f16-4x.gguf | grep scale_factor
```

也可以对比同一张图片在 `llama-server` 响应中的 `prompt_tokens` / `usage.prompt_tokens`：4x projector 的视觉 token 数应约为 16x 的 4 倍。

### 注意事项

- 4x 会带来约 **4 倍的视觉 token**，请相应增大上下文长度（例如 `-c 8192` 或更高，视图片数量/尺寸和 `max_slice_nums` 而定），并预留更高的 prefill 时间与显存。
- 如果不确定某个识别错误是否真的由 16x 视觉 token 压缩导致，建议先用 Transformers 参考实现（模型卡中 `processor.apply_chat_template(..., downsample_mode=...)` 的用法）在同一张图上对比 `downsample_mode="16x"` 与 `"4x"`，确认有效后再导出对应模式的 mmproj。
