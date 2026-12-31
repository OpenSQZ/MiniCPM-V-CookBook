# MiniCPM-V 4.6 - llama.cpp

> [!NOTE]
> MiniCPM-V 4.6 support has been merged into the official `llama.cpp` ([PR #22529](https://github.com/ggml-org/llama.cpp/pull/22529)) and is included starting from release [`b9049`](https://github.com/ggml-org/llama.cpp/releases/tag/b9049).
>
> Compared to v4.5, v4.6 reworks the vision tower (the resampler is replaced by a new merger structure for better ViT efficiency), and GGUF conversion is now folded into the standard `convert_hf_to_gguf.py` flow — no model-specific surgery script is needed.

## 1. Build llama.cpp

Clone the upstream repository (require commit on/after release `b9049`):

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
```

Build with `CMake` (see [build docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) for details):

**CPU / Metal:**

```bash
cmake -B build
cmake --build build --config Release
```

**CUDA:**

```bash
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release
```

## 2. GGUF files

### Option 1: Download official GGUF files

Download the language model file (e.g., `MiniCPM-V-4_6-Q4_K_M.gguf`) and the vision projector (`mmproj-model-f16.gguf`, the default 16x variant) from:

- HuggingFace: <https://huggingface.co/openbmb/MiniCPM-V-4.6-gguf>
- ModelScope: <https://modelscope.cn/models/OpenBMB/MiniCPM-V-4.6-gguf>

The Thinking variant is published separately at:

- HuggingFace: <https://huggingface.co/openbmb/MiniCPM-V-4.6-Thinking-gguf>
- ModelScope: <https://modelscope.cn/models/OpenBMB/MiniCPM-V-4.6-Thinking-gguf>

> [!NOTE]
> The official GGUF repositories ship only the default **16x** vision projector (`mmproj-model-f16.gguf`); there is no prebuilt 4x mmproj. To use the 4x variant, export the projector from the PyTorch checkpoint as described in section 4 below.

### Option 2: Convert from PyTorch model

Download the PyTorch checkpoint:

- HuggingFace: <https://huggingface.co/openbmb/MiniCPM-V-4.6> (or `MiniCPM-V-4.6-Thinking`)
- ModelScope: <https://modelscope.cn/models/OpenBMB/MiniCPM-V-4.6>

Run the standard `convert_hf_to_gguf.py` from the `llama.cpp` repo:

```bash
# 1) Convert the language model + vision merger to GGUF
python ./convert_hf_to_gguf.py /path/to/MiniCPM-V-4.6 \
    --outfile /path/to/MiniCPM-V-4.6/MiniCPM-V-4_6-F16.gguf \
    --outtype f16

# 2) Convert the vision projector (mmproj)
python ./convert_hf_to_gguf.py /path/to/MiniCPM-V-4.6 \
    --mmproj \
    --outfile /path/to/MiniCPM-V-4.6/mmproj-model-f16.gguf
```

`convert_hf_to_gguf.py` autodetects `MiniCPMV4_6ForConditionalGeneration` from `config.json` and emits both the LM and the vision tower. The projector produced by step 2 is the default 16x variant; for the 4x variant, see section 4 below.

> v4.6 no longer needs the `legacy-models/minicpmv-surgery.py` + `minicpmv-convert-image-encoder-to-gguf.py` two-step. If you're following an older v4.5 guide, ignore those scripts here.

## 3. Model Inference

> [!IMPORTANT]
> Recent `llama.cpp` builds (after [PR #20606](https://github.com/ggml-org/llama.cpp/pull/20606)) default `--reasoning` to `auto`, which enables thinking from the chat template. **The v4.6 Instruct checkpoint does not emit `<think>` blocks**, but its template enables thinking by default, producing broken Instruct output. **Always pass `--reasoning off` explicitly on Instruct inference commands.** For the Thinking checkpoint, leave it as default or pass `--reasoning on`.

```bash
cd build/bin/

# F16 weights
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6/MiniCPM-V-4_6-F16.gguf \
    --mmproj /path/to/MiniCPM-V-4.6/mmproj-model-f16.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --reasoning off \
    --image xx.jpg -p "What is in the image?"

# Quantized INT4 weights
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6/MiniCPM-V-4_6-Q4_K_M.gguf \
    --mmproj /path/to/MiniCPM-V-4.6/mmproj-model-f16.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --reasoning off \
    --image xx.jpg -p "What is in the image?"

# Interactive mode
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6/MiniCPM-V-4_6-Q4_K_M.gguf \
    --mmproj /path/to/MiniCPM-V-4.6/mmproj-model-f16.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --reasoning off \
    --image xx.jpg -i
```

If you're running the **Thinking** checkpoint, you can control the reasoning budget through `--jinja` + `--reasoning-budget` (`--reasoning` defaults to `auto`, which enables thinking for that checkpoint automatically):

```bash
# Allow unlimited thinking (Thinking model)
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6-Thinking/MiniCPM-V-4_6-Thinking-Q4_K_M.gguf \
    --mmproj /path/to/MiniCPM-V-4.6-Thinking/mmproj-model-f16.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --image xx.jpg --jinja --reasoning-budget -1 -p "What is in the image?"

# Skip the leading <think> block on a Thinking model
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6-Thinking/MiniCPM-V-4_6-Thinking-Q4_K_M.gguf \
    --mmproj /path/to/MiniCPM-V-4.6-Thinking/mmproj-model-f16.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --image xx.jpg --jinja --reasoning-budget 0 -p "What is in the image?"
```

The Instruct checkpoint has no `<think>` block, so `--reasoning-budget` is a no-op there.

**Argument Reference:**

| Argument | Description |
| :--- | :--- |
| `-m, --model` | Path to the language model |
| `--mmproj` | Path to the vision projector |
| `--image` | Path to the input image |
| `-p, --prompt` | The prompt |
| `-c, --ctx-size` | Maximum context size |
| `-rea, --reasoning [on\|off\|auto]` | Enable / disable thinking. Default `auto` (read from chat template). **Must be `off` for Instruct**; can stay default or be `on` for Thinking |
| `--reasoning-budget` | Maximum tokens used for reasoning (`-1` unlimited, `0` immediate end); only meaningful for the Thinking checkpoint |
| `--jinja` | Use the model's Jinja chat template (enabled by default in recent llama.cpp) |

## 4. Vision token compression (`downsample_mode`: 16x / 4x)

MiniCPM-V 4.6 supports two visual-token compression modes, selected by `downsample_mode` (default `16x`):

- **`16x`** (default): more aggressive compression, fewer visual tokens, faster prefill and lower memory. This is what the official GGUF repositories ship.
- **`4x`**: 4x more visual tokens per image, better for fine-grained text / OCR-heavy inputs, at the cost of a longer context and more prefill time.

> [!IMPORTANT]
> In llama.cpp, `downsample_mode` is **baked into the mmproj GGUF at conversion time** — it is not a per-request parameter.
>
> - The `--mmproj` conversion reads `downsample_mode` from the checkpoint's `preprocessor_config.json` and writes `clip.vision.projector.scale_factor` into the mmproj (`4` for 16x, `2` for 4x).
> - At runtime the mtmd loader selects the vision graph purely from that `clip.vision.projector.scale_factor` value. The LM GGUF is unaffected, so it does not need to be re-converted.
> - Passing `"downsample_mode": "4x"` in an OpenAI-compatible request body (for example, in a client's "Custom JSON" field) has **no effect** — llama.cpp does not parse this field, so the request still runs with whatever mode the loaded mmproj was built for.
> - Per-request `downsample_mode` switching is only supported natively by Transformers (`apply_chat_template(..., downsample_mode=...)` / `generate(..., downsample_mode=...)`).

### Exporting a 4x mmproj

The official PyTorch checkpoints (`openbmb/MiniCPM-V-4_6` and `openbmb/MiniCPM-V-4_6-Thinking`) do **not** contain a `downsample_mode` field in `preprocessor_config.json` (it falls back to `16x`), so the field has to be added before conversion:

```bash
# 1) Copy the PyTorch checkpoint (use MiniCPM-V-4_6-Thinking for the Thinking variant)
cp -r /path/to/MiniCPM-V-4.6 /path/to/MiniCPM-V-4.6-4x

# 2) Add "downsample_mode": "4x" to preprocessor_config.json inside the copy
python - <<'EOF'
import json
p = "/path/to/MiniCPM-V-4.6-4x/preprocessor_config.json"
cfg = json.load(open(p))
cfg["downsample_mode"] = "4x"
json.dump(cfg, open(p, "w"), indent=2)
EOF

# 3) Convert only the projector (llama.cpp >= release b9049)
python ./convert_hf_to_gguf.py /path/to/MiniCPM-V-4.6-4x \
    --mmproj \
    --outfile /path/to/MiniCPM-V-4.6/mmproj-model-f16-4x.gguf
```

Then load the 4x projector with the same LM GGUF (use `--reasoning off` for Instruct, or omit it for Thinking — see section 3):

```bash
./llama-mtmd-cli \
    -m  /path/to/MiniCPM-V-4.6/MiniCPM-V-4_6-Q4_K_M.gguf \
    --mmproj /path/to/MiniCPM-V-4.6/mmproj-model-f16-4x.gguf \
    -c 8192 --temp 0.7 --top-p 0.8 --top-k 100 --repeat-penalty 1.05 \
    --reasoning off \
    --image xx.jpg -p "What is in the image?"
```

### Verifying the 4x projector

Check the metadata written into the mmproj (`scale_factor` should be `2` for 4x, `4` for 16x):

```bash
python ./gguf-py/gguf/scripts/gguf_dump.py --no-tensors mmproj-model-f16-4x.gguf | grep scale_factor
```

You can also compare `prompt_tokens` / `usage.prompt_tokens` in the `llama-server` response for the same image: the 4x projector should report roughly 4x the visual tokens of the 16x projector.

### Notes

- 4x produces roughly **4x more visual tokens**, so increase the context size accordingly (e.g. `-c 8192` or more, depending on image count/size and `max_slice_nums`) and expect higher prefill time and memory usage.
- If you are unsure whether a recognition error really comes from 16x visual-token compression, compare `downsample_mode="16x"` and `"4x"` with the Transformers reference implementation first (the `processor.apply_chat_template(..., downsample_mode=...)` usage in the model card) on the same image, then export the matching mmproj.
