# MiniCPM-o 5.5 — llama.cpp

> [!IMPORTANT]
> Upstream **llama.cpp** currently supports only the **text and vision** parts of MiniCPM-o 5.5. The audio and TTS parts are **not** converted by llama.cpp yet. For the full omni realtime stack use [llama.cpp-omni](../llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md) or [SGLang-Omni](../sglang/minicpm-o5_5_sglang_omni.md).

## 1. Prepare Models and Code

Download the [MiniCPM-o-5_5](https://huggingface.co/openbmb/MiniCPM-o-5_5) PyTorch checkpoint into a `MiniCPM-o-5_5` folder.

The language model is a Qwen3.5 MoE tower stored under `llm.*`; the vision tower is the same stack as MiniCPM-V 4.6/4.7: a SigLIP encoder, a window-attention `vit_merger` inserted at layer 6, and a final `DownsampleMLP` merger. In the checkpoint `config.json` the architecture is `MiniCPMO`, with `vision_config` describing the SigLIP tower and `preprocessor_config.json` carrying `scale_resolution` and `max_slice_nums`.

## 2. Build llama.cpp

See the official build [documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) for platform-specific options.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp

cmake -B build
cmake --build build --config Release
```

## 3. Convert to GGUF

MiniCPM-o 5.5 is converted directly with `convert_hf_to_gguf.py`. Run the same script twice on the Hugging Face directory: once for the language model, once with `--mmproj` for the multimodal projector.

```bash
# Language model
python ./convert_hf_to_gguf.py ../MiniCPM-o-5_5 --outfile ../MiniCPM-o-5_5/ggml-model-f16.gguf

# Multimodal projector (vision tower + window-attention vit_merger + DownsampleMLP merger)
python ./convert_hf_to_gguf.py ../MiniCPM-o-5_5 --mmproj --outfile ../MiniCPM-o-5_5/mmproj-model-f16.gguf

# Optional: quantize to Q4_K_M
./build/bin/llama-quantize ../MiniCPM-o-5_5/ggml-model-f16.gguf ../MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf Q4_K_M
```

Notes:

- The default projector merges **16×** (4×4 patches into one token). To keep **4× more visual tokens**, copy the model directory and set `"downsample_mode": "4x"` in the copy's `preprocessor_config.json` before running the `--mmproj` conversion; the loader reads `clip.vision.projector.scale_factor` to pick the graph.
- The converted projector uses the `minicpmo5_5` projector type and the same image preprocessing, canvas M-RoPE layout, and prompt markers (`<image_id>`, `<image>`, `</image>`, `<slice>`, `</slice>`) as MiniCPM-V 4.7.
- The canvas layout keeps the KV cache position in slot `t` and puts the image time coordinate in slot `z`, so the text GGUF must set `rope.section_order = zyxt` (e.g. `qwen35moe.rope.section_order = zyxt`). The text conversion writes this automatically.

## 4. Inference

```bash
# Single-turn
./build/bin/llama-mtmd-cli \
    -m ../MiniCPM-o-5_5/ggml-model-f16.gguf \
    --mmproj ../MiniCPM-o-5_5/mmproj-model-f16.gguf \
    -c 4096 --jinja \
    --image xx.jpg -p "What is in the image?"

# Conversation mode (quantized)
./build/bin/llama-mtmd-cli \
    -m ../MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf \
    --mmproj ../MiniCPM-o-5_5/mmproj-model-f16.gguf \
    --jinja
```

**Argument reference:**

| Argument | `-m, --model` | `--mmproj` | `--image` | `-p, --prompt` | `-c, --ctx-size` | `--jinja` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Description | Language model GGUF | Multimodal projector GGUF | Input image | Prompt text | Maximum context size | Enable Jinja chat-template rendering |

The chat template **disables thinking by default**. Enable it with:

```bash
./build/bin/llama-mtmd-cli \
    -m ../MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf \
    --mmproj ../MiniCPM-o-5_5/mmproj-model-f16.gguf \
    -c 4096 --jinja \
    --chat-template-kwargs '{"enable_thinking": true}' \
    --image xx.jpg -p "What is in the image?"
```

See [GGUF quantization](../../quantization/gguf/minicpm-o5_5_gguf_quantize.md) for imatrix / other quant types, and [llama.cpp-omni](../llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md) for audio, speech synthesis, and full-duplex streaming.
