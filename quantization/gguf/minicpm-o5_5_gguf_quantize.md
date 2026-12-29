# MiniCPM-o 5.5 — GGUF Quantization Guide

This guide walks through converting the MiniCPM-o 5.5 PyTorch model to GGUF and quantizing it. The LLM GGUF produced here works with [`llama.cpp`](../../deployment/llama.cpp/minicpm-o5_5_llamacpp.md) (text + vision) and [`llama.cpp-omni`](../../deployment/llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md) (full omni stack).

> [!NOTE]
> **Prebuilt GGUFs** are published as `openbmb/MiniCPM-o-5_5-gguf` (Hugging Face / ModelScope). Its layout:
>
> - LLM: `MiniCPM-o-5_5-Q4_K_M.gguf` (~20 GB), `MiniCPM-o-5_5-Q3_K_M-imatrix.gguf` (~15.6 GiB), `MiniCPM-o-5_5-Q8_0.gguf`, `MiniCPM-o-5_5-BF16.gguf-*-of-00004.gguf`
> - Submodels: `vision/…-vision-F16.gguf`, `audio/…-audio-F16.gguf`, `tts/…-tts-F16.gguf`, `tts/…-projector-F16.gguf`
> - Token2Wav: `token2wav-gguf/{encoder,flow_matching,flow_extra,causal_hift,prompt_cache}.gguf`
>
> Use the **5-step** `prompt_cache.gguf` (a 10-step cache fails with `incompatible prompt cache for 5 DiT steps`).

### 1. Download the PyTorch Model

- HuggingFace: <https://huggingface.co/openbmb/MiniCPM-o-5_5>
- ModelScope: <https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5>

### 2. Convert to GGUF

Run from the root of a current `llama.cpp` checkout (must include [PR #35686](https://github.com/ggml-org/llama.cpp/pull/35686)):

```bash
# Step 1 — language model (Qwen3.5 MoE tower under llm.*)
python ./convert_hf_to_gguf.py /path/to/MiniCPM-o-5_5 \
    --outfile /path/to/MiniCPM-o-5_5/ggml-model-f16.gguf

# Step 2 — multimodal projector (SigLIP + vit_merger + DownsampleMLP)
python ./convert_hf_to_gguf.py /path/to/MiniCPM-o-5_5 \
    --mmproj \
    --outfile /path/to/MiniCPM-o-5_5/mmproj-model-f16.gguf
```

Notes:

- The default projector merges **16×** (4×4 patches into one token). For **4×** (4× more visual tokens), copy the model directory, set `"downsample_mode": "4x"` in the copy's `preprocessor_config.json`, and rerun the `--mmproj` conversion.
- The text conversion writes `rope.section_order = zyxt` automatically — required by the canvas M-RoPE layout. Do not strip it.
- The projector uses the `minicpmo5_5` type and the same image preprocessing / prompt markers as MiniCPM-V 4.7.

### 3. Quantize to INT4

```bash
./build/bin/llama-quantize \
    /path/to/MiniCPM-o-5_5/ggml-model-f16.gguf \
    /path/to/MiniCPM-o-5_5/ggml-model-Q4_K_M.gguf \
    Q4_K_M
```

Other common quant types: `Q5_K_M`, `Q6_K`, `Q8_0`. Keep the mmproj at `F16` and pair it with whichever LLM quantization you choose.

### 4. Imatrix Quantization for 35B-A3B

The 35B-A3B routed experts account for the majority of weights. An imatrix-based quant (e.g. `Q3_K_M` / mixed `Q4_K_M` with `ffn_(gate|up|down)_exps=Q3_K`) preserves quality at much lower size:

```bash
# 1) Calibration imatrix (e.g. wikitext-2)
./build/bin/llama-imatrix \
    -m /path/to/MiniCPM-o-5_5/ggml-model-f16.gguf \
    -f ./calib.txt \
    -o /path/to/MiniCPM-o-5_5/o5.imatrix.gguf

# 2) Quantize with the imatrix
./build/bin/llama-quantize \
    --imatrix /path/to/MiniCPM-o-5_5/o5.imatrix.gguf \
    /path/to/MiniCPM-o-5_5/ggml-model-f16.gguf \
    /path/to/MiniCPM-o-5_5/ggml-model-Q3_K_M-imatrix.gguf \
    Q3_K_M
```

For mixed-precision expert quantization, create `tensor-types.txt` (first-match-wins):

```text
ffn_(gate|up|down)_exps=Q3_K
```

and pass `--tensor-type-file ./tensor-types.txt` with base type `Q4_K_M`.

### 5. Full Omni GGUF Layout (llama.cpp-omni)

The audio / TTS / Token2Wav submodels are **not** produced by upstream `convert_hf_to_gguf.py`; use the prebuilt `MiniCPM-o-5_5-gguf` release (or `llama.cpp-omni`'s converter), placed next to the LLM GGUF:

```text
MiniCPM-o-5_5-gguf/
├── MiniCPM-o-5_5-Q4_K_M.gguf          # or Q3_K_M-imatrix / Q8_0 / BF16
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

See [llama.cpp-omni deployment](../../deployment/llama.cpp-omni/minicpmo_5_5_llamacpp_omni.md) for launching the full stack.

### Recommended sampling parameters

The checkpoint's `generation_config.json` uses `temperature=0.6`, `top_p=0.95`, `top_k=20` (`enable_thinking=false` by default).
