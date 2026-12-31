# GPTQ

> [!NOTE]
> **Support:** MiniCPM-o 5.5 (35B-A3B)

> [!NOTE]
> **Use `llm-compressor` for a clean 4-bit checkpoint.** MiniCPM-o 5.5 **35B-A3B** stores its MoE
> routed experts as fused parameters, which AutoGPTQ cannot quantize (it only handles `nn.Linear`).
> The published `-GPTQ` checkpoint is a **`compressed-tensors` W4A16** checkpoint produced with
> `llm-compressor` (only the routed experts are quantized; all multimodal / attention / router /
> shared-expert weights stay BF16) and loads directly with vLLM. For GGUF variants see the
> [GGUF guide](../gguf/minicpm-o5_5_gguf_quantize.md).

## Method 1 — Use the pre-quantized checkpoint with vLLM

### 1. Download

```bash
# HuggingFace
git clone https://huggingface.co/openbmb/MiniCPM-o-5_5-GPTQ
# ModelScope
modelscope download --model OpenBMB/MiniCPM-o-5_5-GPTQ --local_dir ./MiniCPM-o-5_5-GPTQ
```

### 2. Run with vLLM

Requires a vLLM build containing [PR #76852](https://github.com/vllm-project/vllm/pull/76852) (stock 0.35.0 lacks MiniCPM-o 5.5).

```bash
vllm serve openbmb/MiniCPM-o-5_5-GPTQ --trust-remote-code --max-model-len 4096 --dtype auto
```

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openbmb/MiniCPM-o-5_5-GPTQ",
    max_model_len=4096,
    trust_remote_code=True,
    limit_mm_per_prompt={"image": 5},
)
out = llm.chat(
    [{"role": "user", "content": [{"type": "text", "text": "(<image>./</image>)\nPlease describe this image"}]}],
    sampling_params=SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=1024,
                                   stop_token_ids=[248044, 248046]),
)
print(out[0].outputs[0].text)
```

## Method 2 — Quantize routed experts with llm-compressor

### 1. Prepare a separate environment

Use a fresh Python 3.12 environment on Linux with CUDA and start in an empty directory.
Allow disk space for both checkpoints and the bundled assets, plus enough GPU memory for
BF16 weights and calibration buffers. Review the pinned model code before enabling `trust_remote_code`.

Transformers checks for `minicpmo` when loading the model. `minicpmo-utils` 2.0.5 pins
Pillow 10.4.0 while llmcompressor 0.16.0 requires Pillow 12 or newer. For text calibration,
install the utility package in a separate import directory without its multimedia dependencies.
Use a separate environment for inference.

```bash
python -m pip install "llmcompressor==0.16.0" "transformers==5.27.0" "datasets==5.2.0" \
    "torch==2.14.0" "accelerate==1.15.0" librosa soundfile
python -m pip install --no-deps --target ./.o55-imports "minicpmo-utils==2.0.5"
hf download openbmb/MiniCPM-o-5_5 --revision 18ef3e5c94ad00c99fe984c8c111eda0d83c0152 \
    --local-dir ./MiniCPM-o-5_5
```

### 2. Calibrate the language model and save the full checkpoint

The [released GPTQ settings](https://huggingface.co/openbmb/MiniCPM-o-5_5-GPTQ/blob/464196aaa4baf49d33b5dd538f2595522d0123b6/recipe.yaml)
describe the checkpoint. Here `GPTQModifier` uses a block size of 128 by default and
`dampening_frac=0.01`. The example takes 512 Alpaca instructions and truncates each
formatted prompt to at most 2,048 tokens.

Pass a tokenized `Dataset` to `oneshot`. The text batches match `model.llm`, so the
target names start at `model.layers`. Only the routed experts' three projections
use W4A16. The preset already sets the group size to 128. The save hook on the outer
model exports the multimodal weights and the compression configuration together.

Save the following as `quantize_gptq.py` in the working directory.

```python
from pathlib import Path
from shutil import copy2, copytree

from datasets import Dataset, load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.transformers.compression.compressed_tensors_utils import modify_save_pretrained
from transformers import AutoModel, AutoTokenizer

MODEL = Path("MiniCPM-o-5_5")
SAVE = Path("MiniCPM-o-5_5-GPTQ-custom")
if SAVE.exists():
    raise FileExistsError(SAVE)

model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
text_model = model.llm
text_model.config.name_or_path = str(MODEL)

num_samples, max_length = 512, 2048
ds = load_dataset("tatsu-lab/alpaca", split="train")
prompts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": row["instruction"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    for row in ds.select(range(num_samples))
]
calib = Dataset.from_dict(
    tokenizer(prompts, add_special_tokens=False, truncation=True, max_length=max_length)
)

EXPERT = r"re:^model\.layers\.\d+\.mlp\.experts\.\d+\."
targets = [EXPERT + r"(gate_proj|up_proj|down_proj)$"]
recipe = GPTQModifier(targets=targets, scheme="W4A16", dampening_frac=0.01)

oneshot(
    model=text_model,
    processor=tokenizer,
    trust_remote_code_model=True,
    recipe=recipe,
    dataset=calib,
    num_calibration_samples=num_samples,
    max_seq_length=max_length,
)

modify_save_pretrained(model)
model.save_pretrained(SAVE, save_compressed=True)
tokenizer.save_pretrained(SAVE)
for name in ("preprocessor_config.json", "special_tokens_map.json", "chat_template.jinja"):
    copy2(MODEL / name, SAVE / name)
copytree(MODEL / "assets", SAVE / "assets")
```

Run the script with the isolated import directory on `PYTHONPATH`. Set `USE_HUB_KERNELS=0`
to skip optional kernel downloads during calibration.

```bash
USE_HUB_KERNELS=0 PYTHONPATH="$PWD/.o55-imports" python quantize_gptq.py
```

### Recommended sampling parameters

`temperature=0.6`, `top_p=0.95`, `top_k=20`, `stop_token_ids=[248044, 248046]`.
