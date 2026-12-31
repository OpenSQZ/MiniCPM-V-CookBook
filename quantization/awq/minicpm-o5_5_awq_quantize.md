# AWQ

> [!NOTE]
> **Support:** MiniCPM-o 5.5 (35B-A3B)

> [!NOTE]
> **Use `llm-compressor` for a clean 4-bit checkpoint.** MiniCPM-o 5.5 **35B-A3B** keeps its MoE
> routed experts as fused 3D parameters; plain AutoAWQ only quantizes `nn.Linear` and would skip
> them (~94% of params). The published `-AWQ` checkpoint is a **`compressed-tensors` W4A16**
> checkpoint produced with `llm-compressor` (only the routed experts `gate_proj` / `up_proj` /
> `down_proj` are quantized; vision tower, audio encoder, merger/resampler, TTS, audio projection
> layer, embeddings, `lm_head`, attention / linear-attention, router `gate`, and shared experts
> stay BF16). It loads directly with vLLM.

## Method 1 — Use the pre-quantized checkpoint with vLLM

### 1. Download

```bash
# HuggingFace
git clone https://huggingface.co/openbmb/MiniCPM-o-5_5-AWQ
# ModelScope
modelscope download --model OpenBMB/MiniCPM-o-5_5-AWQ --local_dir ./MiniCPM-o-5_5-AWQ
```

### 2. Run with vLLM

Requires a vLLM build containing [PR #76852](https://github.com/vllm-project/vllm/pull/76852) (stock 0.35.0 lacks MiniCPM-o 5.5).

```python
from openai import OpenAI
import base64

client = OpenAI(api_key="token-abc123", base_url="http://localhost:8000/v1")

with open("./assets/airplane.jpeg", "rb") as f:
    image = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("utf-8")

resp = client.chat.completions.create(
    model="openbmb/MiniCPM-o-5_5-AWQ",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Please describe this image"},
            {"type": "image_url", "image_url": {"url": image}},
        ],
    }],
    extra_body={"stop_token_ids": [248044, 248046]},
)
print(resp.choices[0].message.content)
```

Launch the server the same way as the BF16 checkpoint (see [vLLM deployment](../../deployment/vllm/minicpm-o5_5_vllm.md)):

```bash
vllm serve openbmb/MiniCPM-o-5_5-AWQ --trust-remote-code --max-model-len 4096 --dtype auto
```

An offline example with `vllm.LLM`:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="openbmb/MiniCPM-o-5_5-AWQ",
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

The [released AWQ settings](https://huggingface.co/openbmb/MiniCPM-o-5_5-AWQ/blob/a1b37521fc2b1d51a04392cca903d697b2373fae/recipe.yaml)
mention four custom mapping groups without listing their patterns. This example uses one
mapping within each routed expert, from `up_proj` to `down_proj`. It leaves the shared
normalization and router alone and does not reproduce the release's post-export corrections.
Use Method 1 for the published weights.

Pass a tokenized `Dataset` to `oneshot`. The text batches match `model.llm`, so the
target names start at `model.layers`. Only the routed experts' three projections
use W4A16. The preset already sets the group size to 128. The save hook on the outer
model exports the multimodal weights and the compression configuration together.

Save the following as `quantize_awq.py` in the working directory.

```python
from pathlib import Path
from shutil import copy2, copytree

from datasets import Dataset, load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQMapping, AWQModifier
from llmcompressor.transformers.compression.compressed_tensors_utils import modify_save_pretrained
from transformers import AutoModel, AutoTokenizer

MODEL = Path("MiniCPM-o-5_5")
SAVE = Path("MiniCPM-o-5_5-AWQ-custom")
if SAVE.exists():
    raise FileExistsError(SAVE)

model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
text_model = model.llm
text_model.config.name_or_path = str(MODEL)

num_samples, max_length = 32, 256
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
recipe = [
    AWQModifier(
        mappings=[AWQMapping(EXPERT + "up_proj$", [EXPERT + "down_proj$"])],
        duo_scaling="both",
        n_grid=10,
    ),
    QuantizationModifier(targets=targets, scheme="W4A16"),
]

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
USE_HUB_KERNELS=0 PYTHONPATH="$PWD/.o55-imports" python quantize_awq.py
```

### Recommended sampling parameters

`temperature=0.6`, `top_p=0.95`, `top_k=20`, `stop_token_ids=[248044, 248046]`.
