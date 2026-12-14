import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ocrcpm.pipeline as pipeline  # noqa: E402


class StubEngine:
    def __init__(self, fn):
        self.fn = fn

    def start(self):
        pass

    def close(self):
        pass

    def predict_crop(self, image, prompt, max_new_tokens, slice_nums=None):
        return {"text": self.fn(image), "output_token_count": 1}


class InferResumeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        run_dir = root / "run"
        inter = run_dir / "runtime" / "intermediate"
        self.run_dir = run_dir
        self.inter = inter
        self.cfg = {
            "_meta": {
                "run_dir": str(run_dir),
                "runtime_intermediate_dir": str(inter),
                "active_intermediate_dir": str(inter),
            },
            "prompt": {"prompt_map": "", "override_mode": "legacy"},
            "logging": {"progress_log_every": 1000},
            "pipeline": {"page_workers": 1, "max_workers": 1},
            "run": {"mode": "full", "run_tag": "t", "run_root": str(root), "seed": 0},
            "input": {"limit": 0, "manifest": ""},
            "engine": {"type": "minicpm_vllm_openai_api", "model_name": "m"},
            "layout": {},
            "mm": {"max_slice_nums": 9},
            "decode": {},
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _write_page(self, color, num_blocks):
        (self.inter / "layouts").mkdir(parents=True, exist_ok=True)
        crop_dir = self.inter / "crops" / "page1"
        crop_dir.mkdir(parents=True, exist_ok=True)
        blocks = []
        for i in range(num_blocks):
            name = f"{i:03d}_text.png"
            Image.new("RGB", (32, 32), color).save(crop_dir / name)
            blocks.append({"block_id": i, "label": "text", "bbox": [0, 0, 32, 32], "order": i, "crop_filename": name})
        (self.inter / "layouts" / "page1.json").write_text(json.dumps({"image_id": "page1", "blocks": blocks}))

    def _infer(self, fn):
        with patch.object(pipeline, "create_engine", lambda cfg, run_dir: StubEngine(fn)):
            pipeline.prepare_run(self.cfg)
            summary = pipeline.infer_run(self.cfg)
        return summary, (self.run_dir / "output" / "page1.md").read_text(encoding="utf-8")

    def test_rerun_retries_page_with_failed_blocks(self):
        self._write_page("white", num_blocks=2)
        calls = {"n": 0}

        def flaky(_image):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("engine timeout")
            return "first block"

        summary, markdown = self._infer(flaky)
        self.assertEqual(summary["counts"]["failed"], 1)
        self.assertEqual(markdown, "first block")

        summary, markdown = self._infer(lambda _image: "recovered")
        self.assertEqual(summary["counts"]["failed"], 0)
        self.assertEqual(markdown, "recovered\n\nrecovered")

    def test_rerun_does_not_reuse_output_of_changed_page(self):
        self._write_page("white", num_blocks=1)
        _, markdown = self._infer(lambda _image: "OLD DOCUMENT")
        self.assertEqual(markdown, "OLD DOCUMENT")

        self._write_page("black", num_blocks=1)
        _, markdown = self._infer(lambda _image: "NEW DOCUMENT")
        self.assertEqual(markdown, "NEW DOCUMENT")

    def test_rerun_reuses_unchanged_complete_page(self):
        self._write_page("white", num_blocks=1)
        self._infer(lambda _image: "DONE")

        def must_not_run(_image):
            raise AssertionError("finished page was inferred again")

        summary, markdown = self._infer(must_not_run)
        self.assertEqual(summary["counts"]["failed"], 0)
        self.assertEqual(markdown, "DONE")


if __name__ == "__main__":
    unittest.main()
