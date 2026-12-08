"""
Unit tests for rerun_failed.py (no GPU, model or CLI binary needed).

Usage: python -m unittest discover -s evaluation/daily-omni -p 'test_*.py' -v
"""
import importlib
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


SAMPLES = [
    {
        "video_id": "vid_a",
        "VideoPath": "Videos/vid_a/vid_a_video.mp4",
        "WavPath": "Videos/vid_a/vid_a_audio.wav",
        "question": "What instrument is heard first?",
        "choices": ["A. Piano", "B. Guitar", "C. Drums", "D. Violin"],
        "gt_answer": "B",
    },
    {
        "video_id": "vid_a",
        "VideoPath": "Videos/vid_a/vid_a_video.mp4",
        "WavPath": "Videos/vid_a/vid_a_audio.wav",
        "question": "How many people appear on screen?",
        "choices": ["A. One", "B. Two", "C. Three", "D. Four"],
        "gt_answer": "C",
    },
]


class FakeClient:
    def __init__(self):
        self.prompts = []

    def infer(self, frame_paths, audio_paths, prompt, qid=""):
        self.prompts.append(prompt)
        return "C"


def make_prediction(sample, prediction):
    return {
        "prediction": prediction,
        "annotation": {
            "question": sample["question"],
            "choices": sample["choices"],
            "gt_answer": sample["gt_answer"],
            "video_id": sample["video_id"],
        },
    }


class RerunFailedSamplesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # eval_cpp_config reads ANNOTATION_PATH from the environment at import time.
        cls.class_tmp = tempfile.TemporaryDirectory()
        cls.annotation_path = os.path.join(cls.class_tmp.name, "daily_omni.jsonl")
        with patch.dict(os.environ, {"ANNOTATION_PATH": cls.annotation_path}):
            for name in ("eval_cpp_config", "rerun_failed"):
                sys.modules.pop(name, None)
            global rerun_failed
            rerun_failed = importlib.import_module("rerun_failed")

    @classmethod
    def tearDownClass(cls):
        cls.class_tmp.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        with open(self.annotation_path, "w", encoding="utf-8") as f:
            for sample in SAMPLES:
                f.write(json.dumps(sample) + "\n")

        self.output_json = os.path.join(self.tmp.name, "output.json")
        with open(self.output_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "predictions": [
                        make_prediction(SAMPLES[0], "B"),
                        make_prediction(SAMPLES[1], ""),
                    ]
                },
                f,
            )

        patches = [
            patch.object(
                rerun_failed,
                "prepare_video_frames",
                lambda video_path, sample_id: (["/tmp/f0.jpg"], [0.0]),
            ),
            patch.object(
                rerun_failed,
                "prepare_audio_segments",
                lambda audio_path, timestamps, sample_id: [],
            ),
            patch.object(rerun_failed, "cleanup_sample_media", lambda sample_id: None),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)

    def test_reruns_the_failed_question_not_the_first_one_of_the_video(self):
        self.assertEqual(rerun_failed.find_failed(self.output_json), [1])

        client = FakeClient()
        results = rerun_failed.rerun_failed_samples(
            client, self.output_json, [1], data_dir=self.tmp.name
        )

        self.assertEqual(len(client.prompts), 1)
        self.assertIn(SAMPLES[1]["question"], client.prompts[0])
        self.assertNotIn(SAMPLES[0]["question"], client.prompts[0])
        self.assertIn("Three", client.prompts[0])
        self.assertEqual(results, {1: "C"})

    def test_unknown_question_is_not_replaced_by_another_question(self):
        with open(self.output_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["predictions"][1]["annotation"]["question"] = "A question not in the JSONL"
        with open(self.output_json, "w", encoding="utf-8") as f:
            json.dump(data, f)

        client = FakeClient()
        results = rerun_failed.rerun_failed_samples(
            client, self.output_json, [1], data_dir=self.tmp.name
        )

        self.assertEqual(client.prompts, [])
        self.assertEqual(results, {1: ""})

    def test_uses_the_given_annotation_file(self):
        other = os.path.join(self.tmp.name, "custom.jsonl")
        with open(other, "w", encoding="utf-8") as f:
            f.write(json.dumps(SAMPLES[1]) + "\n")
        with open(self.annotation_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(SAMPLES[0]) + "\n")

        client = FakeClient()
        results = rerun_failed.rerun_failed_samples(
            client, self.output_json, [1],
            data_dir=self.tmp.name, annotation_path=other,
        )

        self.assertEqual(len(client.prompts), 1)
        self.assertIn(SAMPLES[1]["question"], client.prompts[0])
        self.assertEqual(results, {1: "C"})


if __name__ == "__main__":
    unittest.main()
