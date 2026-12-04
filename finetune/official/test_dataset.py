import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


DATASET_PATH = Path(__file__).with_name("dataset.py")


class Tokenizer:
    im_start = "<im_start>"
    im_end = "<im_end>"
    unk_token = "<unk>"


def load_dataset_module():
    spec = importlib.util.spec_from_file_location("minicpm_dataset", DATASET_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreprocessSingleImagePlacementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset_module()

    def setUp(self):
        self.tokenizer = Tokenizer()
        self.image_placeholder = "<im_start><unk><unk><im_end>"

    def preprocess_and_capture(self, conversations):
        captured = {}

        def capture_conversation_to_ids(updated_conversations, *args):
            captured["conversations"] = copy.deepcopy(updated_conversations)
            return {
                "input_ids": [],
                "position_ids": [],
                "target": [],
                "image_bound": [],
            }

        with patch.object(
            self.dataset, "conversation_to_ids", capture_conversation_to_ids
        ):
            self.dataset.preprocess(
                {"<image>": object()},
                conversations,
                self.tokenizer,
                transform=lambda image: image,
                query_nums=2,
                max_length=32,
            )

        return captured["conversations"]

    def test_places_single_image_at_later_placeholder_turn(self):
        conversations = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Please inspect <image> now"},
            {"role": "assistant", "content": "Second answer"},
        ]

        updated = self.preprocess_and_capture(conversations)

        self.assertEqual(updated[0]["content"], "First question")
        self.assertEqual(
            updated[2]["content"],
            f"Please inspect {self.image_placeholder} now",
        )
        self.assertEqual(
            "\n".join(message["content"] for message in updated).count(
                self.image_placeholder
            ),
            1,
        )

    def test_keeps_front_fallback_without_placeholder(self):
        conversations = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
        ]

        updated = self.preprocess_and_capture(conversations)

        self.assertEqual(
            updated[0]["content"],
            f"{self.image_placeholder}\nFirst question",
        )


class ImageIdTokenizer(Tokenizer):
    slice_start = "<slice>"
    slice_end = "</slice>"
    im_id_start = "<image_id>"
    im_id_end = "</image_id>"


class PreprocessImageIdTest(unittest.TestCase):
    """Every image gets an <image_id> prefix, as in the HF image processor."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset_module()

    def preprocess_and_capture(self, images, content, slice_config):
        captured = {}

        def capture_conversation_to_ids(updated_conversations, *args):
            captured["content"] = updated_conversations[0]["content"]
            return {
                "input_ids": [],
                "position_ids": [],
                "target": [],
                "image_bound": [],
            }

        conversations = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": "ok"},
        ]
        with patch.object(
            self.dataset, "conversation_to_ids", capture_conversation_to_ids
        ):
            self.dataset.preprocess(
                images,
                conversations,
                ImageIdTokenizer(),
                transform=lambda image: image,
                query_nums=1,
                slice_config=slice_config,
                llm_type="qwen",
            )
        return captured["content"]

    def test_unsliced_image_gets_image_id(self):
        from PIL import Image

        content = self.preprocess_and_capture(
            {"<image>": Image.new("RGB", (28, 28))},
            "<image>hi",
            {"patch_size": 14, "max_slice_nums": 9, "scale_resolution": 28},
        )

        self.assertEqual(content, "<image_id>0</image_id><im_start><unk><im_end>hi")

    def test_image_ids_count_every_image(self):
        from PIL import Image

        content = self.preprocess_and_capture(
            {
                "<image_00>": Image.new("RGB", (28, 28)),
                "<image_01>": Image.new("RGB", (56, 28)),
            },
            "<image_00><image_01>hi",
            {"patch_size": 14, "max_slice_nums": 9, "scale_resolution": 28},
        )

        self.assertIn("<image_id>0</image_id><im_start><unk><im_end>", content)
        self.assertIn(
            "<image_id>1</image_id><im_start><unk><im_end>"
            "<slice><unk></slice><slice><unk></slice>",
            content,
        )

    def test_image_ids_without_slice_config(self):
        from PIL import Image

        content = self.preprocess_and_capture(
            {
                "<image_00>": Image.new("RGB", (28, 28)),
                "<image_01>": Image.new("RGB", (28, 28)),
            },
            "<image_00><image_01>hi",
            None,
        )

        self.assertIn("<image_id>0</image_id><im_start><unk><im_end>", content)
        self.assertIn("<image_id>1</image_id><im_start><unk><im_end>", content)
        self.assertEqual(content.count("<image_id>"), 2)


class MiniCPMTokenizer:
    eos_token = "</s>"
    eos_id = 2
    im_start_id = 101
    im_end_id = 102

    def encode(self, text):
        return [1] + [10 + len(word) for word in text.split()]


class ConversationToIdsMiniCPMTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset_module()

    def setUp(self):
        self.conversation = [
            {"role": "user", "content": "What is in the picture?"},
            {"role": "assistant", "content": "A cat on a sofa."},
        ]

    def test_builds_ids_for_minicpm_llm_type(self):
        ret = self.dataset.conversation_to_ids(
            self.conversation, MiniCPMTokenizer(), llm_type="minicpm"
        )

        self.assertEqual(ret["input_ids"].shape[-1], 12)
        self.assertEqual(ret["target"].shape[-1], 12)

    def test_truncates_to_max_length_for_minicpm_llm_type(self):
        ret = self.dataset.conversation_to_ids(
            self.conversation,
            MiniCPMTokenizer(),
            llm_type="minicpm",
            max_length=10,
        )

        self.assertEqual(ret["input_ids"].shape[-1], 10)
        self.assertEqual(ret["target"].shape[-1], 10)


if __name__ == "__main__":
    unittest.main()
