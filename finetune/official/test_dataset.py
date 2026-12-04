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


class ChatMLTokenizer:
    """Word-level ChatML tokenizer.

    With ``spm_role=True`` the role after <|im_start|> is encoded as a
    "▁assistant" piece, as the MiniCPM-V-4 (MiniCPM4) tokenizer does, so it
    differs from ``convert_tokens_to_ids("assistant")``.
    """

    special = {"<|im_start|>": 1, "<|im_end|>": 2, "\n": 3}
    eos_id = 2
    im_start_id = 4  # image markers, unused here
    im_end_id = 5

    def __init__(self, spm_role):
        self.spm_role = spm_role
        self.vocab = dict(self.special)

    def _id(self, piece):
        return self.vocab.setdefault(piece, len(self.vocab) + 10)

    def convert_tokens_to_ids(self, token):
        return self._id(token)

    def _encode_turn(self, role, content):
        role_piece = "▁" + role if self.spm_role else role
        ids = [1, self._id(role_piece), 3]
        ids += [self._id(word) for word in content.split()]
        return ids + [2, 3]

    def encode(self, text, add_special_tokens=True):
        assert text == "<|im_start|>assistant\n"
        return self._encode_turn("assistant", "")[:3]

    def apply_chat_template(self, chat, tokenize=True, add_generation_prompt=False):
        ids = [i for msg in chat for i in self._encode_turn(msg["role"], msg["content"])]
        return ids if tokenize else ""


class ConversationToIdsQwenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset_module()

    def setUp(self):
        self.conversation = [
            {"role": "user", "content": "What is it ?"},
            {"role": "assistant", "content": "A cat ."},
            {"role": "user", "content": "Color ?"},
            {"role": "assistant", "content": "Black ."},
        ]

    def trained_tokens(self, tokenizer):
        ret = self.dataset.conversation_to_ids(
            self.conversation, tokenizer, llm_type="qwen"
        )
        inv = {v: k for k, v in tokenizer.vocab.items()}
        return [inv[int(t)] for t in ret["target"] if t != -100]

    def test_trains_assistant_turns_with_bare_role_token(self):
        tokens = self.trained_tokens(ChatMLTokenizer(spm_role=False))

        self.assertEqual(tokens[:4], ["A", "cat", ".", "<|im_end|>"])
        self.assertIn("Black", tokens)
        self.assertNotIn("What", tokens)
        self.assertNotIn("\n", tokens)

    def test_trains_assistant_turns_with_sentencepiece_role_token(self):
        tokens = self.trained_tokens(ChatMLTokenizer(spm_role=True))

        self.assertEqual(tokens[:4], ["A", "cat", ".", "<|im_end|>"])
        self.assertIn("Black", tokens)
        self.assertNotIn("What", tokens)
        self.assertNotIn("\n", tokens)

    def test_rejects_unknown_llm_type(self):
        with self.assertRaises(ValueError):
            self.dataset.conversation_to_ids(
                self.conversation, MiniCPMTokenizer(), llm_type="llama"
            )


if __name__ == "__main__":
    unittest.main()
