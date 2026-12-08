"""
Unit tests for eval_cpp_cli_client.py. A small Python script stands in for the
llama-omni eval CLI, so no GPU, model or llama.cpp build is needed.

Usage: python -m unittest discover -s evaluation/daily-omni -p 'test_*.py' -v
"""
import os
import stat
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_cpp_cli_client  # noqa: E402
from eval_cpp_cli_client import OmniCliClient  # noqa: E402


# Same JSONL protocol as the real CLI: handles requests one at a time and
# echoes the request id. A prompt starting with "slow" takes 1.5 s.
FAKE_CLI = textwrap.dedent(
    """\
    #!{python}
    import json, sys, time
    print(json.dumps({{"type": "ready"}}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req["type"] == "quit":
            break
        if req["type"] == "ping":
            print(json.dumps({{"type": "pong"}}), flush=True)
            continue
        if req["prompt"].startswith("slow"):
            time.sleep(1.5)
        answer = "answer to " + req["prompt"]
        print(json.dumps({{"type": "result", "id": req["id"], "ok": True,
                          "response": answer}}), flush=True)
    """
)


class OmniCliClientTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

        cli_path = os.path.join(self.tmp.name, "fake-eval-cli")
        with open(cli_path, "w") as f:
            f.write(FAKE_CLI.format(python=sys.executable))
        os.chmod(cli_path, os.stat(cli_path).st_mode | stat.S_IEXEC)
        model_path = os.path.join(self.tmp.name, "model.gguf")
        open(model_path, "w").close()

        p = patch.object(eval_cpp_cli_client, "LLAMA_CLI_BIN", cli_path)
        p.start()
        self.addCleanup(p.stop)

        self.client = OmniCliClient(
            0, model_path=model_path, log_dir=os.path.join(self.tmp.name, "log")
        )
        self.addCleanup(self.client.close)
        self.assertTrue(self.client.wait_ready(timeout=30))

    def infer(self, prompt, qid, timeout=10.0):
        return self.client.infer(["/tmp/f0.jpg"], ["/tmp/a0.wav"], prompt, qid=qid, timeout=timeout)

    def test_basic_round_trip(self):
        self.assertEqual(self.infer("q1", "001-1"), "answer to q1")
        self.assertEqual(self.infer("q2", "001-2"), "answer to q2")

    def test_late_result_of_timed_out_request_is_not_returned_for_next_question(self):
        with self.assertRaises(RuntimeError):
            self.infer("slow q1", "001-1", timeout=0.3)

        # The CLI still finishes "slow q1" and writes its result. The next
        # questions must get their own answers, not the previous one's.
        self.assertEqual(self.infer("q2", "001-2"), "answer to q2")
        self.assertEqual(self.infer("q3", "001-3"), "answer to q3")

    def test_reused_qid_after_timeout_gets_the_new_answer(self):
        with self.assertRaises(RuntimeError):
            self.infer("slow first try", "001-1", timeout=0.3)
        self.assertEqual(self.infer("second try", "001-1"), "answer to second try")


if __name__ == "__main__":
    unittest.main()
