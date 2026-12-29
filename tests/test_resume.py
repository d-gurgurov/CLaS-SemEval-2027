import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import run_baseline as baseline


class ResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for src in baseline.L.HIGH:
            (self.root / f"{src}.txt").write_text("first\nsecond\n", encoding="utf-8")
        self.path = self.root / "model/t1/english/ar_to_de.json"
        self.llm = Mock()

    def run_cli(self, *args):
        argv = ["run_baseline.py", "--questions-dir", str(self.root), "--out", str(self.root),
                "--model", "org/model", *args]
        modules = {"torch": Mock(), "vllm": Mock(LLM=self.llm)}
        modules["torch"].cuda.device_count.return_value = 0
        self.llm.reset_mock()
        with patch.object(sys, "argv", argv), patch.dict(sys.modules, modules), \
                patch.object(baseline, "generate", side_effect=lambda m, p, s: ["OK"] * len(p)) as gen, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(baseline.main(), 0)
        return gen.call_count

    def assert_rejected(self, *args):
        original = self.path.read_bytes()
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exc:
            self.run_cli(*args)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--out", err.getvalue())
        self.llm.assert_not_called()
        self.assertEqual(self.path.read_bytes(), original)

    def test_matching_full_and_partial_runs(self):
        self.assertEqual(self.run_cli(), 90)
        self.assertNotIn("max_tokens", json.loads(self.path.read_text()))
        self.assertEqual(self.run_cli(), 0)
        self.llm.assert_not_called()
        self.path.unlink()
        self.assertEqual(self.run_cli(), 1)

    def test_short_run_cannot_be_reused_for_full_run(self):
        self.run_cli("-k", "1")
        self.assert_rejected()
        self.assertEqual(self.run_cli("-k", "1"), 0)

    def test_later_conflict_prevents_partial_writes(self):
        self.run_cli()
        self.path.unlink()
        (self.root / "zh.txt").write_text("second\nfirst\n", encoding="utf-8")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli()
        self.llm.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_incompatible_model_or_token_budget(self):
        self.run_cli()
        self.assert_rejected("--model", "another/model")
        self.assert_rejected("--max-tokens", "64")
        self.assertEqual(self.run_cli("--out", str(self.root / "short"), "--max-tokens", "64"), 90)
        self.assertEqual(self.run_cli("--out", str(self.root / "short"), "--max-tokens", "64"), 0)

    def test_corrupt_or_incomplete_file_is_preserved(self):
        self.run_cli()
        data = json.loads(self.path.read_text())
        del data["results"][0]["output"]
        self.path.write_text(json.dumps(data))
        self.assert_rejected()
        self.path.write_text("{")
        self.assert_rejected()

    def test_file_created_after_checks_is_preserved(self):
        def competing_writer(**kwargs):
            self.path.parent.mkdir(parents=True)
            self.path.write_text("other run")

        self.llm.side_effect = competing_writer
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli()
        self.assertEqual(self.path.read_text(), "other run")
