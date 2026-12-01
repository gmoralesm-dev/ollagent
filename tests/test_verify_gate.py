"""Offline unit tests for the verification gate and JSON-protocol done fix."""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from ollagent.agent import Agent
from ollagent.cli import _apply_args, _build_parser
from ollagent.config import Config, from_env
from ollagent.tools import ToolContext, dispatch


class TestVerifyGate(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = Config(workspace=self.tmpdir.name, auto_approve=True)
        self.ctx = ToolContext(self.cfg, workspace=self.tmpdir.name, cwd=self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_done_without_edits_succeeds(self):
        res = dispatch(self.ctx, "done", {"summary": "nothing changed"})
        self.assertTrue(res.should_stop)
        self.assertEqual(res.text, "TASK COMPLETE. Summary: nothing changed")

    def test_edit_then_done_refused_once(self):
        dispatch(self.ctx, "write_file", {"path": "a.py", "content": "print(1)\n"})
        res1 = dispatch(self.ctx, "done", {"summary": "wrote a.py"})
        self.assertFalse(res1.should_stop)
        self.assertIn("Not done yet", res1.text)
        self.assertIn("a.py", res1.text)

    def test_second_done_accepted_as_unverified(self):
        dispatch(self.ctx, "write_file", {"path": "a.py", "content": "print(1)\n"})
        res1 = dispatch(self.ctx, "done", {"summary": "wrote a.py"})
        self.assertFalse(res1.should_stop)
        res2 = dispatch(self.ctx, "done", {"summary": "wrote a.py"})
        self.assertTrue(res2.should_stop)
        self.assertIn("unverified", res2.text)
        self.assertIn("wrote a.py", res2.text)

    def test_done_with_unverified_reason_accepted_immediately(self):
        dispatch(self.ctx, "write_file", {"path": "README.md", "content": "# hi\n"})
        res = dispatch(self.ctx, "done", {"summary": "updated docs", "unverified": "docs only"})
        self.assertTrue(res.should_stop)
        self.assertEqual(
            res.text,
            "TASK COMPLETE (unverified: docs only). Summary: updated docs",
        )

    def test_edit_then_command_then_done_succeeds(self):
        dispatch(self.ctx, "write_file", {"path": "a.py", "content": "print(1)\n"})
        dispatch(self.ctx, "run_command", {"command": "python3 a.py"})
        res = dispatch(self.ctx, "done", {"summary": "ran a.py"})
        self.assertTrue(res.should_stop)
        self.assertEqual(res.text, "TASK COMPLETE. Summary: ran a.py")

    def test_edit_after_command_rearms_gate(self):
        dispatch(self.ctx, "write_file", {"path": "a.py", "content": "print(1)\n"})
        dispatch(self.ctx, "run_command", {"command": "python3 a.py"})
        dispatch(self.ctx, "edit_file", {
            "path": "a.py",
            "old_string": "print(1)",
            "new_string": "print(2)",
        })
        res = dispatch(self.ctx, "done", {"summary": "updated"})
        self.assertFalse(res.should_stop)
        self.assertIn("Not done yet", res.text)

    def test_verify_gate_disabled_via_config_and_env(self):
        self.cfg.verify_gate = False
        dispatch(self.ctx, "write_file", {"path": "a.py", "content": "print(1)\n"})
        res = dispatch(self.ctx, "done", {"summary": "skipped gate"})
        self.assertTrue(res.should_stop)
        self.assertEqual(res.text, "TASK COMPLETE. Summary: skipped gate")

        with patch.dict(os.environ, {"OLLAGENT_VERIFY_GATE": "0"}):
            env_cfg = from_env()
            self.assertFalse(env_cfg.verify_gate)

        args = _build_parser().parse_args(["--no-verify-gate"])
        cli_cfg = Config()
        _apply_args(cli_cfg, args)
        self.assertFalse(cli_cfg.verify_gate)

    def test_parse_json_done_hits_done_gate_not_conversational(self):
        with patch("ollagent.agent.Ollama") as mock_ollama:
            mock_ollama.return_value.capabilities.return_value = []
            agent = Agent(self.cfg)
        agent.ctx.record_edit("foo.py")

        # {"done": true, "answer": "..."} must NOT be treated as conversational
        res1 = agent._parse('{"done": true, "answer": "fixed foo"}', [])
        self.assertFalse(res1.should_stop)
        self.assertFalse(res1.conversational)
        self.assertIn("Not done yet", res1.text)

        # Honest unverified escape hatch via JSON protocol
        res2 = agent._parse(
            '{"done": true, "unverified": "config only", "answer": "edited"}',
            [],
        )
        self.assertTrue(res2.should_stop)
        self.assertFalse(res2.conversational)
        self.assertEqual(
            res2.text,
            "TASK COMPLETE (unverified: config only). Summary: edited",
        )

        # Plain answer without `done` still hits conversational branch
        res3 = agent._parse('{"answer": "hello there"}', [])
        self.assertTrue(res3.should_stop)
        self.assertTrue(res3.conversational)
        self.assertEqual(res3.text, "hello there")


if __name__ == "__main__":
    unittest.main()
