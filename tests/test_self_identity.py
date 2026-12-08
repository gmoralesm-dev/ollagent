"""Offline unit tests for SELF.md head+tail prompt budgeting and section rewrite."""
from __future__ import annotations

import os
import tempfile
import unittest

from ollagent.config import Config
from ollagent.self_identity import SelfIdentity
from ollagent.tools import ToolContext, ToolError, dispatch


class TestPromptBlockBudget(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmpdir.name, "SELF.md")
        self.si = SelfIdentity(path=self.path)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_short_content_is_not_truncated(self):
        self.si.rewrite_section("Who I Am", "- I am a test agent.")
        block = self.si.get_prompt_block(max_chars=1500)
        self.assertIn("- I am a test agent.", block)
        self.assertNotIn("omitted for context budget", block)

    def test_newest_note_survives_truncation(self):
        filler = "\n".join(f"- filler line {i}" for i in range(400))
        self.si.rewrite_section("My Notes & Learnings", filler + "\n- newest lesson")
        block = self.si.get_prompt_block(max_chars=1500)
        self.assertIn("omitted for context budget", block)
        self.assertIn("- newest lesson", block)
        self.assertLess(len(block), 1500 + 200)

    def test_head_identity_survives_truncation(self):
        filler = "\n".join(f"- filler line {i}" for i in range(400))
        self.si.rewrite_section("My Notes & Learnings", filler)
        block = self.si.get_prompt_block(max_chars=1500)
        self.assertIn("# SELF", block)
        self.assertIn("## Who I Am", block)

    def test_truncation_keeps_whole_lines(self):
        filler = "\n".join(f"- line-{i:03d}" for i in range(400))
        self.si.rewrite_section("My Notes & Learnings", filler)
        block = self.si.get_prompt_block(max_chars=1500)
        body = block.split("\n", 1)[1].rsplit("\n", 1)[0]
        self.assertNotIn("- line-1\n- line-2", body)  # sanity on filler shape
        for line in body.splitlines():
            if line.startswith("- line-"):
                self.assertRegex(line, r"^- line-\d{3}$")


class TestRewriteSection(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmpdir.name, "SELF.md")
        self.si = SelfIdentity(path=self.path)
        self.si.rewrite_section("Who I Am", "- old identity")
        self.si.rewrite_section("Notes", "- short notes body")
        self.si.rewrite_section("Notes & Learnings", "- learning one")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_rewrite_replaces_only_that_section(self):
        existed = self.si.rewrite_section("Who I Am", "- new identity")
        self.assertTrue(existed)
        content = self.si.get_content()
        self.assertIn("## Who I Am\n- new identity", content)
        self.assertNotIn("- old identity", content)
        self.assertIn("## Notes\n- short notes body", content)
        self.assertIn("## Notes & Learnings\n- learning one", content)

    def test_prefix_heading_does_not_match_longer_heading(self):
        existed = self.si.rewrite_section("Notes", "- replaced notes")
        self.assertTrue(existed)
        content = self.si.get_content()
        self.assertIn("## Notes\n- replaced notes", content)
        self.assertIn("## Notes & Learnings\n- learning one", content)
        self.assertNotIn("& Learnings\n- learning one" * 2, content)

    def test_missing_section_is_created(self):
        existed = self.si.rewrite_section("New Section", "- fresh")
        self.assertFalse(existed)
        content = self.si.get_content()
        self.assertIn("## New Section\n- fresh", content)
        self.assertIn("## Who I Am", content)

    def test_rewrite_writes_to_disk(self):
        self.si.rewrite_section("Notes", "- persisted")
        with open(self.path, "r", encoding="utf-8") as fh:
            self.assertIn("## Notes\n- persisted", fh.read())

    def test_empty_heading_rejected(self):
        with self.assertRaises(ValueError):
            self.si.rewrite_section("   ", "- nothing")


class TestRewriteSelfSectionTool(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = Config(workspace=self.tmpdir.name, auto_approve=True)
        self.ctx = ToolContext(
            self.cfg, workspace=self.tmpdir.name, cwd=self.tmpdir.name
        )
        self.si = SelfIdentity(path=os.path.join(self.tmpdir.name, "SELF.md"))
        self.ctx.self_identity = self.si

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_tool_rewrites_and_reports(self):
        res = dispatch(
            self.ctx,
            "rewrite_self_section",
            {"section": "My Notes & Learnings", "content": "- consolidated"},
        )
        self.assertIn("Rewrote", res.text)
        self.assertFalse(res.should_stop)
        self.assertIn("- consolidated", self.si.get_content())

    def test_tool_creates_missing_section(self):
        res = dispatch(
            self.ctx,
            "rewrite_self_section",
            {"section": "Lessons", "content": "- one"},
        )
        self.assertIn("Created", res.text)
        self.assertIn("## Lessons", self.si.get_content())

    def test_tool_refuses_to_blank_a_section(self):
        with self.assertRaises(ToolError):
            dispatch(
                self.ctx,
                "rewrite_self_section",
                {"section": "Who I Am", "content": "   \n "},
            )
        self.assertIn("## Who I Am", self.si.get_content())

    def test_tool_requires_a_heading(self):
        with self.assertRaises(ToolError):
            dispatch(ctx=self.ctx, name="rewrite_self_section", args={"content": "- x"})

    def test_tool_is_registered(self):
        from ollagent.tools import TOOLS

        self.assertIn("rewrite_self_section", TOOLS)


if __name__ == "__main__":
    unittest.main()