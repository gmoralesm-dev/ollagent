"""Regression tests for the workspace sandbox: paths outside it must be refused.

Written after finding that check_sandbox() in tools.py computed
os.path.commonpath([...]) and discarded the result, so every file tool read
and wrote anywhere on the machine while reporting sandbox=True.
"""
from __future__ import annotations

import os
import tempfile
import unittest

from ollagent.config import Config
from ollagent.tools import ToolContext, ToolError, dispatch


class TestWorkspaceSandbox(unittest.TestCase):
    def setUp(self):
        self.ws = tempfile.TemporaryDirectory()
        self.outside = tempfile.TemporaryDirectory()
        self.cfg = Config(workspace=self.ws.name, auto_approve=True)
        self.ctx = ToolContext(self.cfg, workspace=self.ws.name, cwd=self.ws.name)

    def tearDown(self):
        self.ws.cleanup()
        self.outside.cleanup()

    def _write(self, directory: str, name: str, text: str) -> str:
        path = os.path.join(directory, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def test_read_absolute_path_outside_workspace_refused(self):
        secret = self._write(self.outside.name, "secret.txt", "nope\n")
        with self.assertRaises(ToolError):
            dispatch(self.ctx, "read_file", {"path": secret})

    def test_read_relative_dotdot_escape_refused(self):
        secret = self._write(self.outside.name, "secret.txt", "nope\n")
        rel = os.path.relpath(secret, self.ws.name)
        with self.assertRaises(ToolError):
            dispatch(self.ctx, "read_file", {"path": rel})

    def test_sibling_directory_with_shared_prefix_refused(self):
        sibling = self.ws.name + "-evil"
        os.makedirs(sibling, exist_ok=True)
        try:
            secret = self._write(sibling, "s.txt", "nope\n")
            with self.assertRaises(ToolError):
                dispatch(self.ctx, "read_file", {"path": secret})
        finally:
            os.remove(os.path.join(sibling, "s.txt"))
            os.rmdir(sibling)

    def test_write_outside_workspace_refused(self):
        target = os.path.join(self.outside.name, "made.txt")
        with self.assertRaises(ToolError):
            dispatch(self.ctx, "write_file", {"path": target, "content": "x\n"})
        self.assertFalse(os.path.exists(target))

    def test_read_inside_workspace_allowed(self):
        self._write(self.ws.name, "ok.txt", "fine\n")
        res = dispatch(self.ctx, "read_file", {"path": "ok.txt"})
        self.assertIn("fine", res.text)

    def test_workspace_root_itself_allowed(self):
        res = dispatch(self.ctx, "list_files", {"path": "."})
        self.assertIsNotNone(res.text)

    def test_sandbox_disabled_allows_outside(self):
        cfg = Config(workspace=self.ws.name, auto_approve=True, sandbox=False)
        ctx = ToolContext(cfg, workspace=self.ws.name, cwd=self.ws.name)
        outside = self._write(self.outside.name, "flat.txt", "visible\n")
        res = dispatch(ctx, "read_file", {"path": outside})
        self.assertIn("visible", res.text)


if __name__ == "__main__":
    unittest.main()
