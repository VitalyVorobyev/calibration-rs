#!/usr/bin/env python3
"""Test `checked_tree.sh` on a small repository, with a stand-in for `gh`.

Each test starts from the case where a push may skip its jobs, changes one
thing, and expects every job to run. Needs `git` and `jq`.

Usage:
    python3 scripts/test_checked_tree.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().with_name("checked_tree.sh")
CI = SCRIPT.parent.parent / ".github/workflows/ci.yml"
SKIP = "A pull request checked this tree"

# Answers a request from $ANSWERS: the first key that the request contains. An
# answer of null fails as `gh api` does: error body on stdout, exit code 1.
FAKE_GH = """#!/usr/bin/env python3
import json, os, sys
command, request = sys.argv[1:]
assert command == "api" and request.startswith("repos/owner/repo/actions/")
answer = next(a for key, a in json.loads(os.environ["ANSWERS"]).items() if key in request)
print(json.dumps(answer or {"message": "Server Error", "status": "502"}))
sys.exit(answer is None)
"""


def jobs(skip: str, conclusion: str = "success") -> dict:
    """The jobs of a push run whose step SKIP ended with `skip`."""
    steps = [{"name": "Checkout", "conclusion": "success"}, {"name": SKIP, "conclusion": skip}]
    return {"jobs": [{"name": "Changed paths", "conclusion": conclusion, "steps": steps}]}


class CheckedTree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.origin, self.clone, self.bin = (Path(tmp.name, d) for d in ("origin", "clone", "bin"))
        self.origin.mkdir()
        self.bin.mkdir()
        gh = self.bin / "gh"
        gh.write_text(FAKE_GH)
        gh.chmod(0o755)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@example.invalid")
        # As on GitHub: any commit can be fetched, not only the tip.
        self.git("config", "uploadpack.allowAnySHA1InWant", "true")
        full = self.commit("Cargo.lock")
        self.commit("src/lib.rs")
        self.source = {"id": 7, "repository_id": 1, "head_repository_id": 1}
        self.artifact = {"expired": False, "workflow_run": self.source}
        self.run_7 = {
            "event": "pull_request",
            "path": ".github/workflows/ci.yml",
            "conclusion": "success",
            "html_url": "https://example.invalid/7",
        }
        # The push before this one skipped its jobs, the one before that ran them.
        self.answers = {
            "workflows/ci.yml/runs?": {
                "workflow_runs": [{"id": 6, "head_sha": "0" * 40}, {"id": 5, "head_sha": full}]
            },
            "runs/6/jobs?": jobs("success"),
            "runs/5/jobs?": jobs("skipped"),
            "runs/7": self.run_7,
        }
        self.name_artifact()

    def git(self, *args: str) -> str:
        run = subprocess.run(
            ["git", *args], cwd=self.origin, check=True, capture_output=True, text=True
        )
        return run.stdout.strip()

    def commit(self, path: str) -> str:
        file = self.origin / path
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("a") as f:
            f.write("a line\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "change")
        return self.git("rev-parse", "HEAD")

    def name_artifact(self) -> None:
        """A pull request has checked the tree of the tip, and no other."""
        tree = self.git("rev-parse", "HEAD^{tree}")
        self.answers = {k: a for k, a in self.answers.items() if "artifacts" not in k}
        self.answers[f"artifacts?name=checked-tree-{tree}&"] = {"artifacts": [self.artifact]}
        self.answers["artifacts?"] = {"artifacts": []}

    def checked(self) -> bool:
        """The script's answer for the tip of main, in a shallow checkout as in CI."""
        subprocess.run(["rm", "-rf", self.clone], check=True)
        subprocess.run(
            ["git", "clone", "-q", "--depth=1", f"file://{self.origin}", self.clone], check=True
        )
        output = self.clone.parent / "output"
        output.write_text("")
        env = {
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_OUTPUT": str(output),
            "GITHUB_REPOSITORY": "owner/repo",
            "ANSWERS": json.dumps(self.answers),
        }
        subprocess.run([SCRIPT], cwd=self.clone, check=True, capture_output=True, env=env)
        return {"checked=true\n": True, "checked=false\n": False}[output.read_text()]

    def test_the_same_tree_is_not_checked_again(self) -> None:
        self.assertTrue(self.checked())

    def test_another_tree_is_checked(self) -> None:
        self.commit("src/lib.rs")
        self.assertFalse(self.checked())

    def test_only_a_successful_pull_request_run_of_ci_counts(self) -> None:
        for key, values in {
            "conclusion": ["failure", "cancelled", None],
            "event": ["push", "workflow_dispatch"],
            "path": [".github/workflows/ci-full.yml"],
        }.items():
            for value in values:
                self.answers["runs/7"] = self.run_7 | {key: value}
                self.assertFalse(self.checked(), f"{key}: {value}")

    def test_a_run_from_a_fork_or_an_expired_one_does_not_count(self) -> None:
        for head in (2, None):
            self.source["head_repository_id"] = head
            self.assertFalse(self.checked())
        self.source["head_repository_id"] = 1
        self.assertTrue(self.checked())
        self.artifact["expired"] = True
        self.assertFalse(self.checked())

    def test_a_failed_request_runs_every_job(self) -> None:
        for request in list(self.answers):
            if request != "artifacts?":  # not asked for: the tree has its own answer
                answer, self.answers[request] = self.answers[request], None
                self.assertFalse(self.checked(), request)
                self.answers[request] = answer
        self.assertTrue(self.checked())

    def test_a_push_that_changes_a_cache_key_runs_every_job(self) -> None:
        for path in (
            "Cargo.lock",
            "crates/a/Cargo.toml",
            "apps/studio/bun.lock",
            ".cargo/config.toml",
            "regression/fetch/a.sha256",
            ".github/workflows/ci.yml",
            ".github/actions/rust-cache/action.yml",
        ):
            self.git("checkout", "-q", "-B", "main", "main")
            self.commit(path)
            self.name_artifact()
            self.assertFalse(self.checked(), path)
            self.git("reset", "-q", "--hard", "HEAD^")
            self.name_artifact()
        self.assertTrue(self.checked())

    def test_the_caches_need_a_recent_run_of_every_job(self) -> None:
        for other in (jobs("success"), jobs("skipped", "failure"), {"jobs": []}):
            self.answers["runs/5/jobs?"] = other
            self.assertFalse(self.checked(), other)
        self.answers["workflows/ci.yml/runs?"] = {"workflow_runs": []}
        self.assertFalse(self.checked())

    def test_the_names_match_the_workflow(self) -> None:
        workflow, script = CI.read_text(), SCRIPT.read_text()
        for name in ("Changed paths", SKIP):
            self.assertEqual(workflow.count(f"name: {name}\n"), 1, name)
            self.assertIn(f'"{name}"', script)
        self.assertIn("name: checked-tree-${{ steps.tree.outputs.tree }}\n", workflow)


class RequiredCheck(unittest.TestCase):
    def test_it_needs_every_other_job_of_ci(self) -> None:
        jobs = CI.read_text().split("\njobs:\n", 1)[1]
        ids = re.findall(r"^  ([\w-]+):\s*$", jobs, re.M)
        last = jobs.split("\n  passed:\n", 1)[1]
        self.assertEqual(ids[-1], "passed")
        self.assertIn("    name: CI passed\n", last)
        self.assertIn("    if: always()\n", last)
        needs = re.search(r"^    needs:\n((?:      - [\w-]+\n)+)", last, re.M)
        self.assertEqual(re.findall(r"- ([\w-]+)", needs[1]), ids[:-1])


if __name__ == "__main__":
    unittest.main()
