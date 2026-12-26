#!/usr/bin/env python3
"""Test `release_checked.sh` on a small repository, with a stand-in for `gh`.

Each test starts from a commit that may be released and changes one thing.
Needs `git` and `jq`.

Usage:
    python3 scripts/test_release_checked.py
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_checked_tree import FAKE_GH

SCRIPT = Path(__file__).resolve().with_name("release_checked.sh")
WORKFLOWS = SCRIPT.parent.parent / ".github/workflows"

# Workflow file, name, artifact prefix, name of the gate jobs, ids of its push
# run and its pull request run.
CI = ("ci.yml", "CI", "checked-tree-", "Uncertainty gates", 1, 2)
FULL = ("ci-full.yml", "Full CI", "full-checked-tree-", "Long uncertainty gates", 3, 4)


def url(run: int) -> str:
    return f"https://example.invalid/{run}"


class ReleaseChecked(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo, self.bin = (Path(tmp.name, d) for d in ("repo", "bin"))
        self.repo.mkdir()
        self.bin.mkdir()
        gh = self.bin / "gh"
        gh.write_text(FAKE_GH)
        gh.chmod(0o755)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("commit", "-q", "--allow-empty", "-m", "release")
        self.sha = self.git("rev-parse", "HEAD")
        self.tree = self.git("rev-parse", "HEAD^{tree}")

    def git(self, *args: str) -> str:
        run = subprocess.run(
            ["git", *args], cwd=self.repo, check=True, capture_output=True, text=True
        )
        return run.stdout.strip()

    def push(self, workflow: tuple) -> dict:
        """The answers of a workflow that passed on the push of the commit."""
        file, _, _, _, run, _ = workflow
        self.push_run = {
            "head_sha": self.sha,
            "event": "push",
            "path": f".github/workflows/{file}",
            "conclusion": "success",
            "html_url": url(run),
        }
        return {f"workflows/{file}/runs?": {"workflow_runs": [self.push_run]}}

    def pull_request(self, workflow: tuple) -> dict:
        """The answers of a workflow that passed on a pull request only."""
        file, _, prefix, gates, _, run = workflow
        self.source = {"id": run, "repository_id": 1, "head_repository_id": 1}
        self.artifact = {"expired": False, "workflow_run": self.source}
        self.run_of_pr = {
            "event": "pull_request",
            "path": f".github/workflows/{file}",
            "conclusion": "success",
            "html_url": url(run),
        }
        self.gates = [
            {"name": "Changed paths", "conclusion": "success"},
            {"name": f"{gates} (1/2)", "conclusion": "success"},
            {"name": f"{gates} (2/2)", "conclusion": "success"},
        ]
        return {
            f"workflows/{file}/runs?": {"workflow_runs": []},
            f"artifacts?name={prefix}{self.tree}&": {"artifacts": [self.artifact]},
            # Before the run, whose request its own also contains.
            f"runs/{run}/jobs?": {"jobs": self.gates},
            f"runs/{run}": self.run_of_pr,
        }

    def release(self, answers: dict, sha: str | None = None) -> subprocess.CompletedProcess:
        env = {
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_REPOSITORY": "owner/repo",
            "GITHUB_SHA": sha or self.sha,
            # Any other artifact does not exist.
            "ANSWERS": json.dumps(answers | {"artifacts?": {"artifacts": []}}),
        }
        return subprocess.run(
            [SCRIPT], cwd=self.repo, capture_output=True, text=True, env=env
        )

    def assert_accepted(self, answers: dict, *runs: int) -> None:
        done = self.release(answers)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        for run in runs:
            self.assertIn(url(run), done.stdout)

    def assert_refused(self, answers: dict, *names: str, case: object = None) -> None:
        done = self.release(answers)
        self.assertEqual(done.returncode, 1, f"{case}: {done.stdout}{done.stderr}")
        errors = [line for line in done.stdout.splitlines() if line.startswith("::error::")]
        self.assertEqual(len(errors), len(names), f"{case}: {done.stdout}")
        for error, name in zip(errors, names):
            self.assertTrue(error.startswith(f"::error::{name} has not passed"), error)

    def test_push_runs_are_accepted(self) -> None:
        self.assert_accepted(self.push(CI) | self.push(FULL), 1, 3)

    def test_pull_request_runs_of_the_same_files_are_accepted(self) -> None:
        self.assert_accepted(self.pull_request(CI) | self.pull_request(FULL), 2, 4)
        self.assert_accepted(self.push(CI) | self.pull_request(FULL), 1, 4)

    def test_both_workflows_are_needed(self) -> None:
        for workflow, other in ((CI, FULL), (FULL, CI)):
            self.assert_refused(self.push(workflow), other[1])
            self.assert_refused(self.pull_request(workflow), other[1])
        self.assert_refused({}, "CI", "Full CI")

    def test_only_a_successful_push_of_this_commit_counts(self) -> None:
        for key, value in (
            ("head_sha", "0" * 40),
            ("event", "workflow_dispatch"),
            ("conclusion", "failure"),
            ("path", ".github/workflows/audit.yml"),
        ):
            answers = self.push(CI) | self.push(FULL)
            self.push_run[key] = value  # the run of the last workflow, FULL
            self.assert_refused(answers, "Full CI", case=key)

    def test_a_pull_request_run_that_does_not_count(self) -> None:
        for workflow in (CI, FULL):
            other = self.push(FULL if workflow is CI else CI)
            for change in (
                lambda: self.run_of_pr.update(conclusion="failure"),
                lambda: self.run_of_pr.update(conclusion=None),
                lambda: self.run_of_pr.update(event="push"),
                lambda: self.run_of_pr.update(path=".github/workflows/audit.yml"),
                lambda: self.artifact.update(expired=True),
                lambda: self.source.update(head_repository_id=2),
                lambda: self.source.update(head_repository_id=None),
                lambda: self.gates[2].update(conclusion="skipped"),
                lambda: self.gates[2].update(conclusion="failure"),
                lambda: self.gates.__delitem__(slice(1, None)),
                # A skipped matrix job keeps its name unexpanded.
                lambda: self.gates.__setitem__(
                    slice(1, None),
                    [{"name": f"{workflow[3]} (${{{{ matrix.shard }}}}/2)", "conclusion": "skipped"}],
                ),
            ):
                answers = other | self.pull_request(workflow)
                change()
                # The answers hold the changed objects: serialised in `release`.
                self.assert_refused(answers, workflow[1], case=answers)

    def test_another_tree_does_not_count(self) -> None:
        answers = self.pull_request(CI) | self.pull_request(FULL)
        (self.repo / "file").write_text("changed\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "change")
        self.sha = self.git("rev-parse", "HEAD")
        self.assert_refused(answers, "CI", "Full CI")

    def test_the_checkout_must_be_the_tagged_commit(self) -> None:
        done = self.release(self.push(CI) | self.push(FULL), sha="0" * 40)
        self.assertEqual(done.returncode, 1)
        self.assertIn("::error::the checkout is at", done.stdout)

    def test_a_failed_request_refuses(self) -> None:
        for source in (self.push, self.pull_request):
            for workflow, other in ((CI, FULL), (FULL, CI)):
                rest, answers = source(other), source(workflow)
                for request in answers:
                    # With a pull request run, the push lookup finds nothing anyway.
                    if source == self.pull_request and request.startswith("workflows/"):
                        continue
                    failed = rest | answers | {request: None}
                    self.assert_refused(failed, workflow[1], case=request)

    def test_the_names_match_the_workflows(self) -> None:
        script = SCRIPT.read_text()
        for file, name, prefix, gates, _, _ in (CI, FULL):
            workflow = (WORKFLOWS / file).read_text()
            self.assertIn(f"name: {prefix}${{{{ steps.tree.outputs.tree }}}}\n", workflow)
            self.assertEqual(workflow.count(f"name: {gates} (${{{{ matrix.shard }}}}/"), 1)
            self.assertIn(f'{prefix} "{gates}"', script)
            self.assertIn(f"accept {file} ", script)
        self.assertIn("needs: [ platforms, long-gates ]\n", (WORKFLOWS / "ci-full.yml").read_text())


if __name__ == "__main__":
    unittest.main()
