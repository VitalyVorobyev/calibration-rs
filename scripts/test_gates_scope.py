#!/usr/bin/env python3
"""Test `gates_scope.sh` on a small repository, with a stand-in for `gh`.

Each test plays pushes to main and the results of their workflow runs, then
asks the script whether the next run needs the gates. Needs `git` and `jq`.

Usage:
    python3 scripts/test_gates_scope.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().with_name("gates_scope.sh")
WORKFLOWS = SCRIPT.parent.parent / ".github/workflows"
LIBRARY = "crates/vision-geometry/src/lib.rs"
DOCS = "docs/BACKLOG.md"
GATES = "Long uncertainty gates"
DECIDE, NOT_NEEDED = "Decide on the uncertainty gates", "No gates needed"

# Answers the two requests of the script from $RUNS. With $API_DOWN, requests
# that contain it fail as `gh api` does: error body on stdout, exit code 1.
FAKE_GH = '''#!/usr/bin/env python3
import json, os, re, sys
from urllib.parse import parse_qs, urlparse
command, request = sys.argv[1:]
assert command == "api"
if os.environ.get("API_DOWN", "none") in request:
    print('{"message": "Server Error", "status": "502"}')
    sys.exit(1)
runs = json.loads(os.environ["RUNS"])
url = urlparse(request)
query = {k: v[0] for k, v in parse_qs(url.query).items()}
limit = int(query.pop("per_page"))
if m := re.fullmatch(r"repos/owner/repo/actions/workflows/([\\w-]+\\.yml)/runs", url.path):
    assert query == {"branch": "main", "event": "push"}
    query["workflow"] = m[1]
    found = [r for r in reversed(runs) if query.items() <= r.items()]
    print(json.dumps({"workflow_runs": found[:limit]}))
else:
    m = re.fullmatch(r"repos/owner/repo/actions/runs/([0-9]+)/jobs", url.path)
    print(json.dumps({"jobs": runs[int(m[1])]["jobs"][:limit]}))
'''


def job(name: str, conclusion: str | None, *steps: str) -> dict:
    done = [{"name": s, "conclusion": "success"} for s in ("Checkout", *steps)]
    return {"name": name, "conclusion": conclusion, "steps": done}


def tested(gates: str = GATES, **shards: str | None) -> list[dict]:
    """The jobs of a run whose three gate shards ran; `_2="failure"` changes one."""
    return [job("Scope", "success", DECIDE)] + [
        job(f"{gates} ({k}/3)", shards.get(f"_{k}", "success")) for k in (1, 2, 3)
    ]


def skipped(gates: str = GATES) -> list[dict]:
    """The jobs of a run that needed no gates. GitHub does not expand a skipped matrix."""
    return [
        job("Scope", "success", DECIDE, NOT_NEEDED),
        job(gates + " (${{ matrix.shard }}/3)", "skipped"),
    ]


class GatesScope(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.origin = Path(tmp.name, "origin")
        self.clone = Path(tmp.name, "clone")
        self.bin = Path(tmp.name, "bin")
        self.bin.mkdir()
        gh = self.bin / "gh"
        gh.write_text(FAKE_GH)
        gh.chmod(0o755)
        self.origin.mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@example.invalid")
        # As on GitHub: any commit can be fetched, not only the tip.
        self.git("config", "uploadpack.allowAnySHA1InWant", "true")
        self.runs: list[dict] = []

    def git(self, *args: str) -> str:
        run = subprocess.run(
            ["git", *args], cwd=self.origin, check=True, capture_output=True, text=True
        )
        return run.stdout.strip()

    def push(self, *paths: str) -> str:
        """Commit a change to each path on main."""
        for path in paths:
            file = self.origin / path
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("a") as f:
                f.write("a line\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "change")
        return self.git("rev-parse", "HEAD")

    def ran(self, sha: str, jobs: list[dict], **other: str) -> None:
        """Record a run on `sha`: by default a push run of Full CI on main."""
        run = {"workflow": "ci-full.yml", "branch": "main", "event": "push"}
        self.runs.append(run | {"id": len(self.runs), "head_sha": sha, "jobs": jobs} | other)

    def gates_run(self, **env: str) -> bool:
        """The script's answer for the tip of main, in a shallow checkout as in CI."""
        subprocess.run(["rm", "-rf", self.clone], check=True)
        subprocess.run(
            ["git", "clone", "-q", "--depth=1", f"file://{self.origin}", self.clone], check=True
        )
        output = self.clone.parent / "output"
        output.write_text("")
        subprocess.run(
            [SCRIPT],
            cwd=self.clone,
            check=True,
            capture_output=True,
            env={
                "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
                "GITHUB_OUTPUT": str(output),
                "GITHUB_REPOSITORY": "owner/repo",
                "RUNS": json.dumps(self.runs),
                "WORKFLOW": "ci-full.yml",
                "GATES": GATES,
            }
            | env,
        )
        return {"run=true\n": True, "run=false\n": False}[output.read_text()]

    def test_a_library_change_whose_run_was_replaced_is_tested_by_the_next_push(self) -> None:
        self.ran(self.push(LIBRARY), tested())
        self.ran(self.push(LIBRARY), [])  # a run cancelled while it waited has no jobs
        self.push(DOCS)
        self.assertTrue(self.gates_run())

    def test_a_failure_is_not_hidden_by_documentation_pushes(self) -> None:
        self.ran(self.push(LIBRARY), tested())
        self.ran(self.push(LIBRARY), tested(_2="failure"))
        for _ in range(2):
            sha = self.push(DOCS)
            self.assertTrue(self.gates_run())
            self.ran(sha, tested(_2="failure"))

    def test_a_missing_macos_runner_does_not_matter(self) -> None:
        self.ran(self.push(LIBRARY), [job("build (macos-latest)", "cancelled"), *tested()])
        self.push(DOCS)
        self.assertFalse(self.gates_run())

    def test_every_shard_must_have_passed(self) -> None:
        sha = self.push(LIBRARY)
        self.push(DOCS)
        for conclusion in ("failure", "cancelled", "timed_out", "skipped", None):
            self.runs = []
            self.ran(sha, tested(_3=conclusion))
            self.assertTrue(self.gates_run(), conclusion)
        for missing in (1, 3):
            self.runs = []
            jobs = tested()
            del jobs[missing]
            self.ran(sha, jobs)
            self.assertTrue(self.gates_run(), f"shard {missing} missing")
        self.runs = []
        self.ran(sha, tested()[:1])
        self.assertTrue(self.gates_run(), "no shard at all")

    def test_a_chain_of_documentation_pushes_skips_the_gates(self) -> None:
        self.ran(self.push(LIBRARY), tested())
        for _ in range(2):
            bindings = [f"crates/vision-calibration-{b}/src/lib.rs" for b in ("py", "wasm")]
            sha = self.push(DOCS, *bindings, "apps/studio/a.ts")
            self.assertFalse(self.gates_run())
            self.ran(sha, skipped())
        self.push(LIBRARY)
        self.assertTrue(self.gates_run())

    def test_skipped_gates_count_only_as_a_decision(self) -> None:
        sha = self.push(LIBRARY)
        self.push(DOCS)
        jobs = skipped()
        jobs[0]["steps"].pop()  # skipped for another reason, such as a cancelled run
        self.ran(sha, jobs)
        self.assertTrue(self.gates_run())
        jobs = skipped()
        jobs[0]["conclusion"] = "failure"
        self.ran(sha, jobs)
        self.assertTrue(self.gates_run())

    def test_a_run_from_before_the_scope_job_does_not_count(self) -> None:
        # There the gate jobs decided for themselves and were green without testing.
        old = [
            job(f"{GATES} ({k}/3)", "success", "Does the change reach the gates")
            for k in (1, 2, 3)
        ]
        self.ran(self.push(LIBRARY), old)
        self.push(DOCS)
        self.assertTrue(self.gates_run())
        self.ran(self.git("rev-parse", "HEAD"), [job("Changed paths", "success"), *old])
        self.assertTrue(self.gates_run())

    def test_a_renamed_gate_job_does_not_count(self) -> None:
        self.ran(self.push(LIBRARY), tested(gates="Monte-Carlo gates"))
        self.ran(self.push(DOCS), skipped(gates="Monte-Carlo gates"))
        self.push(DOCS)
        self.assertTrue(self.gates_run())

    def test_a_file_moved_out_of_a_crate_runs_the_gates(self) -> None:
        self.ran(self.push(LIBRARY), tested())
        self.git("mv", LIBRARY, "apps.rs")
        self.git("commit", "-q", "-m", "move")
        self.assertTrue(self.gates_run())

    def test_only_a_push_run_of_the_same_workflow_on_main_counts(self) -> None:
        self.ran(self.push(LIBRARY), tested())
        sha = self.push(LIBRARY)
        self.ran(sha, tested(), workflow="ci.yml")
        self.ran(sha, tested(), event="workflow_dispatch")
        self.ran(sha, tested(), branch="other")
        self.push(DOCS)
        self.assertTrue(self.gates_run())
        self.assertFalse(self.gates_run(WORKFLOW="ci.yml"))

    def test_the_gates_run_without_a_base(self) -> None:
        sha = self.push(LIBRARY)
        self.assertTrue(self.gates_run(), "no run")
        self.ran("f" * 40, tested())
        self.assertTrue(self.gates_run(), "a commit that is gone")
        self.ran(sha, tested())
        self.assertFalse(self.gates_run())
        self.assertTrue(self.gates_run(API_DOWN="/workflows/"), "the runs cannot be read")
        self.assertTrue(self.gates_run(API_DOWN="/jobs"), "the jobs cannot be read")
        self.assertTrue(self.gates_run(WORKFLOW=""), "a manual run")

    def test_only_the_last_20_runs_are_read(self) -> None:
        self.ran(self.push(LIBRARY), tested())
        sha = self.push(DOCS)
        for _ in range(19):
            self.ran(sha, [])
        self.assertFalse(self.gates_run())
        self.ran(sha, [])
        self.assertTrue(self.gates_run())

    def test_a_pull_request_is_compared_with_its_base(self) -> None:
        base = self.push(LIBRARY)
        self.push(DOCS)
        self.assertFalse(self.gates_run(BASE=base))
        self.push(LIBRARY)
        self.assertTrue(self.gates_run(BASE=base))

    def test_the_workflows_use_the_names_the_script_looks_for(self) -> None:
        """Otherwise no run ever counts, and every push runs all gates."""
        for name in ("ci.yml", "ci-full.yml"):
            text = (WORKFLOWS / name).read_text()
            gates = re.search(r"^ +GATES: (.+)$", text, re.M)[1]
            self.assertIn(f"    name: {gates} (${{{{ matrix.shard }}}}/", text)
            for step in (DECIDE, NOT_NEEDED):
                self.assertEqual(text.count(f"      - name: {step}\n"), 1, f"{name}: {step}")
                self.assertIn(f'"{step}"', SCRIPT.read_text())


if __name__ == "__main__":
    unittest.main()
