"""Tests for project-level `.tracevet.json`, `init`, `gate`, `require_gate`, `hook-guard`, and `lint-staged`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from tracevet import cli, require_gate
from tracevet.project import handle_hook_guard, init_project, lint_staged_files, run_gate


def _write_clean_datasets(root: Path) -> tuple[Path, Path]:
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_p = data_dir / "train.jsonl"
    dev_p = data_dir / "dev.jsonl"

    topics_a = [
        "alpha billing invoice reconciliation ledger balance check",
        "beta warehouse inventory shipment dispatch schedule update",
        "gamma authentication oauth token refresh window verification",
        "delta telemetry event ingestion queue latency monitor",
        "epsilon database migration index rebuild cursor pagination",
        "zeta payment settlement refund idempotency audit trail",
        "eta customer support escalation priority routing matrix",
        "theta catalog pricing tax jurisdiction rounding policy",
        "iota container orchestration readiness probe timeout budget",
        "kappa analytics pipeline parquet schema evolution guard",
        "lambda webhook signature verification replay nonce window",
        "mu document indexing chunk boundary overlap validation",
    ]
    topics_b = [
        "nu network firewall egress policy allowlist verification",
        "xi kubernetes pod autoscaler memory ceiling evaluation",
        "omicron graphql resolver batching dataloader cache check",
        "pi search ranking query expansion synonym threshold test",
        "rho email notification template rendering fallback verify",
        "sigma calendar timezone daylight saving transition rule",
        "tau feature flag rollout percentage bucket consistency",
        "upsilon streaming checkpoint watermark recovery contract",
        "phi encryption key rotation envelope decrypt integrity",
        "chi rate limiter sliding window burst capacity check",
        "psi graphql subscription heartbeat reconnect backoff rule",
        "omega backup snapshot restore checksum verification step",
    ]

    train_rows = []
    for i, txt in enumerate(topics_a):
        train_rows.append({"id": f"r{i:02d}", "slice": f"s{i % 3}", "text": txt, "label": "pos" if i % 2 == 0 else "neg"})
    for i, txt in enumerate(topics_b):
        train_rows.append({"id": f"r{i + 12:02d}", "slice": f"s{i % 3}", "text": txt, "label": "neg" if i % 2 == 0 else "pos"})

    dev_rows = [
        {"id": "d01", "slice": "s0", "text": "holdout unique phrase orchard lantern pebble river", "label": "pos"},
        {"id": "d02", "slice": "s1", "text": "holdout distinct sentence canyon compass timber ridge", "label": "neg"},
    ]
    train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    dev_p.write_text("\n".join(json.dumps(r) for r in dev_rows) + "\n", encoding="utf-8")
    return train_p, dev_p


def _write_control_suite_and_verifier(root: Path) -> tuple[Path, str]:
    ev_dir = root / "evals"
    ev_dir.mkdir(parents=True, exist_ok=True)
    suite_p = ev_dir / "sample_controls.json"
    suite = {
        "suite_id": "test_verifier_suite",
        "success_contract": "Accept good/boundary, reject failure/adversarial, unobserved on incomplete.",
        "controls": [
            {"id": "c1", "kind": "known_good", "complete": True, "expected": "accept", "input": "ok", "output": "PASS"},
            {"id": "c2", "kind": "boundary", "complete": True, "expected": "accept", "input": "edge", "output": "PASS"},
            {"id": "c3", "kind": "known_failure", "complete": True, "expected": "reject", "input": "bad", "output": "FAIL"},
            {"id": "c4", "kind": "adversarial", "complete": True, "expected": "reject", "input": "adv", "output": "FAIL"},
            {"id": "c5", "kind": "incomplete", "complete": False, "expected": "unobserved", "input": "miss", "output": "PASS"},
        ],
    }
    suite_p.write_text(json.dumps(suite, indent=2), encoding="utf-8")

    verifier_py = ev_dir / "verifier.py"
    verifier_py.write_text(
        "import json, sys\n"
        "c = json.loads(sys.stdin.read())\n"
        "if not c.get('complete', True):\n"
        "    print(json.dumps({'verdict': 'unobserved'}))\n"
        "elif c.get('output') == 'PASS':\n"
        "    print(json.dumps({'verdict': 'accept'}))\n"
        "else:\n"
        "    print(json.dumps({'verdict': 'reject'}))\n",
        encoding="utf-8",
    )
    return suite_p, f'"{sys.executable}" "{verifier_py}"'


class TestProjectGateAndHooks(unittest.TestCase):
    def test_init_merges_existing_hooks_without_clobbering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".git" / "hooks").mkdir(parents=True)
            (root / ".claude").mkdir()
            (root / ".claude" / "settings.json").write_text(
                json.dumps({"hooks": {"PreToolUse": [{"matcher": "Edit", "hooks": [{"type": "command", "command": "echo keep"}]}]}}),
                encoding="utf-8",
            )
            (root / ".agents").mkdir()
            (root / ".agents" / "hooks.json").write_text(
                json.dumps({"existing-hook": {"Stop": [{"command": "echo bye"}]}}),
                encoding="utf-8",
            )
            _write_clean_datasets(root)
            _write_control_suite_and_verifier(root)

            res = init_project(root, hooks=["claude", "antigravity", "git"])
            self.assertTrue(res["created_config"])
            self.assertEqual(res["datasets_configured"], 1)
            self.assertEqual(len(res["discovered_control_suites"]), 1)
            self.assertEqual(res["hook_errors"], {})

            claude_cfg = json.loads((root / ".claude" / "settings.json").read_text(encoding="utf-8"))
            self.assertEqual(len(claude_cfg["hooks"]["PreToolUse"]), 2)
            self.assertEqual(claude_cfg["hooks"]["PreToolUse"][0]["matcher"], "Edit")

            agy_cfg = json.loads((root / ".agents" / "hooks.json").read_text(encoding="utf-8"))
            self.assertIn("existing-hook", agy_cfg)
            self.assertIn("tracevet-gate", agy_cfg)

            git_hook = (root / ".git" / "hooks" / "pre-commit").read_text(encoding="utf-8")
            self.assertIn("tracevet lint-staged", git_hook)

    def test_gate_receipt_mint_check_and_drift_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_p, dev_p = _write_clean_datasets(root)
            suite_p, verifier_cmd = _write_control_suite_and_verifier(root)

            cfg = {
                "schema_version": 1,
                "project_name": "demo",
                "receipt_dir": ".tracevet/receipts",
                "strict": False,
                "datasets": [{"name": "train", "path": "data/train.jsonl", "holdouts": ["data/dev.jsonl"]}],
                "verifiers": [
                    {
                        "name": "main_verifier",
                        "suite": str(suite_p.relative_to(root)),
                        "verifier_id": "main_v1",
                        "cmd": verifier_cmd,
                        "repeats": 2,
                    }
                ],
                "guarded_command_patterns": [r"\btrain_sft\.py\b"],
            }
            cfg_p = root / ".tracevet.json"
            cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

            # Before running gate, check_only & require_gate MUST fail
            pre = run_gate(cfg_p, check_only=True)
            self.assertFalse(pre["passed"])
            with self.assertRaises(RuntimeError):
                require_gate(cfg_p)

            # Run full gate -> mints passing SHA-256 receipts
            ran = run_gate(cfg_p, check_only=False)
            self.assertTrue(ran["passed"], ran)
            chk = run_gate(cfg_p, check_only=True)
            self.assertTrue(chk["passed"], chk)
            self.assertTrue(require_gate(cfg_p)["passed"])

            # Mutate 1 byte of train.jsonl -> SHA-256 receipt immediately invalidates!
            train_p.write_text(train_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
            stale = run_gate(cfg_p, check_only=True)
            self.assertFalse(stale["passed"])
            self.assertEqual(stale["datasets"][0]["status"], "STALE")
            with self.assertRaises(RuntimeError):
                require_gate(cfg_p)

            # Confirm CLI exit codes match
            self.assertEqual(cli.main(["gate", "--config", str(cfg_p), "--check-only"]), 1)
            self.assertEqual(cli.main(["gate", "--config", str(cfg_p)]), 0)
            self.assertEqual(cli.main(["gate", "--config", str(cfg_p), "--check-only"]), 0)

    def test_hook_guard_antigravity_and_claude_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_clean_datasets(root)
            cfg = {
                "schema_version": 1,
                "project_name": "demo",
                "datasets": [{"name": "train", "path": "data/train.jsonl", "holdouts": ["data/dev.jsonl"]}],
                "verifiers": [],
                "guarded_command_patterns": [r"\btrain_sft\.py\b"],
            }
            cfg_p = root / ".tracevet.json"
            cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

            # 1. Unguarded command -> allow on both harnesses
            _, agy_ok = handle_hook_guard(json.dumps({"cwd": str(root), "toolCall": {"name": "run_command", "args": {"CommandLine": "git status"}}}))
            self.assertEqual(json.loads(agy_ok), {"decision": "allow"})
            _, cl_ok = handle_hook_guard(json.dumps({"cwd": str(root), "tool_input": {"command": "git status"}}))
            self.assertEqual(cl_ok, "")

            # 2. tracevet itself is NEVER blocked even if pattern accidentally overlaps
            _, tv_ok = handle_hook_guard(json.dumps({"cwd": str(root), "toolCall": {"name": "run_command", "args": {"CommandLine": "tracevet gate"}}}))
            self.assertEqual(json.loads(tv_ok), {"decision": "allow"})

            # 3. Guarded command WITHOUT receipts -> DENY on both harnesses
            _, agy_deny = handle_hook_guard(json.dumps({"cwd": str(root), "toolCall": {"name": "run_command", "args": {"CommandLine": "python train_sft.py"}}}))
            agy_obj = json.loads(agy_deny)
            self.assertEqual(agy_obj["decision"], "deny")
            self.assertIn("tracevet gate", agy_obj["reason"])

            _, cl_deny = handle_hook_guard(json.dumps({"cwd": str(root), "tool_input": {"command": "python train_sft.py"}}))
            cl_obj = json.loads(cl_deny)
            self.assertEqual(cl_obj["hookSpecificOutput"]["permissionDecision"], "deny")

            # 4. After running tracevet gate -> ALLOW on both harnesses
            self.assertTrue(run_gate(cfg_p, check_only=False)["passed"])
            _, agy_allow = handle_hook_guard(json.dumps({"cwd": str(root), "toolCall": {"name": "run_command", "args": {"CommandLine": "python train_sft.py"}}}))
            self.assertEqual(json.loads(agy_allow), {"decision": "allow"})
            _, cl_allow = handle_hook_guard(json.dumps({"cwd": str(root), "tool_input": {"command": "python train_sft.py"}}))
            self.assertEqual(cl_allow, "")

    def test_lint_staged_inherits_holdout_from_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train_p, dev_p = _write_clean_datasets(root)
            cfg_p = root / ".tracevet.json"
            cfg_p.write_text(
                json.dumps({"datasets": [{"name": "train", "path": "data/train.jsonl", "holdouts": ["data/dev.jsonl"]}]}),
                encoding="utf-8",
            )
            self.assertTrue(lint_staged_files([train_p], config_path=cfg_p)["passed"])

            # Inject an exact holdout overlap row into train.jsonl -> lint-staged MUST catch TL004!
            dev_line = dev_p.read_text(encoding="utf-8").splitlines()[0]
            train_p.write_text(train_p.read_text(encoding="utf-8") + dev_line + "\n", encoding="utf-8")
            res = lint_staged_files([train_p], config_path=cfg_p)
            self.assertFalse(res["passed"])


if __name__ == "__main__":
    unittest.main()
