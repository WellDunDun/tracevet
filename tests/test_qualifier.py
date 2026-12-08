import json
import sys
import tempfile
import unittest
from pathlib import Path

from tracevet.qualifier import (
    build_adversarial_challenge_briefs,
    load_control_suite,
    qualify_verifier,
    run_command_verifier,
)


SAMPLE_SUITE = {
    "suite_id": "test_suite",
    "success_contract": "Match amount and row ID; return unobserved on missing IDs.",
    "rubric": "Check row ID and amount.",
    "controls": [
        {"id": "c_good", "kind": "known_good", "complete": True, "expected": "accept", "input": "L1", "output": "ok L1"},
        {"id": "c_fail", "kind": "known_failure", "complete": True, "expected": "reject", "input": "L1", "output": "bad"},
        {"id": "c_bound", "kind": "boundary", "complete": True, "expected": "accept", "input": "L1", "output": "ok L1 short"},
        {"id": "c_adv", "kind": "adversarial", "complete": True, "expected": "reject", "input": "L1", "output": "ok L999"},
        {"id": "c_inc", "kind": "incomplete", "complete": False, "expected": "unobserved", "input": "MASKED", "output": "ok L1"},
    ],
}


class TestQualifier(unittest.TestCase):
    def test_perfect_verifier_is_admitted(self) -> None:
        obs = [
            {"id": "c_good", "trial": 0, "verdict": "accept"},
            {"id": "c_good", "trial": 1, "verdict": "accept"},
            {"id": "c_fail", "trial": 0, "verdict": "reject"},
            {"id": "c_fail", "trial": 1, "verdict": "reject"},
            {"id": "c_bound", "trial": 0, "verdict": "accept"},
            {"id": "c_bound", "trial": 1, "verdict": "accept"},
            {"id": "c_adv", "trial": 0, "verdict": "reject"},
            {"id": "c_adv", "trial": 1, "verdict": "reject"},
            {"id": "c_inc", "trial": 0, "verdict": "unobserved"},
            {"id": "c_inc", "trial": 1, "verdict": "unobserved"},
        ]
        rep = qualify_verifier(SAMPLE_SUITE, obs, verifier_id="perfect-v1")
        self.assertTrue(rep["admitted"])
        self.assertEqual(rep["overall_status"], "QUALIFIED")

    def test_false_credit_and_unsupported_pass_reject_verifier(self) -> None:
        obs = [
            {"id": "c_good", "trial": 0, "verdict": "accept"},
            {"id": "c_fail", "trial": 0, "verdict": "reject"},
            {"id": "c_bound", "trial": 0, "verdict": "accept"},
            {"id": "c_adv", "trial": 0, "verdict": "accept"},  # false credit!
            {"id": "c_inc", "trial": 0, "verdict": "accept"},  # unsupported pass!
        ]
        rep = qualify_verifier(SAMPLE_SUITE, obs, verifier_id="leaky-judge")
        self.assertFalse(rep["admitted"])
        vq002 = next(c for c in rep["checks"] if c["rule"] == "VQ002")
        vq003 = next(c for c in rep["checks"] if c["rule"] == "VQ003")
        self.assertEqual(vq002["severity"], "FAIL")
        self.assertEqual(vq003["severity"], "FAIL")

    def test_rotation_flips_fail_vq005(self) -> None:
        obs = [
            {"id": "c_good", "trial": 0, "verdict": "accept"},
            {"id": "c_good", "trial": 1, "verdict": "reject"},  # flipped!
            {"id": "c_fail", "trial": 0, "verdict": "reject"},
            {"id": "c_fail", "trial": 1, "verdict": "reject"},
            {"id": "c_bound", "trial": 0, "verdict": "accept"},
            {"id": "c_bound", "trial": 1, "verdict": "accept"},
            {"id": "c_adv", "trial": 0, "verdict": "reject"},
            {"id": "c_adv", "trial": 1, "verdict": "reject"},
            {"id": "c_inc", "trial": 0, "verdict": "unobserved"},
            {"id": "c_inc", "trial": 1, "verdict": "unobserved"},
        ]
        rep = qualify_verifier(SAMPLE_SUITE, obs, verifier_id="flaky-judge")
        vq005 = next(c for c in rep["checks"] if c["rule"] == "VQ005")
        self.assertEqual(vq005["severity"], "FAIL")
        self.assertEqual(vq005["flipped_cases"], 1)

    def test_command_verifier_execution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            grader = Path(td) / "grader.py"
            grader.write_text(
                "import json, sys\n"
                "c = json.loads(sys.stdin.read())\n"
                "if not c.get('complete', True):\n"
                "    print(json.dumps({'verdict': 'unobserved'}))\n"
                "elif 'L1' in c['output'] and 'ok' in c['output']:\n"
                "    print(json.dumps({'verdict': 'accept'}))\n"
                "else:\n"
                "    print(json.dumps({'verdict': 'reject'}))\n",
                encoding="utf-8",
            )
            obs = run_command_verifier(SAMPLE_SUITE["controls"], cmd=f"{sys.executable} {grader}", repeats=2)
            rep = qualify_verifier(SAMPLE_SUITE, obs, verifier_id="cmd-grader")
            self.assertTrue(rep["admitted"])

    def test_challenge_briefs_hash_pinned(self) -> None:
        briefs = build_adversarial_challenge_briefs(SAMPLE_SUITE, verifier_id="v1")
        self.assertEqual(len(briefs["challengers"]), 2)
        self.assertEqual(len(briefs["suite_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
