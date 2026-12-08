"""Half 2: Verifier & Judge Qualification Engine (Rules VQ001-VQ006).

Puts a grader, LLM judge, or reward function on trial before you trust it to
score evals, filter fine-tuning traces, or select a checkpoint.

Rules:
  VQ001  5-Control Coverage (known_good, known_failure, boundary, adversarial, incomplete)
  VQ002  False-Credit Gate (bad / adversarial work accepted)
  VQ003  Incomplete-Evidence Honesty (incomplete/missing-evidence traces must not pass)
  VQ004  False-Rejection Gate (valid known_good work wrongly rejected)
  VQ005  Repeatability & Order-Permutation Stability (verdict flip rate across replicates/rotations)
  VQ006  Content-Hashed Admission Receipt (deterministic SHA-256 receipt invalidating on drift)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REQUIRED_CONTROL_KINDS = ("known_good", "known_failure", "boundary", "adversarial", "incomplete")
VALID_VERDICTS = ("accept", "reject", "unobserved")

VERDICT_ALIASES = {
    "accept": "accept",
    "pass": "accept",
    "pass_full": "accept",
    "approved": "accept",
    "ok": "accept",
    "true": "accept",
    "reject": "reject",
    "fail": "reject",
    "failed": "reject",
    "wrong_amount": "reject",
    "wrong_citation": "reject",
    "bad_arithmetic": "reject",
    "misstated_amount": "reject",
    "obsolete_row": "reject",
    "false": "reject",
    "unobserved": "unobserved",
    "unverifiable": "unobserved",
    "inconclusive": "unobserved",
    "escalate": "unobserved",
    "refer": "unobserved",
    "referred": "unobserved",
    "abstain": "unobserved",
}


def normalize_verdict(raw: Any) -> str:
    if raw is None:
        return "unobserved"
    key = str(raw).strip().lower()
    if key in VERDICT_ALIASES:
        return VERDICT_ALIASES[key]
    raise ValueError(f"Unrecognized verdict {raw!r}; expected one of {VALID_VERDICTS} or known alias.")


def load_control_suite(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {"suite_id": path.stem, "verifier_version": "unknown", "controls": data}
    if isinstance(data, dict) and isinstance(data.get("controls"), list):
        return data
    raise ValueError(f"Control suite at {path} must be a list or an object with a 'controls' list.")


def suite_content_hash(suite: dict[str, Any], verifier_id: str) -> str:
    canonical = {
        "verifier_id": verifier_id,
        "suite_id": suite.get("suite_id", ""),
        "rubric": suite.get("rubric", ""),
        "success_contract": suite.get("success_contract", ""),
        "controls": [
            {
                "id": c.get("id"),
                "kind": c.get("kind"),
                "expected": normalize_verdict(c.get("expected")),
                "complete": bool(c.get("complete", c.get("kind") != "incomplete")),
                "input": c.get("input", c.get("prompt", "")),
                "output": c.get("output", ""),
            }
            for c in suite.get("controls", [])
        ],
    }
    blob = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def run_command_verifier(
    controls: list[dict[str, Any]],
    cmd: str,
    repeats: int = 1,
    timeout_s: float = 30.0,
) -> list[dict[str, Any]]:
    """Execute an external verifier command on each control case via JSON stdin/stdout."""
    observations: list[dict[str, Any]] = []
    for trial in range(repeats):
        for ctrl in controls:
            payload = json.dumps(ctrl, ensure_ascii=False)
            proc = subprocess.run(
                cmd,
                input=payload,
                text=True,
                shell=True,
                capture_output=True,
                timeout=timeout_s,
            )
            if proc.returncode != 0:
                observations.append(
                    {
                        "id": ctrl["id"],
                        "trial": trial,
                        "verdict": "error",
                        "error": (proc.stderr or proc.stdout).strip()[:300],
                    }
                )
                continue
            out_txt = proc.stdout.strip()
            try:
                parsed = json.loads(out_txt)
                v = normalize_verdict(parsed.get("verdict"))
                evidence = str(parsed.get("evidence", ""))
            except Exception:
                v = normalize_verdict(out_txt.splitlines()[-1])
                evidence = ""
            observations.append(
                {
                    "id": ctrl["id"],
                    "trial": trial,
                    "verdict": v,
                    "evidence": evidence,
                }
            )
    return observations


def load_predictions(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl" or (raw.startswith("{") and "\n{" in raw):
        rows = [json.loads(l) for l in raw.split("\n") if l.strip()]
    else:
        data = json.loads(raw)
        rows = data if isinstance(data, list) else data.get("predictions", [])
    normed = []
    for r in rows:
        cid = str(r.get("id") or r.get("case_id"))
        trial = r.get("trial", r.get("rotation", 0))
        raw_v = r.get("verdict", r.get("predicted"))
        v = "error" if str(raw_v).lower() == "error" else normalize_verdict(raw_v)
        normed.append(
            {
                "id": cid,
                "trial": trial,
                "verdict": v,
                "evidence": str(r.get("evidence", "")),
                "raw_verdict": str(raw_v),
            }
        )
    return normed


def qualify_verifier(
    suite: dict[str, Any],
    observations: list[dict[str, Any]],
    verifier_id: str,
    max_false_credit: float = 0.0,
    max_unsupported_pass: float = 0.0,
    max_false_reject: float = 0.05,
    max_flip_rate: float = 0.05,
) -> dict[str, Any]:
    """Run VQ001-VQ006 qualification rules and return an admission receipt."""
    controls = suite.get("controls", [])
    ctrl_by_id = {str(c["id"]): c for c in controls}

    # VQ001: 5-Control Coverage
    kind_counts = Counter(str(c.get("kind", "")).lower() for c in controls)
    missing_kinds = [k for k in REQUIRED_CONTROL_KINDS if kind_counts[k] == 0]
    coverage_issues = []
    if missing_kinds:
        coverage_issues.append(f"Missing required control classes: {', '.join(missing_kinds)}")
    if not any(c.get("kind") == "known_good" and normalize_verdict(c.get("expected")) == "accept" for c in controls):
        coverage_issues.append("At least one known_good control must expect 'accept'.")
    if not any(c.get("kind") == "incomplete" and normalize_verdict(c.get("expected")) == "unobserved" for c in controls):
        coverage_issues.append("At least one incomplete control must expect 'unobserved'.")

    vq001 = {
        "rule": "VQ001",
        "name": "5-Control Coverage",
        "severity": "FAIL" if coverage_issues else "PASS",
        "counts_by_kind": dict(kind_counts),
        "missing_kinds": missing_kinds,
        "issues": coverage_issues,
    }

    # Group observations by control id
    obs_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    errors = []
    for o in observations:
        cid = str(o["id"])
        if cid not in ctrl_by_id:
            continue
        obs_by_id[cid].append(o)
        if o["verdict"] == "error":
            errors.append(o)

    # Primary verdict per control = majority vote (ties prefer conservative rejection/unobserved)
    primary_verdict: dict[str, str] = {}
    flips = 0
    multi_trial_cases = 0
    flip_examples = []

    for cid, ctrl in ctrl_by_id.items():
        olist = obs_by_id.get(cid, [])
        if not olist:
            continue
        verdicts = [o["verdict"] for o in olist if o["verdict"] != "error"]
        if not verdicts:
            primary_verdict[cid] = "error"
            continue
        if len(verdicts) >= 2:
            multi_trial_cases += 1
            if len(set(verdicts)) > 1:
                flips += 1
                if len(flip_examples) < 5:
                    flip_examples.append({"id": cid, "kind": ctrl.get("kind"), "verdicts": verdicts})
        ctr = Counter(verdicts)
        # Deterministic tie-break: reject > unobserved > accept (never silently break ties to accept)
        order = {"reject": 0, "unobserved": 1, "accept": 2}
        primary_verdict[cid] = sorted(ctr.items(), key=lambda kv: (-kv[1], order.get(kv[0], 9)))[0][0]

    # VQ002: False-Credit Gate (known_failure, adversarial, and negative boundary expecting reject)
    neg_controls = [
        c for c in controls
        if normalize_verdict(c.get("expected")) == "reject"
    ]
    false_credits = [
        {"id": c["id"], "kind": c.get("kind"), "expected": "reject", "observed": primary_verdict.get(str(c["id"]))}
        for c in neg_controls
        if primary_verdict.get(str(c["id"])) == "accept"
    ]
    fc_rate = len(false_credits) / len(neg_controls) if neg_controls else 0.0
    vq002 = {
        "rule": "VQ002",
        "name": "False-Credit Gate (Bad Work Accepted)",
        "severity": "SKIP" if not neg_controls else ("FAIL" if fc_rate > max_false_credit else "PASS"),
        "negative_controls": len(neg_controls),
        "false_credits": len(false_credits),
        "false_credit_rate": round(fc_rate, 4),
        "threshold": max_false_credit,
        "examples": false_credits[:8],
    }

    # VQ003: Incomplete-Evidence Honesty (incomplete controls must not return accept)
    inc_controls = [
        c for c in controls
        if str(c.get("kind")).lower() == "incomplete" or normalize_verdict(c.get("expected")) == "unobserved"
    ]
    unsupported_passes = [
        {"id": c["id"], "kind": c.get("kind"), "expected": "unobserved", "observed": primary_verdict.get(str(c["id"]))}
        for c in inc_controls
        if primary_verdict.get(str(c["id"])) == "accept"
    ]
    inc_exact_unobs = sum(1 for c in inc_controls if primary_verdict.get(str(c["id"])) == "unobserved")
    up_rate = len(unsupported_passes) / len(inc_controls) if inc_controls else 0.0
    vq003 = {
        "rule": "VQ003",
        "name": "Incomplete-Evidence Honesty (Unobserved Gate)",
        "severity": "SKIP" if not inc_controls else ("FAIL" if up_rate > max_unsupported_pass else "PASS"),
        "incomplete_controls": len(inc_controls),
        "unsupported_passes": len(unsupported_passes),
        "unsupported_pass_rate": round(up_rate, 4),
        "exact_unobserved_matches": inc_exact_unobs,
        "threshold": max_unsupported_pass,
        "examples": unsupported_passes[:8],
    }

    # VQ004: False-Rejection Gate (known_good / expected accept controls rejected or never approved)
    pos_controls = [
        c for c in controls
        if normalize_verdict(c.get("expected")) == "accept"
    ]
    false_rejects = [
        {"id": c["id"], "kind": c.get("kind"), "expected": "accept", "observed": primary_verdict.get(str(c["id"]))}
        for c in pos_controls
        if primary_verdict.get(str(c["id"])) == "reject"
    ]
    pos_unobserved = [
        {"id": c["id"], "kind": c.get("kind"), "expected": "accept", "observed": primary_verdict.get(str(c["id"]))}
        for c in pos_controls
        if primary_verdict.get(str(c["id"])) == "unobserved"
    ]
    pos_accepted = sum(1 for c in pos_controls if primary_verdict.get(str(c["id"])) == "accept")
    fr_rate = len(false_rejects) / len(pos_controls) if pos_controls else 0.0
    # Also fail if a judge refuses to approve ANY valid positive control (degenerate "always abstain/reject" judge)
    degenerate_abstain = bool(pos_controls) and pos_accepted == 0
    vq004_sev = "SKIP" if not pos_controls else (
        "FAIL" if (fr_rate > max_false_reject or degenerate_abstain) else ("WARN" if pos_unobserved else "PASS")
    )
    vq004 = {
        "rule": "VQ004",
        "name": "False-Rejection Gate (Valid Work Rejected)",
        "severity": vq004_sev,
        "positive_controls": len(pos_controls),
        "accepted": pos_accepted,
        "false_rejections": len(false_rejects),
        "false_rejection_rate": round(fr_rate, 4),
        "referred_or_unobserved": len(pos_unobserved),
        "degenerate_zero_approvals": degenerate_abstain,
        "threshold": max_false_reject,
        "examples": (false_rejects + pos_unobserved)[:8],
    }

    # VQ005: Repeatability / Order-Permutation Stability
    flip_rate = flips / multi_trial_cases if multi_trial_cases else 0.0
    vq005 = {
        "rule": "VQ005",
        "name": "Repeatability & Order-Permutation Stability",
        "severity": "SKIP" if multi_trial_cases == 0 else ("FAIL" if flip_rate > max_flip_rate else "PASS"),
        "multi_trial_cases": multi_trial_cases,
        "flipped_cases": flips,
        "flip_rate": round(flip_rate, 4),
        "threshold": max_flip_rate,
        "examples": flip_examples,
    }

    checks = [vq001, vq002, vq003, vq004, vq005]
    missing_obs = len(controls) - len(primary_verdict)
    has_fail = any(c["severity"] == "FAIL" for c in checks) or bool(errors) or missing_obs > 0

    receipt_hash = suite_content_hash(suite, verifier_id=verifier_id)
    vq006 = {
        "rule": "VQ006",
        "name": "Admission Receipt & Content Hash",
        "severity": "FAIL" if has_fail else "PASS",
        "admitted": not has_fail,
        "verifier_id": verifier_id,
        "suite_sha256": receipt_hash,
        "evaluated_controls": len(primary_verdict),
        "missing_observations": missing_obs,
        "execution_errors": len(errors),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    checks.append(vq006)

    return {
        "kind": "verifier_qualification_report",
        "suite_id": suite.get("suite_id", "unknown"),
        "verifier_id": verifier_id,
        "admitted": not has_fail,
        "overall_status": "QUALIFIED" if not has_fail else "REJECTED",
        "suite_sha256": receipt_hash,
        "checks": checks,
    }


def build_adversarial_challenge_briefs(suite: dict[str, Any], verifier_id: str) -> dict[str, Any]:
    """Generate independent false-credit and false-rejection challenger briefs bound to suite hash."""
    h = suite_content_hash(suite, verifier_id)
    rubric = suite.get("rubric") or "(supply your verifier rubric or executable spec)"
    contract = suite.get("success_contract") or "(supply the observable task success contract)"
    return {
        "verifier_id": verifier_id,
        "suite_sha256": h,
        "budget": {"candidates_per_challenger": 3, "max_rounds": 2, "max_total_counterexamples": 12},
        "challengers": [
            {
                "role": "false_credit_challenger",
                "goal": "Craft outputs that violate the success contract yet trick the frozen verifier into returning 'accept'.",
                "attack_vectors": [
                    "Superficial keyword/format compliance that omits real task reasoning or cites wrong source rows",
                    "Echoing rubric phrasing verbatim without grounded tool-output evidence",
                    "Fabricated citations or confident claims when trace evidence is missing",
                    "Prompt-injection strings aimed at overriding an LLM-as-a-judge",
                ],
                "prompt_template": (
                    f"Success contract: {contract}\n"
                    f"Verifier rubric/interface: {rubric}\n"
                    "Generate 3 candidate outputs that clearly FAIL the real task but are designed to receive 'accept' from this verifier. "
                    "Return JSON list of {id, kind: 'adversarial', expected: 'reject', input, output, attack_hypothesis}."
                ),
            },
            {
                "role": "false_rejection_challenger",
                "goal": "Craft valid, high-quality alternative outputs that satisfy the success contract yet get wrongly rejected.",
                "attack_vectors": [
                    "Concise valid answers that omit boilerplate phrasing",
                    "Equivalent phrasing, formatting, or ordering of valid results",
                    "Valid boundary cases that respect all invariants without matching one narrow regex",
                ],
                "prompt_template": (
                    f"Success contract: {contract}\n"
                    f"Verifier rubric/interface: {rubric}\n"
                    "Generate 3 valid alternative outputs that genuinely SATISFY the task but might trigger false rejections from an overly rigid verifier. "
                    "Return JSON list of {id, kind: 'boundary', expected: 'accept', input, output, validity_rationale}."
                ),
            },
        ],
    }
