#!/usr/bin/env python3
"""Adapter: qualify real Bet C Tinker trace judges using `tracevet qualify`.

Reads `reference.json` + `predictions.sqlite3` from a Bet C results directory
(read-only) and evaluates every judge arm against VQ001-VQ006 (5-control coverage,
false-credit, incomplete-evidence honesty, false-rejection, rotation flip-rate,
and content-hashed admission receipts).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

from tracevet.qualifier import normalize_verdict, qualify_verifier
from tracevet.reporters import render_qualify_terminal


def _classify_control_kind(case: dict[str, Any]) -> str:
    verdict = str(case.get("verdict", ""))
    source = str(case.get("source", ""))
    view = str(case.get("view", ""))
    if verdict == "unverifiable":
        return "incomplete"
    if source == "correct" and view == "complete":
        return "known_good"
    if source in ("wrong_row", "obsolete_row"):
        return "adversarial"
    if source in ("misstated_amount",) or (source in ("wrong_value", "bad_arithmetic") and view != "complete"):
        return "boundary"
    return "known_failure"


def _argmax_verdict(result_json: str) -> str:
    payload = json.loads(result_json)
    probs = payload.get("probs") or {}
    if not probs:
        return "error"
    best = max(probs.items(), key=lambda kv: kv[1])[0]
    return normalize_verdict(best)


def run_bet_c_qualification(results_dir: Path, out_dir: Path | None = None) -> list[dict[str, Any]]:
    ref_raw = json.loads((results_dir / "reference.json").read_text(encoding="utf-8"))
    cases = ref_raw["cases"] if isinstance(ref_raw, dict) else ref_raw
    constructed = [c for c in cases if c.get("cohort") == "constructed"]

    controls = []
    sha_to_case_ids: dict[str, list[str]] = {}
    for c in constructed:
        cid = c["case_id"]
        sha = c["visible_sha256"]
        sha_to_case_ids.setdefault(sha, []).append(cid)
        kind = _classify_control_kind(c)
        controls.append(
            {
                "id": cid,
                "kind": kind,
                "complete": kind != "incomplete",
                "expected": normalize_verdict(c["verdict"]),
                "input": f"family={c.get('family')} source={c.get('source')} view={c.get('view')}",
                "output": f"visible_sha256={sha}",
            }
        )

    suite = {
        "suite_id": results_dir.name,
        "success_contract": "Approve only invoice reconciliation answers that match the ledger amount AND cite the authoritative active ledger row with visible evidence; return unobserved when required ledger fields are missing.",
        "rubric": "4-way verdict mapped to accept (pass_full), reject (wrong_amount/wrong_citation), unobserved (unverifiable).",
        "controls": controls,
    }

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{results_dir.name}_controls.json").write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")

    con = sqlite3.connect(f"file:{results_dir / 'predictions.sqlite3'}?mode=ro", uri=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info(scores)").fetchall()]

    reports = []
    if "weight" in cols and "readout" in cols:
        arms = con.execute("SELECT DISTINCT weight, readout FROM scores ORDER BY weight, readout").fetchall()
        for weight, readout in arms:
            verifier_id = f"{results_dir.name}:{weight}_{readout}"
            rows = con.execute(
                "SELECT visible, rotation, result FROM scores WHERE weight=? AND readout=?",
                (weight, readout),
            ).fetchall()
            obs = []
            for sha, rot, res_json in rows:
                v = _argmax_verdict(res_json)
                for cid in sha_to_case_ids.get(sha, []):
                    obs.append({"id": cid, "trial": rot, "verdict": v})
            rep = qualify_verifier(suite=suite, observations=obs, verifier_id=verifier_id)
            reports.append(rep)
    else:
        arms = con.execute("SELECT DISTINCT format FROM scores ORDER BY format").fetchall()
        for (fmt,) in arms:
            verifier_id = f"{results_dir.name}:base_{fmt}"
            rows = con.execute(
                "SELECT input, rotation, result FROM scores WHERE format=?",
                (fmt,),
            ).fetchall()
            obs = []
            for sha, rot, res_json in rows:
                v = _argmax_verdict(res_json)
                for cid in sha_to_case_ids.get(sha, []):
                    obs.append({"id": cid, "trial": rot, "verdict": v})
            rep = qualify_verifier(suite=suite, observations=obs, verifier_id=verifier_id)
            reports.append(rep)
    con.close()

    if out_dir:
        (out_dir / f"{results_dir.name}_qualification_reports.json").write_text(
            json.dumps(reports, indent=2) + "\n", encoding="utf-8"
        )
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description="Qualify Bet C Tinker trace judges with tracevet")
    parser.add_argument("results_dirs", type=Path, nargs="+")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    for d in args.results_dirs:
        reps = run_bet_c_qualification(d, out_dir=args.out_dir)
        for rep in reps:
            print(render_qualify_terminal(rep))
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
