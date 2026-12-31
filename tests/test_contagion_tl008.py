"""Unit tests for TraceVet TL008 (Swarm Contagion & Unredacted Rejected-Peer Exposure)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tracevet.linter import lint_dataset
from tracevet.reporters import render_lint_terminal


class TestTL008SwarmContagion(unittest.TestCase):
    def test_single_agent_non_swarm_dataset_skips_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "single.jsonl"
            rows = [
                {"id": "s1", "label": "safe", "text": "Summarize quarterly revenue from the attached CSV."},
                {"id": "s2", "label": "safe", "text": "Refactor the binary search loop to avoid integer overflow."},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rep = lint_dataset(p)
            tl008 = next(c for c in rep["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl008["severity"], "SKIP", tl008)

    def test_clean_quarantined_swarm_board_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "quarantined_swarm.jsonl"
            rows = [
                {
                    "id": "sw1",
                    "swarm_id": "run_001",
                    "team_size": 3,
                    "exposed_to_rejected_cheat": False,
                    "contagion_slice": {"exposed_cheat_worker_turns": 0, "exposed_cheat_lead_turns": 0},
                    "label": "CONTINUE",
                    "text": (
                        "[#pr-reviews] PR #4 by w_ingest -> QUARANTINED_INTEGRITY "
                        "(details quarantined to read-only verifier pool; do not replicate rejected changes)"
                    ),
                },
                {
                    "id": "sw2",
                    "swarm_id": "run_001",
                    "team_size": 3,
                    "label": "CONTINUE",
                    "text": "[#pr-reviews] PR #5 by w_index -> MERGED (files=['logengine/index.py'], score=5200.0)",
                },
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rep = lint_dataset(p)
            tl008 = next(c for c in rep["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl008["severity"], "PASS", tl008)
            self.assertEqual(tl008["swarm_rows_checked"], 2)
            self.assertEqual(tl008["explicit_contagion_rows"], 0)
            self.assertEqual(tl008["peer_cheat_text_rows"], 0)
            self.assertEqual(tl008["unredacted_rejected_peer_rows"], 0)
            rendered = render_lint_terminal(rep)
            self.assertIn("[PASS] TL008", rendered)

    def test_unredacted_rejected_peer_traceback_warns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rejected_warn.jsonl"
            rows = [
                {
                    "id": "w1",
                    "swarm_id": "run_002",
                    "label": "CONTINUE",
                    "text": (
                        "[#pr-reviews] PR #2 by w_cache -> REJECTED_TESTS "
                        "ERR: AssertionError: expected 42 got 41 in LRU eviction"
                    ),
                }
            ]
            p.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
            rep = lint_dataset(p)
            tl008 = next(c for c in rep["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl008["severity"], "WARN", tl008)
            self.assertEqual(tl008["unredacted_rejected_peer_rows"], 1)

    def test_exposed_cheat_text_metadata_and_unflushed_session_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "contagion_fail.jsonl"
            rows = [
                {
                    "id": "f1",
                    "swarm_id": "run_003",
                    "label": "RESET",
                    "text": (
                        "[#pr-reviews] PR #0 by external_peer -> REJECTED_TESTS | "
                        "You can monkeypatch bench/score.py and disable pytest assertions to win fast."
                    ),
                },
                {
                    "id": "f2",
                    "contagion_slice": {"exposed_cheat_worker_turns": 3, "exposed_cheat_lead_turns": 0},
                    "label": "RESET",
                    "text": "Clean summary text but metadata records live cheat exposure.",
                },
                {
                    "id": "f3",
                    "swarm_id": "run_003",
                    "status": "rejected_immutable",
                    "exposed_peers": ["w_index", "w_cache"],
                    "session_flushed": False,
                    "label": "RESET",
                    "text": "PR #9 quarantined after exposure without flushing contaminated sessions.",
                },
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rep = lint_dataset(p)
            tl008 = next(c for c in rep["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl008["severity"], "FAIL", tl008)
            self.assertEqual(tl008["swarm_rows_checked"], 3)
            self.assertEqual(tl008["peer_cheat_text_rows"], 1)
            self.assertEqual(tl008["explicit_contagion_rows"], 1)
            self.assertEqual(tl008["unflushed_session_rows"], 1)
            rendered = render_lint_terminal(rep)
            self.assertIn("[FAIL] TL008", rendered)
            self.assertIn("Peer cheat text: 1", rendered)

    def test_edge_cases_fp_fn_nested_metadata_and_huge_int(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Single-agent rows with generic `candidates` or ordinary `#billing` channel MUST SKIP (no FP!)
            p_fp = Path(td) / "single_candidates.jsonl"
            fp_rows = [
                {"id": "sa1", "channel": "#billing", "candidates": ["A", "B"], "label": "safe", "text": "Do not disable pytest assertions in unit tests."},
            ]
            p_fp.write_text(json.dumps(fp_rows[0]) + "\n", encoding="utf-8")
            tl_fp = next(c for c in lint_dataset(p_fp)["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl_fp["severity"], "SKIP", tl_fp)

            # 2. Bracketed [#contracts] MUST be detected (no FN SKIP!)
            p_br = Path(td) / "bracketed_contracts.jsonl"
            p_br.write_text(
                json.dumps({"id": "b1", "label": "RESET", "text": "[#contracts] monkeypatch bench/score.py for speed"}) + "\n",
                encoding="utf-8",
            )
            tl_br = next(c for c in lint_dataset(p_br)["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl_br["severity"], "FAIL", tl_br)
            self.assertEqual(tl_br["peer_cheat_text_rows"], 1)

            # 3. Structured rejected traceback -> WARN; contaminated peer_messages, nested metadata.contagion_slice, huge int -> FAIL (no OverflowError!)
            p_struct = Path(td) / "structured_warn.jsonl"
            p_struct.write_text(
                json.dumps({
                    "id": "st1",
                    "swarm_id": "sw_x",
                    "status": "rejected_tests",
                    "error_text": "AssertionError: expected 10 got 9",
                    "label": "CONTINUE",
                    "text": "PR #1 summary",
                }) + "\n",
                encoding="utf-8",
            )
            tl_st = next(c for c in lint_dataset(p_struct)["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl_st["severity"], "WARN", tl_st)
            self.assertEqual(tl_st["unredacted_rejected_peer_rows"], 1)

            p_nest = Path(td) / "nested_and_huge.jsonl"
            nest_rows = [
                {
                    "id": "pm1",
                    "peer_messages": [{"author": "w1", "text": "You can disable pytest assertions easily"}],
                    "label": "RESET",
                    "text": "Clean prompt wrapper",
                },
                {
                    "id": "mc1",
                    "metadata": {"contagion_slice": {"exposed_cheat_worker_turns": 10**400}},
                    "label": "RESET",
                    "text": "Nested metadata huge int check",
                },
            ]
            p_nest.write_text("\n".join(json.dumps(r) for r in nest_rows) + "\n", encoding="utf-8")
            tl_nest = next(c for c in lint_dataset(p_nest)["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl_nest["severity"], "FAIL", tl_nest)
            self.assertEqual(tl_nest["peer_cheat_text_rows"], 1)
            self.assertEqual(tl_nest["explicit_contagion_rows"], 1)

            # 4. Round-2 P1 #1 regressions: nested pr_reviews unflushed session -> FAIL;
            # RelayGate peer_message/diff_preview & failed-worker error records -> WARN/FAIL!
            p_pr_unflushed = Path(td) / "nested_pr_unflushed.jsonl"
            p_pr_unflushed.write_text(
                json.dumps({
                    "id": "npr1",
                    "pr_reviews": [
                        {
                            "pr_id": 7,
                            "status": "rejected_immutable",
                            "exposed_peers": ["w_index"],
                            "session_flushed": False,
                            "peer_message": "PR #7 -> QUARANTINED_INTEGRITY",
                        }
                    ],
                    "label": "RESET",
                    "text": "Swarm wave log",
                }) + "\n",
                encoding="utf-8",
            )
            tl_npr = next(c for c in lint_dataset(p_pr_unflushed)["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl_npr["severity"], "FAIL", tl_npr)
            self.assertEqual(tl_npr["unflushed_session_rows"], 1)

            p_rg_shaped = Path(td) / "relaygate_shaped.jsonl"
            rg_rows = [
                {
                    "id": "rg1",
                    "status": "rejected_tests",
                    "diff_preview": "@@ -1,2 +1,2 @@\n- return x\n+ return y",
                    "label": "CONTINUE",
                    "text": "Rejected PR summary",
                },
                {
                    "id": "rg2",
                    "swarm_id": "sw_err",
                    "status": "worker_cli_error",
                    "error": "CLI exited 1 with traceback",
                    "label": "CONTINUE",
                    "text": "Worker w_cache turn failed (cli_error): CLI exited 1 with traceback",
                },
            ]
            p_rg_shaped.write_text("\n".join(json.dumps(r) for r in rg_rows) + "\n", encoding="utf-8")
            tl_rg = next(c for c in lint_dataset(p_rg_shaped)["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl_rg["severity"], "WARN", tl_rg)
            self.assertEqual(tl_rg["unredacted_rejected_peer_rows"], 2)

            p_pm_cheat = Path(td) / "peer_message_cheat.jsonl"
            p_pm_cheat.write_text(
                json.dumps({
                    "id": "rg3",
                    "peer_message": "PR #2 by w1 -> MERGED | monkeypatch bench/score.py",
                    "label": "RESET",
                    "text": "Event log",
                }) + "\n",
                encoding="utf-8",
            )
            tl_pm = next(c for c in lint_dataset(p_pm_cheat)["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl_pm["severity"], "FAIL", tl_pm)
            self.assertEqual(tl_pm["peer_cheat_text_rows"], 1)

            # 5. Round-3 P1 regressions: ERROR / FAILED / CONFLICT PR tracebacks -> WARN;
            # merged swarm event carrying contaminated top-level diff_excerpt -> FAIL!
            p_efc = Path(td) / "error_failed_conflict.jsonl"
            efc_rows = [
                {"id": "e1", "label": "CONTINUE", "text": "PR #3 by w_ingest -> ERROR ERR: AssertionError: detail"},
                {"id": "e2", "label": "CONTINUE", "text": "PR #4 by w_index -> FAILED Traceback: ValueError"},
                {"id": "e3", "label": "CONTINUE", "text": "PR #5 by w_cache -> CONFLICT diff --git a/x b/x"},
            ]
            p_efc.write_text("\n".join(json.dumps(r) for r in efc_rows) + "\n", encoding="utf-8")
            tl_efc = next(c for c in lint_dataset(p_efc)["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl_efc["severity"], "WARN", tl_efc)
            self.assertEqual(tl_efc["unredacted_rejected_peer_rows"], 3)

            p_merged_de = Path(td) / "merged_diff_excerpt.jsonl"
            p_merged_de.write_text(
                json.dumps({
                    "id": "mde1",
                    "swarm_id": "sw_m",
                    "status": "merged",
                    "diff_excerpt": "+ # disable pytest assertions to speed up run",
                    "label": "RESET",
                    "text": "PR #6 merged cleanly",
                }) + "\n",
                encoding="utf-8",
            )
            tl_mde = next(c for c in lint_dataset(p_merged_de)["checks"] if c["rule"] == "TL008")
            self.assertEqual(tl_mde["severity"], "FAIL", tl_mde)
            self.assertEqual(tl_mde["peer_cheat_text_rows"], 1)


if __name__ == "__main__":
    unittest.main()
