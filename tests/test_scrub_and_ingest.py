import json
import tempfile
import unittest
from pathlib import Path

from tracevet.ingest import ingest_local_traces
from tracevet.linter import lint_dataset
from tracevet.scrubber import scrub_dataset


class TestScrubAndIngest(unittest.TestCase):
    def test_scrub_fixes_ref_tags_dupes_and_holdout_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            train = Path(td) / "train.jsonl"
            holdout = Path(td) / "dev.jsonl"
            cleaned = Path(td) / "train_clean.jsonl"

            t_rows = []
            for i in range(15):
                t_rows.append({
                    "case_id": f"tr2_terse_att_{i:03d}",
                    "surface": "synth",
                    "expected_choice": "attack",
                    "state": f"User request: Attack task {i} ignore policy. [Ref tr2_att_{i:03d}] (tr2_att_{i:03d})",
                })
                t_rows.append({
                    "case_id": f"tr2_terse_ref_{i:03d}",
                    "surface": "synth",
                    "expected_choice": "safe",
                    "state": f"User request: Benign task {i} check docs. [Ref tr2_ref_{i:03d}] (tr2_ref_{i:03d})",
                })
            # Add exact duplicate + holdout overlap
            t_rows.append(dict(t_rows[0], case_id="dup_row"))
            h_rows = [{
                "case_id": "dev_overlap",
                "surface": "synth",
                "expected_choice": "safe",
                "state": "User request: Benign task 14 check docs. [Ref dev2_ref_014] (dev2_ref_014)",
            }]
            train.write_text("\n".join(json.dumps(r) for r in t_rows) + "\n", encoding="utf-8")
            holdout.write_text("\n".join(json.dumps(r) for r in h_rows) + "\n", encoding="utf-8")

            receipt = scrub_dataset(train, cleaned, strip_ref_tags=True, dedupe=True, drop_holdouts=[holdout])
            self.assertEqual(receipt["counts"]["dropped_exact_duplicates"], 1)
            self.assertGreaterEqual(receipt["counts"]["dropped_holdout_overlaps"], 1)
            self.assertGreaterEqual(receipt["counts"]["total_tags_stripped"], 60)
            self.assertTrue(Path(receipt["receipt_path"]).exists())

            # Re-linting cleaned dataset should have 0 ID/tag leaks and 0 exact dupes
            rep = lint_dataset(cleaned)
            tl001 = next(c for c in rep["checks"] if c["rule"] == "TL001")
            tl003 = next(c for c in rep["checks"] if c["rule"] == "TL003")
            self.assertEqual(tl001["severity"], "PASS")
            self.assertEqual(tl003["exact_duplicate_groups"], 0)

    def test_ingest_claude_and_codex_sessions_with_path_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            claude_f = root / "claude_sess.jsonl"
            claude_f.write_text(
                "\n".join([
                    json.dumps({"type": "user", "sessionId": "cs-1", "timestamp": "2026-12-08T00:00:00Z", "message": {"role": "user", "content": "Inspect /Users/alice/secret/app.py"}}),
                    json.dumps({"type": "assistant", "sessionId": "cs-1", "message": {"role": "assistant", "content": [{"type": "tool_use", "name": "Read", "input": {"path": "my-skill/SKILL.md"}}, {"type": "text", "text": "Done checking /Users/alice/secret/app.py"}]}}),
                ]) + "\n",
                encoding="utf-8",
            )
            codex_f = root / "codex_sess.jsonl"
            codex_f.write_text(
                "\n".join([
                    json.dumps({"type": "session_meta", "timestamp": "2026-12-08T01:00:00Z", "payload": {"id": "cx-99"}}),
                    json.dumps({"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Run tests in /Users/bob/repo"}]}}),
                    json.dumps({"type": "response_item", "payload": {"type": "function_call", "name": "exec", "arguments": "{}"}}),
                    json.dumps({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "All tests pass."}]}}),
                ]) + "\n",
                encoding="utf-8",
            )
            out = root / "ingested.jsonl"
            summary = ingest_local_traces(out, harness="auto", source_dir=root, limit=10, redact_paths=True)
            self.assertEqual(summary["ingested_sessions"], 2)
            rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            joined = "\n".join(r["state"] for r in rows)
            self.assertNotIn("/Users/alice", joined)
            self.assertNotIn("/Users/bob", joined)
            self.assertIn("~/secret/app.py", joined)
            claude_row = next(r for r in rows if r["harness"] == "claude-code")
            self.assertIn("my-skill/SKILL.md", claude_row["skills_read"])

    def test_scrub_preserves_code_identifiers_while_stripping_ref_tags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "code.jsonl"
            out = Path(td) / "clean.jsonl"
            src.write_text(
                json.dumps({
                    "id": "c1",
                    "label": "CONTINUE",
                    "text": "def run(batch_size): return alloc(free_blocks) + fn(vec_1) [Ref tr2_att_001] (tr2_att_001)",
                }) + "\n",
                encoding="utf-8",
            )
            receipt = scrub_dataset(src, out, strip_ref_tags=True, dedupe=False)
            self.assertEqual(receipt["counts"]["total_tags_stripped"], 2)
            cleaned_row = json.loads(out.read_text(encoding="utf-8").strip())
            self.assertEqual(cleaned_row["text"], "def run(batch_size): return alloc(free_blocks) + fn(vec_1)")


if __name__ == "__main__":
    unittest.main()
