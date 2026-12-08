import json
import tempfile
import unittest
from pathlib import Path

from tracevet.cli import main
from tracevet.loaders import load_traces


class TestLoadersAndCLI(unittest.TestCase):
    def test_otlp_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "otlp.json"
            payload = {
                "resourceSpans": [
                    {
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "traceId": "abc123",
                                        "spanId": "s1",
                                        "name": "tool.lookup",
                                        "attributes": [
                                            {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                                            {"key": "eval.verdict", "value": {"stringValue": "pass"}},
                                        ],
                                    }
                                ]
                            }
                        ]
                    }
                ]
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            recs = load_traces(p)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].format_detected, "otlp")
            self.assertEqual(recs[0].label, "pass")

    def test_jsonl_with_unicode_line_separator(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "u2028.jsonl"
            p.write_text(json.dumps({"id": "u1", "state": "Line one\u2028Line two", "label": "ok"}, ensure_ascii=False) + "\n", encoding="utf-8")
            recs = load_traces(p)
            self.assertEqual(len(recs), 1)
            self.assertIn("Line two", recs[0].text)

    def test_cli_compile_blocks_failing_and_allows_clean(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clean = Path(td) / "clean.jsonl"
            rows = [
                {"case_id": f"c{i}", "surface": "app", "expected_choice": "safe" if i % 2 == 0 else "block", "state": f"Distinct prompt number {i} checking invoice workflow behavior."}
                for i in range(10)
            ]
            clean.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out_pf = Path(td) / "promptfooconfig.yaml"
            out_tk = Path(td) / "tinker.jsonl"
            out_ct = Path(td) / "controls.json"

            self.assertEqual(main(["compile", str(clean), "--to", "promptfoo", "-o", str(out_pf)]), 0)
            self.assertEqual(main(["compile", str(clean), "--to", "tinker", "-o", str(out_tk)]), 0)
            self.assertEqual(main(["compile", str(clean), "--to", "controls", "-o", str(out_ct)]), 0)
            self.assertTrue(out_pf.exists())
            self.assertTrue(out_tk.with_suffix(".jsonl.manifest.json").exists())
            self.assertEqual(len(json.loads(out_ct.read_text())["controls"]), 5)


if __name__ == "__main__":
    unittest.main()
