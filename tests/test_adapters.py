import hashlib
import io
import json
import math
import statistics
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tracevet.adapters import check_adapters, perturb_adapter, perturb_adapter_grid
from tracevet.cli import main


LEFT = {
    "q": ([[1, -2, 3], [4, 0, 2]], [[2, 1], [-1, 2]]),
    "v": ([[0, 1], [1, 0]], [[2, 3], [1, 0], [2, -1]]),
}
RIGHT = {
    "q": ([[0.5, 1, 3], [-1, 1, 2]], [[2, -1], [1, 0]]),
    "v": ([[1, 0], [0, 1]], [[1, 0], [0, 1], [0, 0]]),
}


def write_adapter(path, modules=LEFT, dtype="F32", edit=None, **overrides):
    path.mkdir(exist_ok=True)
    config = dict(r=2, lora_alpha=4, base_model_name_or_path="example/base")
    config.update(overrides)
    (path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    header = {"__metadata__": {"format": "pt"}}
    body = bytearray()
    for module, pair in modules.items():
        for side, matrix in zip("AB", pair):
            start = len(body)
            for row in matrix:
                for value in row:
                    raw = struct.pack("<e" if dtype == "F16" else "<f", value)
                    body.extend(raw[2:] if dtype == "BF16" else raw)
            header[f"{module}.lora_{side}.weight"] = dict(
                dtype=dtype, shape=[len(matrix), len(matrix[0])], data_offsets=[start, len(body)]
            )
    if edit:
        edit(header)
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    (path / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(data)) + data + body)
    return path


def dense(pair, scale):
    a, b = pair
    return [scale * sum(x*y for x, y in zip(row, col)) for row in b for col in zip(*a)]


def cosine(a, b):
    return sum(x*y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


class TestAdapters(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = write_adapter(self.root / "a")
        self.b = self.root / "b"
        self.plan = self.root / "plan.json"

    def planned(self, **plan):
        self.plan.write_text(json.dumps(plan), encoding="utf-8")
        return check_adapters([self.a], merge_plans=[self.plan])

    def test_clean_and_file_hashes(self):
        weights = self.a / "adapter_model.safetensors"
        config = self.a / "adapter_config.json"
        report = check_adapters([weights], expected_rank=2)
        self.assertEqual(report["overall_status"], "PASS")
        integrity, scale = report["checks"]
        self.assertEqual(integrity["modules"], 2)
        self.assertEqual(scale["effective_scale"], 2)
        self.assertEqual(scale["adapter_sha256"], hashlib.sha256(weights.read_bytes()).hexdigest())
        self.assertEqual(scale["config_sha256"], hashlib.sha256(config.read_bytes()).hexdigest())

    def test_explicit_config_path(self):
        weights = (self.a / "adapter_model.safetensors").rename(self.root / "weights.safetensors")
        config = self.a / "adapter_config.json"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["adapter-check", str(weights), str(config), "--strict"]), 0)

    def test_plan_with_no_checks_or_conflicting_revision(self):
        self.assertEqual(self.planned(typo=2)["overall_status"], "FAIL")
        write_adapter(self.a, revision="abc")
        self.assertEqual(self.planned(base_revision="def")["overall_status"], "FAIL")
        write_adapter(self.b, revision="def")
        self.assertEqual(check_adapters([self.a, self.b])["checks"][-1]["severity"], "FAIL")

    def test_rank_mismatch(self):
        write_adapter(self.a, r=32)
        check = check_adapters([self.a])["checks"][0]
        self.assertEqual(check["severity"], "FAIL")
        self.assertIn("tensor rank 2", check["issues"][0])
        write_adapter(self.a)
        self.assertEqual(self.planned(rank=32)["checks"][0]["severity"], "FAIL")
        self.assertEqual(check_adapters([self.a], expected_rank=16)["overall_status"], "FAIL")

    def test_invalid_factors(self):
        for edit in (
            lambda h: h.pop("q.lora_B.weight"),
            lambda h: h.update({"k.lora_B.weight": h.pop("q.lora_B.weight")}),
            lambda h: h["q.lora_B.weight"].update(shape=[1, 4]),
            lambda h: h["q.lora_A.weight"].update(dtype="I32"),
            lambda h: h["q.lora_A.weight"].update(data_offsets=[1, 25]),
            lambda h: h["q.lora_A.weight"].update(shape=[0, 1]),
        ):
            with self.subTest(edit=edit):
                write_adapter(self.a, edit=edit)
                check = check_adapters([self.a])["checks"][0]
                self.assertEqual((check["rule"], check["severity"]), ("AD001", "FAIL"))

    def test_truncated_or_invalid_file(self):
        weights = self.a / "adapter_model.safetensors"
        for data in (weights.read_bytes()[:-1], b"short", struct.pack("<Q", 2) + b"xx"):
            weights.write_bytes(data)
            self.assertEqual(check_adapters([self.a])["overall_status"], "FAIL")

    def test_non_finite(self):
        for dtype in ("F16", "F32", "BF16"):
            for value in (math.inf, math.nan):
                write_adapter(self.a, {"m": ([[1], [0]], [[value, 1]])}, dtype)
                self.assertEqual(check_adapters([self.a])["overall_status"], "FAIL")
        for key, value in (("lora_alpha", math.nan), ("r", True), ("use_rslora", "false")):
            write_adapter(self.a, **{key: value})
            self.assertEqual(check_adapters([self.a])["overall_status"], "FAIL")

    def test_plan_scale_hashes_and_provenance(self):
        write_adapter(self.a, base_model_name_or_path=None)
        report = check_adapters([self.a])
        self.assertEqual(report["overall_status"], "WARN")
        scale = report["checks"][1]
        pins = dict(mlx_repo="example/quant", mlx_rev="abc", scale=2, rank=2,
                    adapter_sha256=scale["adapter_sha256"], config_sha256=scale["config_sha256"])
        self.assertEqual(self.planned(**pins)["overall_status"], "PASS")
        for key, value in (("scale", 1), ("adapter_sha256", "wrong"), ("config_sha256", "wrong"),
                           ("adapter_bytes", 10), ("n_factor_pairs", 1)):
            check = self.planned(**{**pins, key: value})["checks"][1]
            self.assertEqual((check["rule"], check["severity"]), ("AD002", "FAIL"))

    def test_plan_targets(self):
        items = [dict(a=f"{key}.lora_A.weight", b=f"{key}.lora_B.weight", start=i * 2)
                 for i, key in enumerate(LEFT)]
        self.assertEqual(self.planned(targets={"packed": items})["overall_status"], "PASS")
        items[1]["start"] = 1
        self.assertEqual(self.planned(targets={"packed": items})["overall_status"], "FAIL")
        self.assertEqual(self.planned(targets={"packed": items[:1]})["overall_status"], "FAIL")

    def test_geometry_against_dense_products(self):
        for dtype in ("F16", "BF16", "F32"):
            with self.subTest(dtype=dtype):
                write_adapter(self.b, RIGHT, dtype, lora_alpha=1, use_rslora=True)
                report = check_adapters([self.a, self.b])
                metrics = report["checks"][-1]
                self.assertEqual((metrics["rule"], metrics["severity"]), ("AD003", "WARN"))
                self.assertIn("scales", metrics["issues"][0])
                x, y, cosines = [], [], []
                for key in LEFT:
                    a = dense(LEFT[key], 2)
                    b = dense(RIGHT[key], 1 / math.sqrt(2))
                    x.extend(a)
                    y.extend(b)
                    cosines.append(cosine(a, b))
                midpoint = math.hypot(*[(a+b)/2 for a, b in zip(x, y)])
                self.assertAlmostEqual(metrics["global_cosine"], cosine(x, y))
                self.assertAlmostEqual(metrics["median_module_cosine"], statistics.median(cosines))
                self.assertAlmostEqual(metrics["midpoint_norm"], midpoint)
                for i, values in enumerate((x, y)):
                    norm = math.hypot(*values)
                    self.assertAlmostEqual(metrics["frobenius_norms"][i], norm)
                    self.assertAlmostEqual(metrics["midpoint_norm_ratios"][i], midpoint / norm)

    def test_incompatible_pairs(self):
        for modules, base in ((LEFT, "other"), ({"q": LEFT["q"]}, "example/base"),
                              ({**LEFT, "q": ([[1], [2]], LEFT["q"][1])}, "example/base")):
            write_adapter(self.b, modules, base_model_name_or_path=base)
            check = check_adapters([self.a, self.b])["checks"][-1]
            self.assertEqual(check["severity"], "FAIL")
            self.assertNotIn("global_cosine", check)

    def test_unequal_ranks_and_zero_updates(self):
        write_adapter(self.b, {"q": ([[0, 0, 0]], [[1], [1]]), "v": ([[0, 0]], [[1], [1], [1]])},
                      r=1, lora_alpha=2)
        report = check_adapters([self.a, self.b])
        metrics = report["checks"][-1]
        self.assertIn("ranks", metrics["issues"][0])
        self.assertIsNone(metrics["global_cosine"])
        self.assertIsNone(metrics["median_module_cosine"])
        self.assertEqual(metrics["midpoint_norm_ratios"], [0.5, None])
        json.dumps(report, allow_nan=False)

    def test_cli_exit_status_and_json(self):
        out = self.root / "report.json"
        args = ["adapter-check", str(self.a), "--json-out", str(out)]
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(args + ["--strict"]), 0)
            self.assertEqual(main(args + ["--expected-rank", "32"]), 1)
            write_adapter(self.b, base_model_name_or_path=None)
            compare = args + ["--compare", str(self.b)]
            self.assertEqual(main(compare), 0)
            self.assertEqual(main(compare + ["--strict"]), 1)
            self.assertEqual(json.loads(out.read_text())["overall_status"], "WARN")
            self.planned(base_model="example/base")
            self.assertEqual(main(compare + ["--merge-plan", str(self.plan)] * 2 + ["--strict"]), 0)
            self.assertEqual(main(["adapter-check", str(self.a), str(self.b), str(self.a),
                                   "--json-out", str(out)]), 0)
        self.assertIn("global cosine=1.00000000", stdout.getvalue())
        checks = json.loads(out.read_text())["checks"]
        self.assertEqual(sum(c["rule"] == "AD003" for c in checks), 3)

    def test_perturb_lambda_zero_exact_identity(self):
        dst = self.root / "p0"
        res = perturb_adapter(self.a, dst, lam=0.0, seed=7, compute_cosine=True)
        self.assertEqual(res["relative_l2_change"], 0.0)
        self.assertAlmostEqual(res["global_cosine"], 1.0, places=6)
        self.assertEqual(check_adapters([self.a, dst])["overall_status"], "PASS")

    def test_perturb_deterministic_across_dtypes(self):
        for dtype in ("F32", "F16", "BF16"):
            with self.subTest(dtype=dtype):
                src = write_adapter(self.root / f"src_{dtype}", LEFT, dtype)
                out1 = self.root / f"out1_{dtype}"
                out2 = self.root / f"out2_{dtype}"
                out3 = self.root / f"out3_{dtype}"
                r1 = perturb_adapter(src, out1, lam=0.1, seed=42, compute_cosine=True)
                r2 = perturb_adapter(src, out2, lam=0.1, seed=42, compute_cosine=True)
                r3 = perturb_adapter(src, out3, lam=0.1, seed=43, compute_cosine=True)
                self.assertEqual(r1["output_sha256"], r2["output_sha256"])
                self.assertNotEqual(r1["output_sha256"], r3["output_sha256"])
                self.assertGreater(r1["relative_l2_change"], 0.05)
                self.assertLess(r1["relative_l2_change"], 0.30)
                self.assertGreater(r1["global_cosine"], 0.5)
                self.assertEqual(check_adapters([src, out1])["overall_status"], "PASS")

    def test_perturb_fail_closed_guards(self):
        dst = self.root / "p_guard"
        for bad_lam in (-0.1, 1.5, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                perturb_adapter(self.a, dst, lam=bad_lam, seed=0)
        with self.assertRaises(ValueError):
            perturb_adapter(self.a, dst, lam=0.1, seed=True)
        with self.assertRaises(ValueError):
            perturb_adapter(self.a, self.a, lam=0.1, seed=0)
        perturb_adapter(self.a, dst, lam=0.05, seed=0)
        with self.assertRaises(ValueError):
            perturb_adapter(self.a, dst, lam=0.05, seed=1, overwrite=False)
        res = perturb_adapter(self.a, dst, lam=0.05, seed=1, overwrite=True)
        self.assertEqual(res["seed"], 1)

        # Missing base provenance fails under strict=True
        warn_src = write_adapter(self.root / "warn_src", base_model_name_or_path=None)
        with self.assertRaises(ValueError):
            perturb_adapter(warn_src, self.root / "warn_out", lam=0.01, seed=0, strict=True)
        self.assertEqual(
            perturb_adapter(warn_src, self.root / "warn_out", lam=0.01, seed=0, strict=False)["source_status"],
            "WARN",
        )

    def test_perturb_grid_and_cli(self):
        sweep_dir = self.root / "sweep"
        manifest = self.root / "sweep.json"
        with redirect_stdout(io.StringIO()) as stdout:
            rc = main(
                [
                    "adapter-perturb",
                    str(self.a),
                    "-o",
                    str(sweep_dir),
                    "--lam",
                    "0.0",
                    "0.01",
                    "0.1",
                    "--seed",
                    "0",
                    "1",
                    "--cosine",
                    "--json-out",
                    str(manifest),
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIn("TRACEVET :: ADAPTER PERTURB  [OK] (6 variants)", stdout.getvalue())
        data = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(data["count"], 6)
        self.assertEqual(len({r["output_dir"] for r in data["runs"]}), 6)
        for run in data["runs"]:
            out_dir = Path(run["output_dir"])
            self.assertEqual(check_adapters([self.a, out_dir])["overall_status"], "PASS")
            if run["lam"] == 0.0:
                self.assertEqual(run["relative_l2_change"], 0.0)
                self.assertAlmostEqual(run["global_cosine"], 1.0, places=6)

        # CLI returns exit code 1 on invalid lambda or duplicate grid entries
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(["adapter-perturb", str(self.a), "-o", str(self.root / "bad"), "--lam", "2.0"]),
                1,
            )
            self.assertEqual(
                main(["adapter-perturb", str(self.a), "-o", str(self.root / "dup"), "--lam", "0.01", "1e-2"]),
                1,
            )

        # Standalone safetensors with non-standard config filename
        standalone_w = self.root / "custom_weights.safetensors"
        standalone_c = self.root / "custom_cfg.json"
        standalone_w.write_bytes((self.a / "adapter_model.safetensors").read_bytes())
        standalone_c.write_bytes((self.a / "adapter_config.json").read_bytes())
        standalone_out = self.root / "standalone_out"
        with redirect_stdout(io.StringIO()):
            rc = main(
                [
                    "adapter-perturb",
                    str(standalone_w),
                    "--config",
                    str(standalone_c),
                    "-o",
                    str(standalone_out),
                    "--lam",
                    "0.05",
                    "--seed",
                    "3",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(check_adapters([self.a, standalone_out])["overall_status"], "PASS")


def write_mlx_adapter(path, modules=LEFT, dtype="F32", edit=None, **overrides):
    """Write a native mlx-lm LoRA adapter (adapters.safetensors + lora_parameters).

    `modules` uses the same PEFT-oriented (A=(r, in), B=(out, r)) test fixtures and
    transposes them to MLX layout: lora_a=(in, r), lora_b=(r, out), where
    delta = scale * (lora_b.T @ lora_a.T) == scale * (B @ A).
    """
    path.mkdir(exist_ok=True)
    config = dict(
        model="mlx-community/example-4bit",
        fine_tune_type="lora",
        num_layers=2,
        lora_parameters=dict(rank=2, dropout=0.0, scale=2.0),
    )
    config.update(overrides)
    (path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    header = {}
    body = bytearray()
    for module, (a_peft, b_peft) in modules.items():
        lora_a = [list(col) for col in zip(*a_peft)]  # (in, r)
        lora_b = [list(col) for col in zip(*b_peft)]  # (r, out)
        for side, matrix in (("a", lora_a), ("b", lora_b)):
            start = len(body)
            for row in matrix:
                for value in row:
                    raw = struct.pack("<e" if dtype == "F16" else "<f", value)
                    body.extend(raw[2:] if dtype == "BF16" else raw)
            header[f"{module}.lora_{side}"] = dict(
                dtype=dtype, shape=[len(matrix), len(matrix[0])], data_offsets=[start, len(body)]
            )
    if edit:
        edit(header)
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    (path / "adapters.safetensors").write_bytes(struct.pack("<Q", len(data)) + data + body)
    return path


class TestMlxLoraAdapters(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = write_mlx_adapter(self.root / "mlx_a")
        self.b = self.root / "mlx_b"
        self.plan = self.root / "mlx_plan.json"

    def test_mlx_clean_plan_and_geometry_matches_dense_products(self):
        for dtype in ("F32", "F16", "BF16"):
            with self.subTest(dtype=dtype):
                a_dir = write_mlx_adapter(self.root / f"a_{dtype}", LEFT, dtype, lora_parameters=dict(rank=2, scale=4.0))
                b_dir = write_mlx_adapter(self.root / f"b_{dtype}", RIGHT, dtype, lora_parameters=dict(rank=2, scale=1.5))
                w_a = a_dir / "adapters.safetensors"
                plan_a = self.root / f"plan_{dtype}.json"
                plan_a.write_text(
                    json.dumps(
                        dict(
                            adapter_format="mlx_lora",
                            adapter_filename="adapters.safetensors",
                            mlx_repo="mlx-community/example-4bit",
                            num_layers=2,
                            lora_parameters=dict(rank=2, scale=4.0),
                            adapter_sha256=hashlib.sha256(w_a.read_bytes()).hexdigest(),
                            adapter_bytes=w_a.stat().st_size,
                        )
                    ),
                    encoding="utf-8",
                )
                report = check_adapters([a_dir, b_dir], merge_plans=[plan_a], expected_rank=2)
                self.assertEqual(report["checks"][0]["adapter_format"], "mlx_lora")
                self.assertEqual(report["checks"][0]["severity"], "PASS")
                self.assertEqual(report["checks"][1]["severity"], "PASS")
                metrics = report["checks"][-1]
                self.assertEqual((metrics["rule"], metrics["severity"]), ("AD003", "WARN"))  # different scales
                x, y, cosines = [], [], []
                for key in LEFT:
                    da = dense(LEFT[key], 4.0)
                    db = dense(RIGHT[key], 1.5)
                    x.extend(da)
                    y.extend(db)
                    cosines.append(cosine(da, db))
                midpoint = math.hypot(*[(u + v) / 2 for u, v in zip(x, y)])
                self.assertAlmostEqual(metrics["global_cosine"], cosine(x, y), places=5)
                self.assertAlmostEqual(metrics["median_module_cosine"], statistics.median(cosines), places=5)
                self.assertAlmostEqual(metrics["midpoint_norm"], midpoint, places=4)
                for i, values in enumerate((x, y)):
                    self.assertAlmostEqual(metrics["frobenius_norms"][i], math.hypot(*values), places=4)

    def test_mlx_fail_closed_guards(self):
        # Unsupported fine_tune_type
        bad_ft = write_mlx_adapter(self.root / "bad_ft", fine_tune_type="dora")
        self.assertEqual(check_adapters([bad_ft])["overall_status"], "FAIL")

        # Ambiguous config mixing PEFT r and MLX lora_parameters
        mixed = write_mlx_adapter(self.root / "mixed", r=2)
        self.assertEqual(check_adapters([mixed])["overall_status"], "FAIL")

        # Ambiguous directory containing both adapter_model.safetensors and adapters.safetensors
        ambig = write_mlx_adapter(self.root / "ambig")
        (ambig / "adapter_model.safetensors").write_bytes((ambig / "adapters.safetensors").read_bytes())
        self.assertEqual(check_adapters([ambig])["overall_status"], "FAIL")

        # Plan mismatch on mlx_repo, num_layers, lora_parameters.scale, adapter_format
        for bad_plan in (
            dict(adapter_format="peft_fuse"),
            dict(adapter_format="mlx_lora", mlx_repo="other/model"),
            dict(adapter_format="mlx_lora", num_layers=16),
            dict(adapter_format="mlx_lora", lora_parameters=dict(rank=2, scale=16.0)),
            dict(adapter_format="mlx_lora", adapter_filename="adapter_model.safetensors"),
        ):
            self.plan.write_text(json.dumps(bad_plan), encoding="utf-8")
            self.assertEqual(check_adapters([self.a], merge_plans=[self.plan])["overall_status"], "FAIL")

        # Cross-format comparison fails closed
        peft_dir = write_adapter(self.root / "peft_dir", base_model_name_or_path="mlx-community/example-4bit")
        comp = check_adapters([self.a, peft_dir])["checks"][-1]
        self.assertEqual((comp["rule"], comp["severity"]), ("AD003", "FAIL"))

    def test_mlx_perturb_preserves_format_and_passes_check(self):
        out_dir = self.root / "mlx_pert"
        res = perturb_adapter(self.a, out_dir, lam=0.1, seed=7, compute_cosine=True, strict=True)
        self.assertEqual(res["adapter_format"], "mlx_lora")
        self.assertEqual(Path(res["output_weights"]).name, "adapters.safetensors")
        self.assertTrue((out_dir / "adapters.safetensors").is_file())
        self.assertFalse((out_dir / "adapter_model.safetensors").exists())
        self.assertGreater(res["global_cosine"], 0.5)
        self.assertEqual(check_adapters([self.a, out_dir])["overall_status"], "PASS")

        # CLI smoke check on MLX adapter directory
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(["adapter-check", str(self.a), "--compare", str(out_dir), "--strict"]), 0)
        self.assertIn("format=mlx_lora", stdout.getvalue())
        self.assertIn("alpha=n/a effective_scale=2.0", stdout.getvalue())
