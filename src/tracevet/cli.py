"""CLI entrypoint for `tracevet` (`adapter-check`, `adapter-perturb`, `lint`, `scrub`, `qualify`, `ingest`, `compile`, `init`, `gate`, `hook-guard`, `lint-staged`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .compiler import compile_from_traces
from .ingest import ingest_local_traces
from .linter import lint_dataset
from .project import (
    DEFAULT_CONFIG_NAME,
    find_project_config,
    handle_hook_guard,
    init_project,
    lint_staged_files,
    render_gate_terminal,
    run_gate,
)
from .qualifier import (
    build_adversarial_challenge_briefs,
    load_control_suite,
    load_predictions,
    qualify_verifier,
    run_command_verifier,
)
from .reporters import (
    render_adapter_terminal,
    render_lint_terminal,
    render_perturb_terminal,
    render_qualify_terminal,
)
from .scrubber import scrub_dataset


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tracevet",
        description="Zero-dependency pre-flight trace linter, scrubber, harness ingester, and verifier qualification CLI.",
    )
    p.add_argument("--version", action="version", version=f"tracevet {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # lint
    p_lint = sub.add_parser("lint", help="Run TL001-TL008 pre-flight checks on a trace/eval/fine-tuning dataset")
    p_lint.add_argument("dataset", type=Path, help="Primary trace/dataset file (JSONL, JSON, OTLP)")
    p_lint.add_argument("--holdout", type=Path, nargs="*", default=[], help="Holdout/OOD files to check for contamination")
    p_lint.add_argument("--group-keys", nargs="*", default=None, help="Extra metadata keys to enforce as disjoint between train and holdouts (TL004)")
    p_lint.add_argument("--text-field", default=None, help="Explicit text field name")
    p_lint.add_argument("--label-field", default=None, help="Explicit label field name")
    p_lint.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path")
    p_lint.add_argument("--strict", action="store_true", help="Exit non-zero on WARN as well as FAIL")

    adapter = sub.add_parser("adapter-check", help="Check PEFT and MLX-LoRA integrity, scale and update geometry")
    adapter.add_argument("adapters", type=Path, nargs="+", help="Directories or .safetensors files optionally followed by adapter_config.json")
    adapter.add_argument("--compare", type=Path, nargs="+", default=[], help="Additional adapters to compare")
    adapter.add_argument("--merge-plan", type=Path, action="append", default=[], help="Repeat in adapter order")
    adapter.add_argument("--expected-rank", type=int, help="Require this rank for every adapter")
    adapter.add_argument("--json-out", type=Path, help="Write JSON report to path")
    adapter.add_argument("--strict", action="store_true", help="Exit non-zero on WARN as well as FAIL")

    perturb = sub.add_parser(
        "adapter-perturb",
        help="Generate deterministic norm-matched Gaussian-perturbed LoRA copies for basin-width / stability probes",
    )
    perturb.add_argument("adapter", type=Path, help="Source PEFT or MLX-LoRA adapter directory or .safetensors file")
    perturb.add_argument("--config", type=Path, default=None, help="Explicit adapter_config.json path when source is a standalone .safetensors file")
    perturb.add_argument("-o", "--out", type=Path, required=True, help="Output directory (single variant) or root directory (multi-lam/seed sweep)")
    perturb.add_argument("--lam", type=float, nargs="+", required=True, help="Perturbation fraction(s) in [0, 1] for T(lam) = (1 - lam) * T + lam * R")
    perturb.add_argument("--seed", type=int, nargs="+", default=[0], help="Random seed(s) for deterministic Gaussian draws (default: 0)")
    perturb.add_argument("--expected-rank", type=int, default=None, help="Require this rank on the source adapter")
    perturb.add_argument("--merge-plan", type=Path, default=None, help="Optional merge plan JSON to validate source provenance/hashes before perturbing")
    perturb.add_argument("--cosine", action="store_true", help="Also compute exact scaled-update AD003 cosine vs. source")
    perturb.add_argument("--overwrite", action="store_true", help="Allow overwriting existing files in --out")
    perturb.add_argument("--strict", action="store_true", help="Fail if source adapter emits AD001/AD002 warnings")
    perturb.add_argument("--json-out", type=Path, default=None, help="Write perturbation manifest JSON to path")

    # scrub
    p_scrub = sub.add_parser("scrub", help="Deterministically scrub leaky ref tags, duplicates, and holdout overlaps with a SHA-256 receipt")
    p_scrub.add_argument("dataset", type=Path, help="Source trace/dataset file")
    p_scrub.add_argument("-o", "--out", type=Path, required=True, help="Cleaned JSONL output path")
    p_scrub.add_argument("--no-strip-ref-tags", action="store_true", help="Do not strip [Ref ...] / (id_tag) patterns")
    p_scrub.add_argument("--no-dedupe", action="store_true", help="Do not remove exact (text + image_sha256) duplicates")
    p_scrub.add_argument("--drop-holdout-overlap", type=Path, nargs="*", default=[], help="Drop rows exactly overlapping these holdout files")
    p_scrub.add_argument("--text-field", default=None)
    p_scrub.add_argument("--label-field", default=None)

    # qualify
    p_qual = sub.add_parser("qualify", help="Run VQ001-VQ006 verifier qualification against a 5-control suite")
    p_qual.add_argument("suite", type=Path, help="Control suite JSON file")
    p_qual.add_argument("--verifier-id", default="custom-verifier", help="Identifier pinned into the admission receipt")
    mode = p_qual.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cmd", help="Executable verifier command reading one control JSON on stdin and returning verdict JSON")
    mode.add_argument("--predictions", type=Path, help="Pre-recorded predictions JSON/JSONL file")
    mode.add_argument("--emit-challenges", action="store_true", help="Emit false-credit & false-rejection red-team challenger briefs")
    p_qual.add_argument("--repeats", type=int, default=1, help="Number of repeated executions per control (--cmd mode)")
    p_qual.add_argument("--max-false-credit", type=float, default=0.0, help="Maximum allowed false-credit rate (default 0.0)")
    p_qual.add_argument("--max-unsupported-pass", type=float, default=0.0, help="Maximum allowed unsupported-pass rate on incomplete traces (default 0.0)")
    p_qual.add_argument("--max-false-reject", type=float, default=0.05, help="Maximum allowed false-rejection rate on known_good controls (default 0.05)")
    p_qual.add_argument("--max-flip-rate", type=float, default=0.05, help="Maximum allowed repeatability/order flip rate (default 0.05)")
    p_qual.add_argument("--json-out", type=Path, default=None, help="Write qualification receipt JSON to path")

    # ingest
    p_ing = sub.add_parser("ingest", help="Ingest local Claude Code and/or Codex CLI session logs into normalized JSONL")
    p_ing.add_argument("-o", "--out", type=Path, required=True, help="Output JSONL path")
    p_ing.add_argument("--harness", choices=("auto", "claude-code", "codex"), default="auto", help="Which local harness logs to scan")
    p_ing.add_argument("--dir", type=Path, default=None, help="Override directory to scan instead of default ~/.claude or ~/.codex")
    p_ing.add_argument("--limit", type=int, default=100, help="Maximum sessions to ingest (newest first)")
    p_ing.add_argument("--no-redact-paths", action="store_true", help="Keep raw local home paths instead of redacting to ~")

    # compile
    p_comp = sub.add_parser("compile", help="Lint-gated compiler to Promptfoo YAML, Tinker JSONL, or 5-control scaffolds")
    p_comp.add_argument("dataset", type=Path, help="Source trace/dataset file")
    p_comp.add_argument("--to", choices=("promptfoo", "tinker", "controls"), required=True, help="Target output format")
    p_comp.add_argument("-o", "--out", type=Path, required=True, help="Output file path")
    p_comp.add_argument("--allow-failing", action="store_true", help="Compile even if pre-flight lint fails")
    p_comp.add_argument("--max-cases", type=int, default=50, help="Max cases for Promptfoo export")
    p_comp.add_argument("--system-prompt", default="", help="Optional system prompt for Tinker chat JSONL")
    p_comp.add_argument("--text-field", default=None)
    p_comp.add_argument("--label-field", default=None)

    # init
    p_init = sub.add_parser("init", help="Scaffold project-local .tracevet.json config and optional hooks (claude, antigravity, git)")
    p_init.add_argument("--dir", type=Path, default=Path("."), help="Project root directory (default: current directory)")
    p_init.add_argument("--hooks", default="", help="Comma-separated hooks to install: claude,antigravity,git")
    p_init.add_argument("--tracevet-bin", default="tracevet", help="Executable command written into installed hooks (default: tracevet)")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing .tracevet.json")

    # gate
    p_gate = sub.add_parser("gate", help="Run or verify SHA-256 receipts for every dataset and verifier in .tracevet.json")
    p_gate.add_argument("--config", type=Path, default=None, help=f"Path to {DEFAULT_CONFIG_NAME} (auto-discovered upwards by default)")
    p_gate.add_argument("--check-only", action="store_true", help="Fast (<50ms) verification of existing SHA-256 receipts without re-running lint/qualify")
    p_gate.add_argument("--strict", action="store_true", help="Fail on WARN as well as FAIL across all datasets")
    p_gate.add_argument("--json-out", type=Path, default=None, help="Write gate summary JSON to path")

    # hook-guard
    p_hook = sub.add_parser("hook-guard", help="Fast PreToolUse stdin/stdout guard for Claude Code and Antigravity hooks")
    p_hook.add_argument("--config", type=Path, default=None, help=f"Optional explicit path to {DEFAULT_CONFIG_NAME}")

    # lint-staged
    p_staged = sub.add_parser("lint-staged", help="Lint specific files (e.g. from git pre-commit / pre-commit-hooks.yaml) honoring .tracevet.json")
    p_staged.add_argument("files", type=Path, nargs="+", help="Dataset/trace files to lint")
    p_staged.add_argument("--config", type=Path, default=None, help=f"Optional explicit path to {DEFAULT_CONFIG_NAME}")
    p_staged.add_argument("--strict", action="store_true", help="Fail on WARN as well as FAIL")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "adapter-perturb":
        from .adapters import perturb_adapter_grid

        try:
            report = perturb_adapter_grid(
                args.adapter,
                args.out,
                lambdas=args.lam,
                seeds=args.seed,
                config_path=args.config,
                expected_rank=args.expected_rank,
                merge_plan=args.merge_plan,
                overwrite=args.overwrite,
                compute_cosine=args.cosine,
                strict=args.strict,
            )
        except ValueError as exc:
            print(f"[FAIL] {exc}", file=sys.stderr)
            return 1
        print(render_perturb_terminal(report))
        if args.json_out:
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved JSON manifest -> {args.json_out}")
        return 0

    if args.command == "adapter-check":
        from .adapters import check_adapters

        paths = args.adapters + args.compare
        try:
            report = check_adapters(paths, merge_plans=args.merge_plan, expected_rank=args.expected_rank)
        except ValueError as exc:
            parser.error(str(exc))
        print(render_adapter_terminal(report))
    elif args.command == "lint":
        report = lint_dataset(
            args.dataset,
            holdout_paths=args.holdout,
            text_field=args.text_field,
            label_field=args.label_field,
            group_keys=args.group_keys,
        )
        print(render_lint_terminal(report))

    if args.command in ("adapter-check", "lint"):
        if args.json_out:
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved JSON report -> {args.json_out}")
        if report["overall_status"] == "FAIL":
            return 1
        if args.strict and report["overall_status"] == "WARN":
            return 1
        return 0

    if args.command == "scrub":
        receipt = scrub_dataset(
            dataset_path=args.dataset,
            out_path=args.out,
            strip_ref_tags=not args.no_strip_ref_tags,
            dedupe=not args.no_dedupe,
            drop_holdouts=args.drop_holdout_overlap,
            text_field=args.text_field,
            label_field=args.label_field,
        )
        c = receipt["counts"]
        print(
            f"[OK] Scrubbed {c['input_rows']} -> {c['output_rows']} rows | "
            f"tags_stripped={c['total_tags_stripped']} (rows={c['rows_with_tags_stripped']}) | "
            f"dropped_dupes={c['dropped_exact_duplicates']} | "
            f"dropped_holdout_overlaps={c['dropped_holdout_overlaps']}"
        )
        print(f"Output:  {receipt['output']} (sha256={receipt['output_sha256'][:16]}...)")
        print(f"Receipt: {receipt['receipt_path']}")
        return 0

    if args.command == "qualify":
        suite = load_control_suite(args.suite)
        if args.emit_challenges:
            briefs = build_adversarial_challenge_briefs(suite, verifier_id=args.verifier_id)
            out_txt = json.dumps(briefs, indent=2, ensure_ascii=False)
            if args.json_out:
                args.json_out.write_text(out_txt + "\n", encoding="utf-8")
                print(f"Wrote adversarial challenger briefs -> {args.json_out}")
            else:
                print(out_txt)
            return 0

        if args.cmd:
            observations = run_command_verifier(suite["controls"], cmd=args.cmd, repeats=args.repeats)
        else:
            observations = load_predictions(args.predictions)

        report = qualify_verifier(
            suite=suite,
            observations=observations,
            verifier_id=args.verifier_id,
            max_false_credit=args.max_false_credit,
            max_unsupported_pass=args.max_unsupported_pass,
            max_false_reject=args.max_false_reject,
            max_flip_rate=args.max_flip_rate,
        )
        print(render_qualify_terminal(report))
        if args.json_out:
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved qualification receipt -> {args.json_out}")
        return 0 if report["admitted"] else 1

    if args.command == "ingest":
        summary = ingest_local_traces(
            out_path=args.out,
            harness=args.harness,
            source_dir=args.dir,
            limit=args.limit,
            redact_paths=not args.no_redact_paths,
        )
        print(
            f"[OK] Ingested {summary['ingested_sessions']} sessions "
            f"(scanned {summary['scanned_files']} files, by_harness={summary['by_harness']}) -> {summary['output']}"
        )
        return 0

    if args.command == "compile":
        res = compile_from_traces(
            dataset_path=args.dataset,
            out_path=args.out,
            fmt=args.to,
            allow_failing_lint=args.allow_failing,
            text_field=args.text_field,
            label_field=args.label_field,
            max_cases=args.max_cases,
            system_prompt=args.system_prompt,
        )
        if res["blocked_by_lint"]:
            print(f"[BLOCKED] Pre-flight lint FAILED on rules: {', '.join(res['failing_rules'])}")
            print("Run `tracevet scrub` first or pass --allow-failing to override.")
            return 1
        print(f"[OK] Compiled {res['result']['written']} items ({res['result']['format']}) -> {res['result']['path']}")
        return 0

    if args.command == "init":
        hook_list = [h.strip() for h in args.hooks.split(",") if h.strip()]
        res = init_project(
            args.dir,
            hooks=hook_list,
            force=args.force,
            tracevet_bin=args.tracevet_bin,
        )
        action = "Created" if res["created_config"] else "Kept existing"
        print(
            f"[OK] {action} {res['config_path']} "
            f"(datasets={res['datasets_configured']}, discovered_suites={len(res['discovered_control_suites'])})"
        )
        for hname, hpath in res["installed_hooks"].items():
            print(f"  [HOOK] {hname} -> {hpath}")
        for hname, herr in res["hook_errors"].items():
            print(f"  [ERR]  {hname}: {herr}", file=sys.stderr)
        return 1 if res["hook_errors"] else 0

    if args.command == "gate":
        cfg_p = find_project_config(config_path=args.config)
        if cfg_p is None:
            print(f"[FAIL] No {DEFAULT_CONFIG_NAME} found. Run `tracevet init` first.", file=sys.stderr)
            return 1
        summary = run_gate(
            cfg_p,
            check_only=args.check_only,
            strict_override=True if args.strict else None,
        )
        print(render_gate_terminal(summary))
        if args.json_out:
            args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved gate summary -> {args.json_out}")
        return 0 if summary["passed"] else 1

    if args.command == "hook-guard":
        stdin_text = sys.stdin.read()
        rc, out_txt = handle_hook_guard(stdin_text, config_path=args.config)
        if out_txt:
            print(out_txt)
        return rc

    if args.command == "lint-staged":
        res = lint_staged_files(args.files, config_path=args.config, strict=args.strict)
        for item in res["checked"]:
            tag = "PASS" if item["ok"] else "FAIL"
            print(f"[{tag}] {item['file']} ({item['status']})")
        if not res["passed"]:
            for fail in res["failed"]:
                print(render_lint_terminal(fail["report"]), file=sys.stderr)
            return 1
        return 0

    return 2
