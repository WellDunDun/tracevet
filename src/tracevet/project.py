"""Project-level configuration, SHA-256 receipt gating, scaffolding (`init`), and PreToolUse hook guards.

Pure Python 3.10+ stdlib (zero dependencies).

Config file: `.tracevet.json` at the project root.
Commands supported:
  - `tracevet init`: auto-detect datasets/verifiers, write `.tracevet.json`, and wire optional project-local hooks.
  - `tracevet gate`: run or verify SHA-256 receipts for every declared dataset (`TL001`-`TL006`) & verifier (`VQ001`-`VQ006`).
  - `tracevet hook-guard`: fast (<50ms) `PreToolUse` guard supporting both Claude Code and Antigravity JSON contracts.
  - `tracevet lint-staged`: lint specific files (e.g. git pre-commit / `.pre-commit-hooks.yaml`) honoring `.tracevet.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .linter import lint_dataset
from .qualifier import (
    load_control_suite,
    load_predictions,
    qualify_verifier,
    run_command_verifier,
    suite_content_hash,
)

DEFAULT_CONFIG_NAME = ".tracevet.json"
DEFAULT_RECEIPT_DIR = ".tracevet/receipts"

DEFAULT_GUARDED_PATTERNS = [
    r"\b(train|finetune|fine_tune|sft|dpo|grpo|rl_train)\b",
    r"\b(firectl|fireworks|tinker)\b.*\b(train|sft|rl|dpo|job|upload|create)\b",
]

SKIP_SCAN_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".tracevet",
    "dist",
    "build",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_project_config(start: Path | None = None, config_path: Path | None = None) -> Path | None:
    if config_path is not None:
        return config_path if config_path.exists() else None
    cur = (start or Path.cwd()).resolve()
    for parent in (cur, *cur.parents):
        cand = parent / DEFAULT_CONFIG_NAME
        if cand.exists():
            return cand
    return None


def load_project_config(config_path: Path) -> dict[str, Any]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{config_path} must be a JSON object.")
    return data


def _resolve_rel(root: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (root / p)


def _safe_slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_") or "item"


def _dataset_fingerprint(root: Path, ds: dict[str, Any], global_strict: bool) -> dict[str, Any]:
    ds_path = _resolve_rel(root, ds["path"])
    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {ds['path']}")
    holdouts = []
    for hp in ds.get("holdouts", []):
        hpath = _resolve_rel(root, hp)
        if not hpath.exists():
            raise FileNotFoundError(f"Holdout file not found: {hp}")
        holdouts.append({"path": hp, "sha256": sha256_file(hpath)})
    strict = bool(ds.get("strict", global_strict))
    payload = {
        "name": ds.get("name") or ds["path"],
        "path": ds["path"],
        "dataset_sha256": sha256_file(ds_path),
        "holdouts": sorted(holdouts, key=lambda x: x["path"]),
        "text_field": ds.get("text_field"),
        "label_field": ds.get("label_field"),
        "group_keys": list(ds.get("group_keys") or []),
        "strict": strict,
    }
    payload["fingerprint_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return payload


def _verifier_fingerprint(root: Path, vf: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    suite_path = _resolve_rel(root, vf["suite"])
    if not suite_path.exists():
        raise FileNotFoundError(f"Verifier control suite not found: {vf['suite']}")
    suite = load_control_suite(suite_path)
    vid = str(vf.get("verifier_id") or vf.get("name") or suite_path.stem)
    s_hash = suite_content_hash(suite, vid)
    pred_sha = None
    if vf.get("predictions"):
        pred_path = _resolve_rel(root, vf["predictions"])
        if not pred_path.exists():
            raise FileNotFoundError(f"Verifier predictions file not found: {vf['predictions']}")
        pred_sha = sha256_file(pred_path)
    payload = {
        "name": vf.get("name") or vid,
        "verifier_id": vid,
        "suite": vf["suite"],
        "suite_sha256": s_hash,
        "cmd": vf.get("cmd"),
        "predictions": vf.get("predictions"),
        "predictions_sha256": pred_sha,
        "repeats": int(vf.get("repeats", 1)),
        "max_false_credit": float(vf.get("max_false_credit", 0.0)),
        "max_unsupported_pass": float(vf.get("max_unsupported_pass", 0.0)),
        "max_false_reject": float(vf.get("max_false_reject", 0.05)),
        "max_flip_rate": float(vf.get("max_flip_rate", 0.05)),
    }
    payload["fingerprint_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return payload, suite


def run_gate(
    config_path: Path,
    *,
    check_only: bool = False,
    strict_override: bool | None = None,
) -> dict[str, Any]:
    """Run or verify SHA-256 receipts for all datasets and verifiers in `.tracevet.json`."""
    config_path = config_path.resolve()
    root = config_path.parent
    cfg = load_project_config(config_path)
    global_strict = bool(cfg.get("strict", False)) if strict_override is None else bool(strict_override)
    receipt_dir = _resolve_rel(root, cfg.get("receipt_dir", DEFAULT_RECEIPT_DIR))
    if not check_only:
        receipt_dir.mkdir(parents=True, exist_ok=True)

    dataset_results: list[dict[str, Any]] = []
    verifier_results: list[dict[str, Any]] = []
    failures: list[str] = []

    for ds in cfg.get("datasets", []):
        name = str(ds.get("name") or ds["path"])
        slug = _safe_slug(name)
        rpath = receipt_dir / f"lint_{slug}.receipt.json"
        try:
            fp = _dataset_fingerprint(root, ds, global_strict)
        except FileNotFoundError as exc:
            msg = f"dataset '{name}': {exc}"
            failures.append(msg)
            dataset_results.append({"name": name, "status": "FAIL", "reason": str(exc)})
            continue

        if check_only:
            if not rpath.exists():
                msg = f"dataset '{name}': missing lint receipt ({rpath.name}) — run `tracevet gate`"
                failures.append(msg)
                dataset_results.append({"name": name, "status": "MISSING", "reason": msg})
                continue
            rec = json.loads(rpath.read_text(encoding="utf-8"))
            if rec.get("fingerprint_sha256") != fp["fingerprint_sha256"]:
                msg = f"dataset '{name}': content/config drifted since last lint receipt — re-run `tracevet gate`"
                failures.append(msg)
                dataset_results.append({"name": name, "status": "STALE", "reason": msg})
                continue
            st = rec.get("overall_status", "FAIL")
            passed = (st == "PASS") or (st == "WARN" and not fp["strict"])
            if not passed:
                msg = f"dataset '{name}': lint status is {st} (strict={fp['strict']})"
                failures.append(msg)
            dataset_results.append({
                "name": name,
                "status": "PASS" if passed else "FAIL",
                "overall_status": st,
                "receipt": str(rpath),
            })
        else:
            ds_path = _resolve_rel(root, ds["path"])
            holdout_paths = [_resolve_rel(root, hp) for hp in ds.get("holdouts", [])]
            report = lint_dataset(
                ds_path,
                holdout_paths=holdout_paths,
                text_field=ds.get("text_field"),
                label_field=ds.get("label_field"),
                group_keys=ds.get("group_keys"),
            )
            st = report["overall_status"]
            passed = (st == "PASS") or (st == "WARN" and not fp["strict"])
            receipt = {
                "kind": "tracevet_lint_receipt",
                "name": name,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "overall_status": st,
                "passed": passed,
                "fingerprint_sha256": fp["fingerprint_sha256"],
                "fingerprint": fp,
                "report": report,
            }
            rpath.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            if not passed:
                failing = [c["rule"] for c in report["checks"] if c["severity"] == "FAIL" or (fp["strict"] and c["severity"] == "WARN")]
                failures.append(f"dataset '{name}': lint {st} on {', '.join(failing)}")
            dataset_results.append({
                "name": name,
                "status": "PASS" if passed else "FAIL",
                "overall_status": st,
                "receipt": str(rpath),
            })

    for vf in cfg.get("verifiers", []):
        name = str(vf.get("name") or vf.get("verifier_id") or vf["suite"])
        slug = _safe_slug(name)
        rpath = receipt_dir / f"qualify_{slug}.receipt.json"
        try:
            fp, suite = _verifier_fingerprint(root, vf)
        except Exception as exc:
            msg = f"verifier '{name}': {exc}"
            failures.append(msg)
            verifier_results.append({"name": name, "status": "FAIL", "reason": str(exc)})
            continue

        if check_only:
            if not rpath.exists():
                msg = f"verifier '{name}': missing qualification receipt ({rpath.name}) — run `tracevet gate`"
                failures.append(msg)
                verifier_results.append({"name": name, "status": "MISSING", "reason": msg})
                continue
            rec = json.loads(rpath.read_text(encoding="utf-8"))
            if rec.get("fingerprint_sha256") != fp["fingerprint_sha256"]:
                msg = f"verifier '{name}': control suite/predictions/cmd changed since last qualification — re-run `tracevet gate`"
                failures.append(msg)
                verifier_results.append({"name": name, "status": "STALE", "reason": msg})
                continue
            admitted = bool(rec.get("admitted", False))
            if not admitted:
                msg = f"verifier '{name}': NOT admitted (overall_status={rec.get('overall_status')})"
                failures.append(msg)
            verifier_results.append({
                "name": name,
                "status": "PASS" if admitted else "FAIL",
                "admitted": admitted,
                "receipt": str(rpath),
            })
        else:
            if vf.get("cmd"):
                # Run command from project root so relative paths work cleanly
                orig_cwd = os.getcwd()
                try:
                    os.chdir(root)
                    observations = run_command_verifier(
                        suite["controls"],
                        cmd=str(vf["cmd"]),
                        repeats=fp["repeats"],
                    )
                finally:
                    os.chdir(orig_cwd)
            elif vf.get("predictions"):
                observations = load_predictions(_resolve_rel(root, vf["predictions"]))
            else:
                msg = f"verifier '{name}': must specify either 'cmd' or 'predictions' in {DEFAULT_CONFIG_NAME}"
                failures.append(msg)
                verifier_results.append({"name": name, "status": "FAIL", "reason": msg})
                continue

            report = qualify_verifier(
                suite=suite,
                observations=observations,
                verifier_id=fp["verifier_id"],
                max_false_credit=fp["max_false_credit"],
                max_unsupported_pass=fp["max_unsupported_pass"],
                max_false_reject=fp["max_false_reject"],
                max_flip_rate=fp["max_flip_rate"],
            )
            admitted = bool(report["admitted"])
            receipt = {
                "kind": "tracevet_qualify_receipt",
                "name": name,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "admitted": admitted,
                "overall_status": report["overall_status"],
                "fingerprint_sha256": fp["fingerprint_sha256"],
                "fingerprint": fp,
                "report": report,
            }
            rpath.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            if not admitted:
                failing = [c["rule"] for c in report["checks"] if c["severity"] == "FAIL"]
                failures.append(f"verifier '{name}': REJECTED on {', '.join(failing)}")
            verifier_results.append({
                "name": name,
                "status": "PASS" if admitted else "FAIL",
                "admitted": admitted,
                "receipt": str(rpath),
            })

    summary = {
        "kind": "tracevet_gate_summary",
        "config": str(config_path),
        "check_only": check_only,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": len(failures) == 0,
        "datasets": dataset_results,
        "verifiers": verifier_results,
        "failures": failures,
    }
    if not check_only:
        (receipt_dir / "gate_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def require_gate(config_path: Path | str | None = None, *, strict: bool | None = None) -> dict[str, Any]:
    """Programmatic Python gate for training/eval entrypoints.

    Raises RuntimeError unless every dataset and verifier in `.tracevet.json`
    has a fresh, passing SHA-256 receipt.
    """
    cfg_p = find_project_config(config_path=Path(config_path) if config_path else None)
    if cfg_p is None:
        raise RuntimeError(f"tracevet gate failed: no {DEFAULT_CONFIG_NAME} found. Run `tracevet init`.")
    res = run_gate(cfg_p, check_only=True, strict_override=strict)
    if not res["passed"]:
        joined = "; ".join(res["failures"])
        raise RuntimeError(f"tracevet gate blocked execution: {joined}")
    return res


def render_gate_terminal(summary: dict[str, Any]) -> str:
    mode = "CHECK-ONLY" if summary["check_only"] else "RUN"
    status = "PASS" if summary["passed"] else "FAIL"
    lines = [
        "=" * 78,
        f"TRACEVET :: PROJECT GATE ({mode})  [{status}]",
        f"Config: {summary['config']}",
        "=" * 78,
    ]
    if summary["datasets"]:
        lines.append(f"\nDatasets ({len(summary['datasets'])}):")
        for d in summary["datasets"]:
            extra = d.get("overall_status") or d.get("reason", "")
            lines.append(f"  [{d['status']:<7}] {d['name']} ({extra})")
    if summary["verifiers"]:
        lines.append(f"\nVerifiers ({len(summary['verifiers'])}):")
        for v in summary["verifiers"]:
            extra = f"admitted={v['admitted']}" if "admitted" in v else v.get("reason", "")
            lines.append(f"  [{v['status']:<7}] {v['name']} ({extra})")
    if not summary["datasets"] and not summary["verifiers"]:
        lines.append("\nNo datasets or verifiers configured yet. Add entries to .tracevet.json.")
    if summary["failures"]:
        lines.append("\nFailures:")
        for f in summary["failures"]:
            lines.append(f"  - {f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Fast PreToolUse Hook Guard (Claude Code + Antigravity)
# ---------------------------------------------------------------------------
def _extract_hook_command(payload: dict[str, Any]) -> tuple[str, str, Path | None]:
    """Return (harness, command_str, workspace_cwd)."""
    if "toolCall" in payload and isinstance(payload["toolCall"], dict):
        tc = payload["toolCall"]
        args = tc.get("args") or {}
        cmd = str(args.get("CommandLine") or args.get("command") or "")
        cwd_raw = payload.get("cwd") or (payload.get("workspacePaths") or [None])[0]
        return "antigravity", cmd, Path(cwd_raw) if cwd_raw else None
    tool_in = payload.get("tool_input") or {}
    cmd = str(tool_in.get("command") or tool_in.get("CommandLine") or "")
    cwd_raw = payload.get("cwd")
    return "claude", cmd, Path(cwd_raw) if cwd_raw else None


def _format_hook_response(harness: str, *, allow: bool, reason: str = "") -> str:
    if harness == "antigravity":
        obj: dict[str, Any] = {"decision": "allow" if allow else "deny"}
        if not allow and reason:
            obj["reason"] = reason
        return json.dumps(obj)
    # Claude Code PreToolUse JSON output
    if allow:
        return ""
    return json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    })


def handle_hook_guard(stdin_text: str, config_path: Path | None = None) -> tuple[int, str]:
    """Process a PreToolUse JSON stdin payload and return (exit_code, stdout_json)."""
    raw = stdin_text.strip()
    if not raw:
        return 0, ""
    try:
        payload = json.loads(raw)
    except Exception:
        return 0, ""

    harness, cmd, ws_cwd = _extract_hook_command(payload)
    if not cmd.strip():
        return 0, _format_hook_response(harness, allow=True)

    # Never block tracevet itself!
    if re.search(r"(^|[;&|\s])tracevet\b", cmd) or re.search(r"-m\s+tracevet\b", cmd):
        return 0, _format_hook_response(harness, allow=True)

    cfg_p = find_project_config(start=ws_cwd, config_path=config_path)
    if cfg_p is None:
        return 0, _format_hook_response(harness, allow=True)

    cfg = load_project_config(cfg_p)
    patterns = cfg.get("guarded_command_patterns") or []
    matched_pat = None
    for pat in patterns:
        try:
            if re.search(pat, cmd):
                matched_pat = pat
                break
        except re.error:
            continue
    if matched_pat is None:
        return 0, _format_hook_response(harness, allow=True)

    # Guarded command matched! Verify fresh SHA-256 receipts (check_only=True is <50ms)
    res = run_gate(cfg_p, check_only=True)
    if res["passed"]:
        return 0, _format_hook_response(harness, allow=True)

    reason = (
        "tracevet pre-flight gate blocked this guarded command: "
        + "; ".join(res["failures"])
        + f". Run `tracevet gate --config {cfg_p.name}` first."
    )
    return 0, _format_hook_response(harness, allow=False, reason=reason)


# ---------------------------------------------------------------------------
# Project Auto-Discovery & Scaffolding (`tracevet init`)
# ---------------------------------------------------------------------------
def discover_project_candidates(root: Path, *, max_datasets: int = 12, max_suites: int = 6) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan a project directory for likely trace/training JSONL datasets and 5-control suites."""
    root = root.resolve()
    jsonl_files: list[Path] = []
    suite_files: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_SCAN_DIRS and not d.startswith("."))
        dp = Path(dirpath)
        for fn in sorted(filenames):
            fp = dp / fn
            low = fn.lower()
            if low.endswith(".jsonl"):
                # Prioritize data/dataset/train/eval/trace files
                rel = fp.relative_to(root).as_posix()
                if any(k in rel.lower() for k in ("data", "dataset", "train", "dev", "eval", "trace", "sft", "bench")):
                    jsonl_files.append(fp)
            elif low.endswith(".json") and "control" in low:
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and isinstance(data.get("controls"), list):
                        suite_files.append(fp)
                except Exception:
                    pass

    # Group holdouts/dev/test siblings where obvious
    holdout_names = ("dev", "val", "valid", "test", "holdout", "ood")
    trains = [p for p in jsonl_files if not any(tok in p.stem.lower() for tok in holdout_names)]
    holdouts = [p for p in jsonl_files if any(tok in p.stem.lower() for tok in holdout_names)]

    datasets: list[dict[str, Any]] = []
    for p in trains[:max_datasets]:
        rel = p.relative_to(root).as_posix()
        sib_holdouts = [
            h.relative_to(root).as_posix()
            for h in holdouts
            if h.parent == p.parent
        ][:3]
        datasets.append({
            "name": _safe_slug(p.stem),
            "path": rel,
            "holdouts": sib_holdouts,
            "text_field": None,
            "label_field": None,
            "strict": False,
        })

    verifiers: list[dict[str, Any]] = []
    for sp in suite_files[:max_suites]:
        rel = sp.relative_to(root).as_posix()
        verifiers.append({
            "name": _safe_slug(sp.stem),
            "suite": rel,
            "verifier_id": _safe_slug(sp.stem),
            "cmd": None,
            "predictions": None,
            "repeats": 1,
            "max_false_credit": 0.0,
            "max_unsupported_pass": 0.0,
            "max_false_reject": 0.05,
            "max_flip_rate": 0.05,
        })

    return datasets, verifiers


def _merge_claude_hook(root: Path, tracevet_bin: str) -> Path:
    settings_path = root / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if settings_path.exists():
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    hooks = data.setdefault("hooks", {})
    pre = hooks.setdefault("PreToolUse", [])
    cmd_str = f"{tracevet_bin} hook-guard"
    # Avoid duplicate installation
    already = any(
        isinstance(entry, dict)
        and any(isinstance(h, dict) and "tracevet" in str(h.get("command", "")) and "hook-guard" in str(h.get("command", "")) for h in entry.get("hooks", []))
        for entry in pre
    )
    if not already:
        pre.append({
            "matcher": "Bash",
            "hooks": [{"type": "command", "command": cmd_str}],
        })
    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return settings_path


def _merge_antigravity_hook(root: Path, tracevet_bin: str) -> Path:
    hooks_path = root / ".agents" / "hooks.json"
    hooks_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if hooks_path.exists():
        try:
            data = json.loads(hooks_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data["tracevet-gate"] = {
        "PreToolUse": [
            {
                "matcher": "run_command",
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{tracevet_bin} hook-guard",
                        "timeout": 10,
                    }
                ],
            }
        ]
    }
    hooks_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return hooks_path


def _install_git_precommit(root: Path, tracevet_bin: str) -> Path:
    hooks_dir = root / ".git" / "hooks"
    if not (root / ".git").exists():
        raise FileNotFoundError(f"No .git directory found in {root}")
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hooks_dir / "pre-commit"
    marker = "# >>> tracevet pre-commit guard >>>"
    snippet = (
        f"\n{marker}\n"
        'git diff --cached --name-only --diff-filter=ACM | grep -E "\\.jsonl$" | while IFS= read -r f; do\n'
        f'  {tracevet_bin} lint-staged "$f" || exit 1\n'
        "done\n"
        "# <<< tracevet pre-commit guard <<<\n"
    )
    if hook_path.exists():
        existing = hook_path.read_text(encoding="utf-8")
        if marker not in existing:
            hook_path.write_text(existing.rstrip() + "\n" + snippet, encoding="utf-8")
    else:
        hook_path.write_text("#!/usr/bin/env sh\nset -e\n" + snippet, encoding="utf-8")
    mode = hook_path.stat().st_mode
    hook_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return hook_path


def init_project(
    root: Path,
    *,
    hooks: list[str] | None = None,
    force: bool = False,
    tracevet_bin: str = "tracevet",
) -> dict[str, Any]:
    """Scaffold `.tracevet.json` and optional project-local hooks."""
    root = root.resolve()
    cfg_path = root / DEFAULT_CONFIG_NAME
    created_config = False

    if not cfg_path.exists() or force:
        datasets, verifiers = discover_project_candidates(root)
        # Filter discovered verifiers to only include ones ready or as commented placeholders?
        # Keep empty verifiers if none had cmd/predictions so `tracevet gate` works cleanly out of box
        cfg = {
            "schema_version": 1,
            "project_name": root.name,
            "receipt_dir": DEFAULT_RECEIPT_DIR,
            "strict": False,
            "datasets": datasets,
            "verifiers": [],
            "discovered_control_suites": [v["suite"] for v in verifiers],
            "guarded_command_patterns": list(DEFAULT_GUARDED_PATTERNS),
        }
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        created_config = True
    else:
        cfg = load_project_config(cfg_path)

    receipt_dir = _resolve_rel(root, cfg.get("receipt_dir", DEFAULT_RECEIPT_DIR))
    receipt_dir.mkdir(parents=True, exist_ok=True)

    installed_hooks: dict[str, str] = {}
    hook_errors: dict[str, str] = {}
    for h in hooks or []:
        h_norm = h.strip().lower()
        if not h_norm:
            continue
        try:
            if h_norm == "claude":
                installed_hooks["claude"] = str(_merge_claude_hook(root, tracevet_bin))
            elif h_norm == "antigravity":
                installed_hooks["antigravity"] = str(_merge_antigravity_hook(root, tracevet_bin))
            elif h_norm == "git":
                installed_hooks["git"] = str(_install_git_precommit(root, tracevet_bin))
            else:
                hook_errors[h_norm] = f"Unknown hook target '{h_norm}' (supported: claude, antigravity, git)"
        except Exception as exc:
            hook_errors[h_norm] = str(exc)

    return {
        "project_root": str(root),
        "config_path": str(cfg_path),
        "created_config": created_config,
        "datasets_configured": len(cfg.get("datasets", [])),
        "verifiers_configured": len(cfg.get("verifiers", [])),
        "discovered_control_suites": cfg.get("discovered_control_suites", []),
        "installed_hooks": installed_hooks,
        "hook_errors": hook_errors,
    }


def lint_staged_files(
    files: list[Path],
    *,
    config_path: Path | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Lint specific staged files (for git pre-commit / pre-commit framework), inheriting `.tracevet.json` holdout settings when matched."""
    cfg_p = find_project_config(config_path=config_path)
    by_resolved: dict[Path, dict[str, Any]] = {}
    root = Path.cwd().resolve()
    global_strict = strict
    if cfg_p is not None:
        root = cfg_p.parent.resolve()
        cfg = load_project_config(cfg_p)
        global_strict = strict or bool(cfg.get("strict", False))
        for ds in cfg.get("datasets", []):
            by_resolved[_resolve_rel(root, ds["path"]).resolve()] = ds

    checked = []
    failed = []
    for f in files:
        fp = f.resolve()
        if not fp.exists():
            continue
        ds = by_resolved.get(fp)
        holdouts = [_resolve_rel(root, h) for h in ds.get("holdouts", [])] if ds else []
        ds_strict = bool(ds.get("strict", global_strict)) if ds else global_strict
        report = lint_dataset(
            fp,
            holdout_paths=holdouts,
            text_field=ds.get("text_field") if ds else None,
            label_field=ds.get("label_field") if ds else None,
            group_keys=ds.get("group_keys") if ds else None,
        )
        st = report["overall_status"]
        ok = (st == "PASS") or (st == "WARN" and not ds_strict)
        checked.append({"file": str(f), "status": st, "ok": ok})
        if not ok:
            failed.append({"file": str(f), "status": st, "report": report})

    return {"checked": checked, "failed": failed, "passed": len(failed) == 0}
