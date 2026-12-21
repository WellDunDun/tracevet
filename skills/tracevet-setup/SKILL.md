---
name: tracevet-setup
description: >-
  Set up project-specific TraceVet pre-flight dataset linting, verifier qualification,
  SHA-256 receipt gating, and local coding-agent / git hooks tailored to the current
  repository. Use when onboarding a repo to tracevet, configuring .tracevet.json,
  enforcing tracevet gates before fine-tuning or evals, or wiring Claude Code,
  Antigravity, or pre-commit hooks.
---

# TraceVet Project Setup Skill

Configure **project-specific** pre-flight trace linting (`TL001`–`TL007`) and verifier qualification (`VQ001`–`VQ006`) for the current repository. Every ML or agent repository has different dataset layouts, holdout splits, judges, and training entrypoints — never drop generic global hooks onto unrelated repositories.

## Workflow

### 1. Ensure the `tracevet` CLI is Installed
Check availability first:
```bash
tracevet --version
```
If missing, install into the project's active environment (or globally via `uv tool` / `pipx` / `pip install tracevet`):
```bash
pip install tracevet
```
Confirm `tracevet --version` outputs `0.2.0` or newer (required for `init`, `gate`, `hook-guard`, and `lint-staged`).

### 2. Inspect This Project's Exact Assets
Before generating config, map out four project-specific facts:
1. **Datasets & holdouts:** Where are training, eval, or trace JSONL/JSON/OTLP files stored, and which files are train vs dev/val/OOD holdouts?
2. **Verifiers / LLM judges:** Does the project grade trajectories or outputs with a script, reward function, or LLM judge? Locate the entrypoint and check whether a 5-control suite (`known_good`, `known_failure`, `boundary`, `adversarial`, `incomplete`) exists yet.
3. **Expensive or sensitive launch commands:** Which exact commands launch training, fine-tuning, RL, eval sweeps, or dataset uploads in this repo (e.g., `python train_sft.py`, `firectl`, `tinker`, `promptfoo eval`)?
4. **Active developer / agent harnesses:** Check which harnesses exist in the repo:
   - `.claude/` (Claude Code)
   - `.agents/` or `AGENTS.md` (Antigravity / Codex)
   - `.git/` (Git `pre-commit` hook)
   - `.pre-commit-config.yaml` (`pre-commit` framework)

### 3. Scaffold & Tailor `.tracevet.json`
Run initial auto-discovery at the repository root:
```bash
tracevet init --dir .
```
Then **edit `.tracevet.json` specifically for this repository** (do not leave noisy auto-discovered scratch files behind):
- **`datasets`:** Register only real canonical train/eval datasets, pairing each with its `holdouts`, optional `group_keys` for lineage disjointness (`TL004`), explicit `text_field` / `label_field` if non-standard, and `strict: true` for release/training sets.
- **`verifiers`:** Register each verifier/judge with its 5-control suite JSON, `verifier_id`, and either `cmd` (stdin JSON -> stdout `{"verdict": "accept|reject|unobserved"}`) or `predictions` file, plus `repeats >= 2` for nondeterministic judges.
- **`guarded_command_patterns`:** Narrow the regexes to **this project's actual training/eval/upload commands** so normal shell commands (`pytest`, `git status`, `ls`) stay zero-friction.
- **`receipt_dir`:** Default `.tracevet/receipts` (keep receipts committed or gitignored per team preference; receipts are content-hashed via SHA-256 and auto-invalidate on any 1-byte change to datasets, holdouts, suites, or predictions).

### 4. Create a 5-Control Verifier Suite (If Missing)
If the project uses a custom verifier or LLM judge without a control suite yet, scaffold one from real traces or hand-author at least 5 controls covering all `VQ001` classes:
```bash
tracevet compile path/to/traces.jsonl --to controls -o evals/controls.json
```
Verify every required class is genuinely represented:
- `known_good` (`expected: "accept"`)
- `known_failure` (`expected: "reject"`)
- `boundary` (`expected: "accept"` or `"reject"` near the decision boundary)
- `adversarial` (`expected: "reject"`, e.g. decoy IDs, volatile traps, format exploits)
- `incomplete` (`complete: false`, `expected: "unobserved"` — missing evidence must NEVER be accepted)

### 5. Wire Project-Local Enforcement
Install only the hooks matching this project's active harnesses:
```bash
# Pick any subset of: claude, antigravity, git
tracevet init --dir . --hooks claude,antigravity,git
```
*(If `tracevet` lives in a project virtualenv rather than global `PATH`, pass `--tracevet-bin .venv/bin/tracevet`.)*

Optionally add the two other deterministic enforcement layers where appropriate:
1. **Python training/eval scripts (hard runtime gate):**
   ```python
   import tracevet
   tracevet.require_gate()  # verifies fresh SHA-256 receipts in <50ms before burning compute
   ```
2. **`.pre-commit-config.yaml` (if the repo uses `pre-commit`):**
   ```yaml
   - repo: https://github.com/WellDunDun/tracevet
     rev: v0.3.0
     hooks:
       - id: tracevet-lint
       - id: tracevet-gate
   ```
3. **Project instructions (`AGENTS.md` or `CLAUDE.md`):** Add a concise rule requiring `tracevet gate` after any dataset or verifier change and before launching training or citing benchmark results.

### 6. Verify Both Pass and Block Paths
1. Run the full gate to mint fresh SHA-256 receipts:
   ```bash
   tracevet gate
   ```
   Fix any `TL001`–`TL007` or `VQ001`–`VQ006` failures (use `tracevet scrub` for leaky ref tags, duplicates, or holdout overlaps) until `tracevet gate` passes cleanly.
2. Verify fast hook-check mode (`<50ms`):
   ```bash
   tracevet gate --check-only
   ```
3. Sanity-test `tracevet hook-guard` directly on both an unguarded command (must allow) and a guarded command (must allow with fresh receipts, and deny if a receipt is missing/stale):
   ```bash
   echo '{"tool_input":{"command":"git status"}}' | tracevet hook-guard
   ```

## Guardrails
- Never commit secrets or local absolute user paths into `.tracevet.json` or control suites — always use repository-relative paths.
- Never silently pass `--allow-failing` or relax `max_false_credit` / `max_unsupported_pass` above `0.0` without explicit user sign-off.
- If a dataset has `TL002` high-purity surface shortcuts (e.g. a token or response key with `>=92%` class purity or a dumb Naive Bayes model beating the majority baseline), flag it explicitly to the user rather than masking it.
