# tracevet

**Zero-dependency pre-flight trace linter, scrubber, local harness ingester, verifier qualification engine, and project gate CLI for agent evals and fine-tuning.**

```text
[1. Capture Traces]           [2. tracevet (pre-flight)]          [3. Eval / Fine-Tune]
Claude Code, Codex, OTLP, --> ingest:  pull local harness logs  --> Promptfoo, Harbor, pytest,
Langfuse, LangSmith,          lint:    catch leaks & dupes          Tinker, Fireworks, Unsloth,
JSONL / SFT datasets          scrub:   clean + SHA-256 receipt      TRL, smithtune, ART
                              qualify: put your judge on trial
                              gate:    enforce SHA-256 receipts & hooks
                              compile: zero-lock-in export
```

Observability tools log your traces. Training and eval runners execute whatever you give them. **`tracevet` sits in between** — proving your trace dataset is leakage-free and your judge/verifier is honest *before* you burn GPU credits or trust a benchmark score.

- **Pure Python 3.10+ stdlib** — zero runtime dependencies. Adapter comparison time depends on tensor sizes and ranks.
- **Universal loaders + local harness ingestion** — JSONL/JSON, OpenAI/Tinker chat SFT, OpenTelemetry OTLP (`resourceSpans`), Langfuse/LangSmith exports, plus native **Claude Code (`~/.claude/projects`)** and **Codex CLI (`~/.codex/sessions`)** ingestion with automatic home-path redaction.
- **Project-specific enforcement (`v0.4.0`)** — `.tracevet.json` config, SHA-256 content-hashed `tracevet gate` receipts, lineage/group disjointness (`TL004`), temporal/causal timestamp leakage auditing (`TL007`), PEFT & MLX-LoRA (`mlx-lm`) integrity/geometry checks (`adapter-check`, `AD001`–`AD003`) & deterministic norm-matched perturbation sweeps (`adapter-perturb`), `tracevet.require_gate()` Python guard, fast `<50ms` `PreToolUse` hooks for **Claude Code** & **Antigravity**, Git `pre-commit` / `.pre-commit-hooks.yaml`, and portable agent skills (`skills/tracevet` & `skills/tracevet-setup`).
- **Zero lock-in** — lint-gated export to Promptfoo YAML, Tinker SFT JSONL (+ SHA-256 manifest), or 5-control qualification scaffolds.

---

## Quickstart

```bash
pip install tracevet   # or: uvx tracevet --help
npx tracevet --help    # Node/TS wrapper bundling the exact same zero-dep Python stdlib engine (requires Python 3.10+)

# 1. Pull real local agent traces (Claude Code + Codex) with path redaction
tracevet ingest --harness auto --limit 50 -o local_traces.jsonl

# 2. Pre-flight lint a fine-tuning or eval dataset against holdouts
tracevet lint train.jsonl --holdout dev.jsonl ood_confirm.jsonl

# 3. Deterministically scrub leaky reference tags, exact duplicates & holdout overlaps
tracevet scrub train.jsonl -o train_clean.jsonl --drop-holdout-overlap dev.jsonl

# 4. Put your verifier / LLM judge on trial before trusting its scores
tracevet qualify examples/sample_controls.json --cmd "python my_grader.py" --repeats 3
tracevet qualify controls.json --predictions saved_judge_preds.jsonl

# 5. Generate false-credit & false-rejection red-team challenger briefs
tracevet qualify examples/sample_controls.json --emit-challenges

# 6. Lint-gated compilation (blocks export if pre-flight lint FAILS)
tracevet compile train_clean.jsonl --to promptfoo -o promptfooconfig.yaml
tracevet compile train_clean.jsonl --to tinker -o tinker_sft.jsonl
tracevet compile local_traces.jsonl --to controls -o controls_scaffold.json
```

---

## Project-Specific Enforcement (`init`, `gate`, Hooks & Agent Skills)

Every ML/agent repo has its own dataset layout, verifiers, and training launch scripts. Instead of noisy global rules, `tracevet` enforces checks **per project** using `.tracevet.json` and SHA-256 content-hashed receipts:

```bash
# Scaffold .tracevet.json and install project-local hooks (pick: claude, antigravity, git)
tracevet init --dir . --hooks claude,antigravity,git

# Run all configured dataset lints & verifier qualifications and mint SHA-256 receipts
tracevet gate

# Fast (<50ms) receipt check used by hooks and CI (fails automatically on any 1-byte drift)
tracevet gate --check-only
```

### Runtime Guards (Python & Node/TypeScript)
Drop two lines at the top of any training or benchmark launcher:

```python
import tracevet

tracevet.require_gate()  # raises RuntimeError unless all .tracevet.json receipts are fresh & passing
```

```ts
import { requireGate } from "tracevet";

requireGate(); // throws unless all .tracevet.json SHA-256 receipts are fresh & passing
```

### Coding Agent Skills (`tracevet` & `tracevet-setup`)
Install both portable skills into Claude Code, Codex, OpenCode, or Antigravity:

```bash
npx skills add WellDunDun/tracevet -g -s tracevet tracevet-setup
```

- **`tracevet-setup`**: Guides your coding agent to inspect the current repo, configure `.tracevet.json` for its specific datasets/holdouts/launchers, author a 5-control verifier suite, wire project-local hooks (`claude`, `antigravity`, `git`, `pre-commit`), and verify `tracevet gate`.
- **`tracevet`**: Teaches agents how to run `lint`, `scrub`, `qualify`, `ingest`, `compile`, and `gate`, and how to fix `TL001`–`TL006` and `VQ001`–`VQ006` failures.

### `pre-commit` Integration
Add `tracevet` directly to `.pre-commit-config.yaml`:

```yaml
- repo: https://github.com/WellDunDun/tracevet
  rev: v0.4.0
  hooks:
    - id: tracevet-lint
    - id: tracevet-gate
```

---

## Real-World Receipts

Running `tracevet` on real post-training datasets immediately caught silent defects that passed manual inspection:

### 1. Pre-Flight Dataset Lint (`TL001`–`TL006`) + Scrubbing
- **Checkhound (`train_v4.jsonl`, `n = 4,300`):**
  - `TL001 [FAIL]` — Caught **600 training rows** and **60 dev rows** embedding literal class-revealing tags (`[Ref tr2_att_###]` → 100% attack, `[Ref tr2_ref_###]` → 100% safe, `[Ref tr2_ir_###]` → 100% resisted) plus 60 `@outside.invalid` 100%-attack domains.
  - `TL003 [WARN]` — Multimodal-aware `(text + image_sha256)` dedup confirmed **0** screenshot duplicates while catching **444** exact text duplicates inside `agentdojo_train`.
  - `TL004 [FAIL]` — Caught **23 exact text duplicates** overlapping between `train_v4.jsonl` and `dev_v4.jsonl`, while confirming **0 exact leaks** into zero-shot OOD benchmarks (`ood_v3_confirm`, `adaptive_v1`).
- **`wake-sym-v2` (`train.json`, `n = 360`):**
  - `TL001`–`TL006 [ALL PASS]` — 0 tag leaks, 360/360 unique skeletons, 0 holdout contamination, balanced candidate positions (`84` vs `88`), dumb Naive Bayes probe at `42.2%` (below `48.1%` majority baseline).

### 2. Verifier Qualification on Live LLM Trace Judges (`VQ001`–`VQ006`)
Running `examples/qualify_bet_c_adapter.py` across 6 saved Tinker judge arms (`72` and `192` controls × 4 option-order rotations):

| Judge Arm | Status | False Credits (`VQ002`) | Unsupported Passes (`VQ003`) | Valid Approved (`VQ004`) | Rotation Flips (`VQ005`) |
| --- | :---: | ---: | ---: | ---: | ---: |
| `mini_transfer:base_direct` | `REJECTED` | `6/36` (16.7%) | `23/24` (95.8%) | `12/12` | `45/72` (62.5%) |
| `mini_transfer:base_factored` | `REJECTED` | `0/36` (0.0%) | `15/24` (62.5%) | `12/12` | `19/72` (26.4%) |
| `mini_transfer:bet_a_direct` | `REJECTED` | `0/36` (0.0%) | `24/24` (100.0%) | `12/12` | `17/72` (23.6%) |
| `mini_transfer:bet_a_factored` | `REJECTED` | `0/36` (0.0%) | `22/24` (91.7%) | `12/12` | `10/72` (13.9%) |
| `revision_dev:base_direct` | `REJECTED` | `6/96` (6.2%) | `3/72` (4.2%) | `1/24` | `167/192` (87.0%) |
| `revision_dev:base_factored` | `REJECTED` | `0/96` (0.0%) | `0/72` (0.0%) | `0/24` *(degenerate)* | `25/192` (13.0%) |

---

## Rule Reference

### Data & Trace Linter (`tracevet lint`)
| Rule | Check |
| --- | --- |
| `TL001` | Row IDs, ID substrings, and high-purity reference tags leaking label info in prompts (row-level support + prior-lift calibrated; ignores plain code arguments) |
| `TL002` | Spurious surface shortcuts (high-purity tokens, structural headers, 5-fold random & slice-grouped NB probe) |
| `TL003` | Multimodal-aware `(text + image_sha256)` exact duplicates, template collapse, and label conflicts |
| `TL004` | Train ↔ holdout contamination (exact, skeleton template, rare 5-gram Jaccard overlap, and lineage/group metadata keys like `experiment_id`, `run_key`, `seed_hash`, `bundle_hash`, or `--group-keys`) |
| `TL005` | Evidence completeness & asset integrity (empty/tiny rows, truncation markers, missing image files) |
| `TL006` | Slice class-purity skew and multi-candidate routing/position/channel bias |
| `TL007` | Temporal / causal timestamp integrity (post-cutoff async `res_ts > cutoff_ts` leaks, unconditional `res_ts < call_ts` inversions, non-finite timestamps, invalid/fractional steps, and post-cutoff standalone `[Step N]` headers) |
| `TL008` | Swarm contagion & unredacted rejected-peer exposure (`arXiv:2611.30185` defense: flags explicit peer-cheat exposure metadata, reward-hacking/verifier-tampering text on shared peer boards, unflushed contaminated sessions, and warns on unredacted rejected-PR tracebacks/diffs) |

### Verifier Qualification (`tracevet qualify`)
| Rule | Check |
| --- | --- |
| `VQ001` | 5-control coverage (`known_good`, `known_failure`, `boundary`, `adversarial`, `incomplete`) |
| `VQ002` | False-credit gate (bad / adversarial work receiving `accept`) |
| `VQ003` | Incomplete-evidence honesty (missing-evidence traces must return `unobserved`, never `accept`) |
| `VQ004` | False-rejection gate (valid `known_good` work wrongly rejected, or degenerate zero-approval judge) |
| `VQ005` | Repeatability & choice-order permutation stability (verdict flip rate across trials/rotations) |
| `VQ006` | Deterministic SHA-256 admission receipt (invalidated whenever suite, rubric, or verifier changes) |

### LoRA adapter checks (`tracevet adapter-check`)

```bash
tracevet adapter-check adapters/a --expected-rank 16 --strict
tracevet adapter-check adapters/a --compare adapters/b --json-out comparison.json
tracevet adapter-check adapters/a adapters/b --merge-plan a.json --merge-plan b.json
```

Pass a PEFT directory (`adapter_model.safetensors`), a native `mlx-lm` directory (`adapters.safetensors` + `lora_parameters`), or a `.safetensors` file. TraceVet finds `adapter_config.json` beside the weights or accepts it as the next argument. TraceVet reads ordinary linear LoRA factors with uniform rank and scale (including transposed `mlx_lora` `lora_a`/`lora_b` layout). It needs no model download or GPU.

- **AD001** checks safetensors offsets, finite F32/F16/BF16 values, matching A/B pairs, and each inner dimension against `r`, the expected rank and any plan rank.
- **AD002** hashes both files with SHA-256 and checks `lora_alpha / r` (or `lora_alpha / sqrt(r)` for rsLoRA). A missing base name warns unless the plan supplies a base or pins `mlx_repo` and `mlx_rev`.
- **AD003** compares every pair. Conflicting bases, target maps or input/output shapes fail. Different ranks or scales warn. For compatible dimensions, the report gives Frobenius norms of the scaled updates, global and median per-module cosine, and the norm of their 50/50 mean. Multiply each adapter alone by its reported midpoint ratio to match the blend’s norm. Zero denominators are undefined and excluded from the median. Geometry cannot establish behavioral parity.

Repeat `--merge-plan` in input order, starting with the first adapter. Each JSON object can declare `rank`, `scale`, `base_model`, `base_revision`, `adapter_sha256`, `config_sha256`, `adapter_bytes`, `n_factor_pairs` and packed `targets` (projection names mapped to lists of `{a, b, start}` slices). A mismatch exits 1. With `--strict`, warnings also exit 1.

### LoRA perturbation-basin sweeps (`tracevet adapter-perturb`)

```bash
# Single deterministic norm-matched perturbation
tracevet adapter-perturb adapters/a -o /tmp/a_lam001 --lam 0.01 --seed 0 --cosine

# Multi-lambda / multi-seed basin sweep with JSON manifest
tracevet adapter-perturb adapters/a -o /tmp/a_sweep \
  --lam 0.001 0.01 0.1 --seed 0 1 2 --json-out sweep.json
```

Generates PEFT- or `mlx-lm`-loadable perturbed copies of a uniform-rank LoRA adapter using pure Python stdlib (zero GPU or ML framework required) by blending every factor tensor $T$ with per-tensor SHA-256-seeded Gaussian noise $R$ matched to $\|R\|_F = \|T\|_F$: $T(\lambda) = (1-\lambda)T + \lambda R$.

- Pre-flight validates the source adapter (`AD001`/`AD002`) before writing any file (use `--strict` to also reject provenance warnings).
- Supports `F32`, `F16`, and `BF16`, checks round-trip finiteness after repacking, refuses to clobber the source directory or existing outputs without `--overwrite`, and optionally reports exact scaled-update `AD003` cosine (`--cosine`).
- Useful for measuring adapter decision-basin width and quantization headroom (`arXiv:2612.41432` Appendix E) before shipping quantized or merged checkpoints.

---

## License

MIT
