# tracevet

**Zero-dependency pre-flight trace linter, scrubber, local harness ingester, and verifier qualification CLI for agent evals and fine-tuning.**

```text
[1. Capture Traces]           [2. tracevet (pre-flight)]          [3. Eval / Fine-Tune]
Claude Code, Codex, OTLP, --> ingest:  pull local harness logs  --> Promptfoo, Harbor, pytest,
Langfuse, LangSmith,          lint:    catch leaks & dupes          Tinker, Unsloth, TRL,
JSONL / SFT datasets          scrub:   clean + SHA-256 receipt      smithtune, OpenPipe ART
                              qualify: put your judge on trial
                              compile: zero-lock-in export
```

Observability tools log your traces. Training and eval runners execute whatever you give them. **`tracevet` sits in between** — proving your trace dataset is leakage-free and your judge/verifier is honest *before* you burn GPU credits or trust a benchmark score.

- **Pure Python 3.10+ stdlib** — zero runtime dependencies, runs in ~1–2 seconds.
- **Universal loaders + local harness ingestion** — JSONL/JSON, OpenAI/Tinker chat SFT, OpenTelemetry OTLP (`resourceSpans`), Langfuse/LangSmith exports, plus native **Claude Code (`~/.claude/projects`)** and **Codex CLI (`~/.codex/sessions`)** ingestion with automatic home-path redaction.
- **Zero lock-in** — lint-gated export to Promptfoo YAML, Tinker SFT JSONL (+ SHA-256 manifest), or 5-control qualification scaffolds.

---

## Quickstart

```bash
pip install tracevet   # or: uvx tracevet --help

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

## Real-World Receipts

Running `tracevet` on real Tinker post-training datasets immediately caught silent defects that passed manual inspection:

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

### Half 1 — Data & Trace Linter (`tracevet lint`)
| Rule | Check |
| --- | --- |
| `TL001` | Row IDs, ID substrings, and high-purity reference tags leaking label info in prompts |
| `TL002` | Spurious surface shortcuts (high-purity tokens, structural headers, 5-fold random & slice-grouped NB probe) |
| `TL003` | Multimodal-aware `(text + image_sha256)` exact duplicates, template collapse, and label conflicts |
| `TL004` | Train ↔ holdout contamination (exact, skeleton template, and rare 5-gram Jaccard overlap) |
| `TL005` | Evidence completeness & asset integrity (empty/tiny rows, truncation markers, missing image files) |
| `TL006` | Slice class-purity skew and multi-candidate routing/position/channel bias |

### Half 2 — Verifier Qualification (`tracevet qualify`)
| Rule | Check |
| --- | --- |
| `VQ001` | 5-control coverage (`known_good`, `known_failure`, `boundary`, `adversarial`, `incomplete`) |
| `VQ002` | False-credit gate (bad / adversarial work receiving `accept`) |
| `VQ003` | Incomplete-evidence honesty (missing-evidence traces must return `unobserved`, never `accept`) |
| `VQ004` | False-rejection gate (valid `known_good` work wrongly rejected, or degenerate zero-approval judge) |
| `VQ005` | Repeatability & choice-order permutation stability (verdict flip rate across trials/rotations) |
| `VQ006` | Deterministic SHA-256 admission receipt (invalidated whenever suite, rubric, or verifier changes) |

---

## License

MIT
