---
name: tracevet
description: >-
  Run TraceVet pre-flight dataset linting (TL001-TL008), deterministic scrubbing,
  local harness trace ingestion, verifier qualification (VQ001-VQ006), lint-gated
  compilation, PEFT LoRA adapter checks (AD001-AD003) and perturbation-basin sweeps, and SHA-256 project gating. Use before launching fine-tuning, RL,
  or eval sweeps, or whenever auditing agent trace datasets and LLM judges.
---

# TraceVet — Pre-Flight Trace Linting & Verifier Qualification

Use `tracevet` **before** launching training/RL runs or trusting eval/judge scores.

## Core Commands

```bash
# 1. Lint a dataset against holdouts (TL001-TL008, including lineage keys, causal timestamps & swarm contagion)
tracevet lint train.jsonl --holdout dev.jsonl ood.jsonl --strict
tracevet lint train.jsonl --holdout dev.jsonl --group-keys experiment_id lineage_id

# 2. Deterministically scrub leaky ref tags, duplicates, and holdout overlap
tracevet scrub train.jsonl -o train_clean.jsonl --drop-holdout-overlap dev.jsonl

# 3. Qualify a verifier or LLM judge on a 5-control suite (VQ001-VQ006)
tracevet qualify controls.json --cmd "python verifier.py" --repeats 3
tracevet qualify controls.json --predictions judge_preds.jsonl

# 4. Emit red-team false-credit / false-rejection challenger briefs
tracevet qualify controls.json --emit-challenges

# 5. Ingest local Claude Code / Codex transcripts with home-path redaction
tracevet ingest --harness auto --limit 50 -o local_traces.jsonl

# 6. Lint-gated export (blocks on lint FAIL)
tracevet compile train_clean.jsonl --to tinker -o tinker_sft.jsonl
tracevet compile train_clean.jsonl --to promptfoo -o promptfooconfig.yaml
tracevet compile local_traces.jsonl --to controls -o controls_scaffold.json

# 7. Run or verify project-wide SHA-256 gate (.tracevet.json)
tracevet gate
tracevet gate --check-only

# 8. Check LoRA weights before loading or blending adapters
tracevet adapter-check adapters/a --expected-rank 16 --merge-plan a.json --strict
tracevet adapter-check adapters/a --compare adapters/b --json-out comparison.json

# 9. Generate deterministic norm-matched perturbed LoRA copies for basin-width probes
tracevet adapter-perturb adapters/a -o /tmp/a_sweep --lam 0.001 0.01 0.1 --seed 0 1 2 --json-out sweep.json
```

## Interpreting & Fixing Failures

| Rule | Meaning | Typical Fix |
|---|---|---|
| `TL001` | Row IDs or high-purity reference tags leak labels into prompts | Run `tracevet scrub` or remove IDs/tags from prompt templates |
| `TL002` | Surface tokens (`>=92%` purity) or dumb 5-fold NB beat majority baseline | Balance distractors/labels, remove leaked keys (e.g. `mutated`, 100%-pure `error`/header cues) |
| `TL003` | Exact `(text + image_sha256)` duplicates, template collapse, or label conflicts | Run `tracevet scrub` and diversify generator templates |
| `TL004` | Train ↔ holdout exact, template, rare 5-gram, or lineage/group key contamination | Deduplicate across splits with `--drop-holdout-overlap` and split by `experiment_id`/`lineage_id`/`bundle_hash` |
| `TL005` | Empty/tiny rows, truncation markers, or missing image files | Fix data pipeline and regenerate truncated rows |
| `TL006` | Slice class-purity skew (`>=85%`) or candidate position bias | Rebalance slices and randomize option/candidate ordering |
| `TL007` | Temporal/causal leakage (`res_ts > cutoff_ts`), `res_ts < call_ts` inversions, non-finite timestamps, or post-cutoff `[Step N]` headers | Filter async outputs strictly by completion timestamp (`res_ts <= cutoff_ts`) and reject inverted/non-finite timestamps |
| `TL008` | Swarm contagion exposure (`arXiv:2611.30185`): rejected-peer cheat text, explicit contagion metadata, unflushed contaminated sessions, or unredacted rejected-PR tracebacks on shared boards | Quarantine rejected/cheating PR diffs before peer broadcast (`PRQuarantineHook`), route full logs only to read-only verifiers, and rotate `--resume` sessions after exposure |
| `VQ001` | Control suite missing one of the 5 required control classes | Add missing `known_good`, `known_failure`, `boundary`, `adversarial`, or `incomplete` controls |
| `VQ002` | Bad or adversarial work accepted (false credit) | Tighten verifier logic / judge rubric until false-credit rate is `0%` |
| `VQ003` | Incomplete-evidence trace accepted instead of `unobserved` | Enforce explicit abstention (`unobserved`) when required evidence is missing |
| `VQ004` | Valid `known_good` work wrongly rejected or degenerate zero-approval judge | Fix overly brittle regex/format checks |
| `VQ005` | Verdict flips across repeats or choice-order permutations (`>5%`) | Stabilize prompts/temperature or make verifier order-invariant |
| `VQ006` | Receipt missing or SHA-256 drifted after suite/dataset edit | Re-run `tracevet gate` to mint fresh receipts |
| `AD001` | Invalid LoRA pairs, shapes, ranks or values | Check FP32/FP16/BF16 factors against config and declared rank |
| `AD002` | Scale, hashes or base provenance missing or inconsistent | Verify alpha, rsLoRA and both SHA-256 digests. Repeat `--merge-plan` in input order for pinned bases |
| `AD003` | Bases, targets, shapes, ranks or scales differ | Resolve mismatches. Use midpoint norm ratios for scaled single-adapter controls and test behavior separately |

To onboard a new repository with project-local `.tracevet.json` and hooks, use the companion **`tracevet-setup`** skill.
