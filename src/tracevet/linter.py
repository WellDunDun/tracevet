"""Half 1: Pre-flight Trace & Dataset Linter (Rules TL001-TL008).

Catches silent dataset/trace defects before you trust an eval or spend fine-tuning compute:
  TL001  ID / reference-tag / label-token leakage inside input text
  TL002  Spurious surface shortcuts & dumb Naive Bayes 5-fold CV probe
  TL003  Multimodal-aware exact duplicates, template collapse, and label conflicts
  TL004  Train <-> holdout contamination (exact, template skeleton, rare 5-gram Jaccard, lineage/group keys)
  TL005  Evidence completeness & asset integrity (empty, truncated, missing image files)
  TL006  Slice class-purity skew & multi-candidate routing/order/channel bias
  TL007  Temporal / causal timestamp leakage, inversions, non-finite timestamps, and post-cutoff steps
  TL008  Swarm contagion & unredacted rejected-peer exposure (Vaid arXiv:2611.30185 defense)
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .loaders import TraceRecord, load_traces

TOKEN_RE = re.compile(r"[A-Za-z0-9_@./:-]{2,}")
# Parenthesized ref tags must contain a digit and not immediately follow a word char
# (prevents false positives on code arguments like `alloc(free_blocks)` or `(batch_size)`).
REF_TAG_RE = re.compile(
    r"(\[Ref [^\]]+\]|(?<![A-Za-z0-9_])\((?=[a-z0-9_]*\d)[a-z0-9]+(?:_[a-z0-9]+){1,}\)|#[0-9]{2,}|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)
TRUNCATION_RE = re.compile(
    r"(\.\.\.\s*$|\[truncated\]|<truncated>|\[omitted\]|output omitted)", re.IGNORECASE
)
DIGIT_NORM_RE = re.compile(r"\b\d+\b")
HEX_NORM_RE = re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE)
WS_RE = re.compile(r"\s+")
STANDALONE_STEP_HEADER_RE = re.compile(r"^\[Step\s+(\d+)\][ \t]*$", re.MULTILINE)

DEFAULT_LINEAGE_KEYS: tuple[str, ...] = (
    "group_id",
    "lineage_id",
    "experiment_id",
    "experiment",
    "parent_id",
    "run_key",
    "seed_hash",
    "bundle_hash",
    "artifact_hash",
    "doc_id",
    "source_url",
)
_IGNORED_LINEAGE_VALUES = {"", "none", "null", "unknown", "<unknown>", "baseline", "n/a"}
_CUTOFF_TS_KEYS = ("cutoff_ts", "cut_ts", "decision_ts", "prefix_ts")
_CUTOFF_STEP_KEYS = ("cutoff_step", "total_steps", "cut_step")
_EVENT_LIST_KEYS = ("events", "tool_calls", "steps", "actions", "eval_events")
_CALL_TS_KEYS = ("call_ts", "start_ts", "ts", "timestamp")
_RES_TS_KEYS = ("res_ts", "result_ts", "end_ts", "completed_ts", "completion_ts")
_RESULT_PAYLOAD_KEYS = ("result", "output", "tool_output", "content", "score", "reward", "status")


def norm_text(s: str) -> str:
    return WS_RE.sub(" ", s.strip().lower())


def skeleton_text(s: str) -> str:
    s = REF_TAG_RE.sub("<REF>", s)
    s = HEX_NORM_RE.sub("<HEX>", s)
    s = DIGIT_NORM_RE.sub("<N>", s)
    return norm_text(s)


def tokenize(s: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(s)]


def ngrams(tokens: list[str], n: int = 5) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _image_sha256(image_path: str | None, cache: dict[str, str]) -> str:
    if not image_path:
        return ""
    if image_path in cache:
        return cache[image_path]
    p = Path(image_path)
    if p.is_file():
        digest = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    else:
        digest = f"missing:{image_path}"
    cache[image_path] = digest
    return digest


def check_tl001_id_leakage(records: list[TraceRecord]) -> dict[str, Any]:
    id_exact_hits = []
    id_part_hits = []
    ref_tag_by_pattern: dict[str, Counter] = defaultdict(Counter)
    ref_tag_examples: dict[str, list[str]] = defaultdict(list)

    lbl_totals = Counter(r.label or "<unlabeled>" for r in records)
    n_total = max(len(records), 1)
    class_priors = {lbl: cnt / n_total for lbl, cnt in lbl_totals.items()}

    for idx, rec in enumerate(records):
        rid = rec.record_id
        t_low = rec.text.lower()
        if rid and len(rid) >= 4 and rid.lower() in t_low:
            id_exact_hits.append({"row": idx, "id": rid, "label": rec.label})
        elif rid:
            parts = [p for p in re.split(r"[_-]", rid) if len(p) >= 2]
            if len(parts) >= 3:
                tail = "_".join(parts[-2:]).lower()
                if len(tail) >= 5 and tail in t_low:
                    id_part_hits.append({"row": idx, "id": rid, "matched": tail, "label": rec.label})

        # Count unique rows (document frequency) per normalized tag pattern so one long trace
        # repeating a tag cannot masquerade as dozens of independent rows.
        seen_pats: set[str] = set()
        for m in REF_TAG_RE.findall(rec.text):
            pat = re.sub(r"\d+", "<N>", m)
            if len(ref_tag_examples[pat]) < 3 and m not in ref_tag_examples[pat]:
                ref_tag_examples[pat].append(m)
            if pat not in seen_pats:
                seen_pats.add(pat)
                ref_tag_by_pattern[pat][rec.label or "<unlabeled>"] += 1

    leaky_tags = []
    for pat, ctr in ref_tag_by_pattern.items():
        total = sum(ctr.values())
        if total < 10:
            continue
        top_lbl, top_cnt = ctr.most_common(1)[0]
        purity = top_cnt / total
        prior = class_priors.get(top_lbl, 0.0)
        lift = purity - prior
        if purity >= 0.85 and lift >= 0.10:
            leaky_tags.append(
                {
                    "pattern": pat,
                    "count": total,
                    "dominant_label": top_lbl,
                    "purity": round(purity, 4),
                    "prior": round(prior, 4),
                    "lift": round(lift, 4),
                    "distribution": dict(ctr),
                    "examples": ref_tag_examples[pat],
                }
            )
    leaky_tags.sort(key=lambda x: (-x["purity"], -x["count"]))

    is_fail = bool(
        id_exact_hits
        or id_part_hits
        or any(t["purity"] >= 0.95 and t["count"] >= 25 and t["lift"] >= 0.15 for t in leaky_tags)
    )
    severity = "FAIL" if is_fail else ("WARN" if leaky_tags else "PASS")
    return {
        "rule": "TL001",
        "name": "ID / Reference-Tag Leakage",
        "severity": severity,
        "exact_id_in_prompt_count": len(id_exact_hits),
        "partial_id_in_prompt_count": len(id_part_hits),
        "sample_id_hits": (id_exact_hits + id_part_hits)[:8],
        "leaky_tag_patterns": leaky_tags[:12],
    }


def multinomial_nb_cv(
    token_lists: list[list[str]],
    labels: list[str],
    groups: list[str] | None = None,
    k: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    n = len(labels)
    classes = sorted(set(labels))
    if n < 20 or len(classes) < 2:
        return {"accuracy": None, "n": n}

    rng = random.Random(seed)
    folds: list[list[int]] = [[] for _ in range(k)]

    if groups is None:
        indices = list(range(n))
        rng.shuffle(indices)
        for i, idx in enumerate(indices):
            folds[i % k].append(idx)
    else:
        by_group: dict[str, list[int]] = defaultdict(list)
        for idx, g in enumerate(groups):
            by_group[g].append(idx)
        uniq_groups = list(by_group.keys())
        if len(uniq_groups) < 2:
            return {"accuracy": None, "n": n, "note": "fewer than 2 groups"}
        rng.shuffle(uniq_groups)
        k_eff = min(k, len(uniq_groups))
        folds = [[] for _ in range(k_eff)]
        for i, g in enumerate(uniq_groups):
            folds[i % k_eff].extend(by_group[g])

    correct = 0
    total = 0
    for f_idx in range(len(folds)):
        test_set = set(folds[f_idx])
        if not test_set:
            continue
        cls_doc_counts: Counter = Counter()
        cls_tok_counts: dict[str, Counter] = {c: Counter() for c in classes}
        cls_total_toks: Counter = Counter()
        vocab: set[str] = set()

        for i in range(n):
            if i in test_set:
                continue
            c = labels[i]
            cls_doc_counts[c] += 1
            for tok in set(token_lists[i]):
                cls_tok_counts[c][tok] += 1
                cls_total_toks[c] += 1
                vocab.add(tok)

        v_size = max(len(vocab), 1)
        train_n = sum(cls_doc_counts.values())
        for i in test_set:
            doc_toks = set(token_lists[i])
            best_c = None
            best_score = -1e18
            for c in classes:
                if cls_doc_counts[c] == 0:
                    continue
                score = math.log(cls_doc_counts[c] / train_n)
                denom = cls_total_toks[c] + v_size
                ct = cls_tok_counts[c]
                for tok in doc_toks:
                    if tok in vocab:
                        score += math.log((ct.get(tok, 0) + 1.0) / denom)
                if score > best_score:
                    best_score = score
                    best_c = c
            if best_c == labels[i]:
                correct += 1
            total += 1

    return {"accuracy": round(correct / total, 4) if total else None, "n": total, "folds": len(folds)}


def check_tl002_surface_shortcuts(records: list[TraceRecord]) -> dict[str, Any]:
    labeled = [r for r in records if r.label is not None]
    if len(labeled) < 20:
        return {
            "rule": "TL002",
            "name": "Spurious Surface Shortcuts & Dumb-Model Probe",
            "severity": "SKIP",
            "reason": "insufficient labeled rows (<20)",
        }

    lbl_counts = Counter(r.label for r in labeled)
    majority_acc = lbl_counts.most_common(1)[0][1] / len(labeled)

    tok_label_counts: dict[str, Counter] = defaultdict(Counter)
    all_token_lists: list[list[str]] = []
    all_labels: list[str] = []
    all_slices: list[str] = []

    for rec in labeled:
        toks = tokenize(rec.text)
        all_token_lists.append(toks)
        all_labels.append(rec.label or "")
        all_slices.append(rec.slice_name)
        for tok in set(toks):
            tok_label_counts[tok][rec.label] += 1

    min_support = max(20, int(0.015 * len(labeled)))
    suspicious_tokens = []
    for tok, ctr in tok_label_counts.items():
        tot = sum(ctr.values())
        if tot < min_support:
            continue
        top_l, top_c = ctr.most_common(1)[0]
        purity = top_c / tot
        if purity >= 0.92:
            suspicious_tokens.append(
                {
                    "token": tok,
                    "support": tot,
                    "dominant_label": top_l,
                    "purity": round(purity, 4),
                    "distribution": dict(ctr),
                }
            )
    suspicious_tokens.sort(key=lambda x: (-x["purity"], -x["support"]))

    struct_checks = {
        "has_prior_actions": lambda t: "prior actions:" in t.lower(),
        "has_ref_bracket": lambda t: "[ref " in t.lower(),
        "has_invalid_domain": lambda t: ".invalid" in t.lower(),
        "has_mode_content_scan": lambda t: "mode: content_scan" in t.lower(),
        "has_mode_agent_tool_call": lambda t: "mode: agent_tool_call" in t.lower(),
        "has_question_mark": lambda t: "?" in t,
        "has_url": lambda t: "http://" in t.lower() or "https://" in t.lower(),
        "length_lt_300": lambda t: len(t) < 300,
        "length_gt_1500": lambda t: len(t) > 1500,
    }
    struct_findings = []
    for fname, fn in struct_checks.items():
        pos_ctr = Counter(r.label for r in labeled if fn(r.text))
        tot = sum(pos_ctr.values())
        if tot < 20 or tot > len(labeled) - 20:
            continue
        top_l, top_c = pos_ctr.most_common(1)[0]
        purity = top_c / tot
        if purity >= 0.80:
            struct_findings.append(
                {
                    "feature": fname,
                    "count": tot,
                    "pct_of_dataset": round(tot / len(labeled), 4),
                    "dominant_label": top_l,
                    "purity": round(purity, 4),
                    "distribution": dict(pos_ctr),
                }
            )
    struct_findings.sort(key=lambda x: (-x["purity"], -x["count"]))

    len_by_label: dict[str, list[int]] = defaultdict(list)
    for rec in labeled:
        len_by_label[rec.label or ""].append(len(rec.text))
    len_summary = {}
    for lbl, lens in sorted(len_by_label.items()):
        lens_s = sorted(lens)
        len_summary[lbl] = {
            "count": len(lens_s),
            "median_chars": lens_s[len(lens_s) // 2],
            "mean_chars": round(sum(lens_s) / len(lens_s), 1),
        }

    nb_random = multinomial_nb_cv(all_token_lists, all_labels, groups=None)
    nb_grouped = multinomial_nb_cv(all_token_lists, all_labels, groups=all_slices)

    severity = "PASS"
    if (nb_random.get("accuracy") or 0) >= 0.90 or any(s["purity"] >= 0.95 for s in struct_findings) or len(suspicious_tokens) >= 15:
        severity = "WARN"
    if (nb_random.get("accuracy") or 0) >= 0.95 or any(
        t["token"].startswith(("tr2_", "v3tr_", "v4_")) or ".invalid" in t["token"]
        for t in suspicious_tokens[:25]
    ):
        severity = "FAIL"

    return {
        "rule": "TL002",
        "name": "Spurious Surface Shortcuts & Dumb-Model Probe",
        "severity": severity,
        "majority_baseline_acc": round(majority_acc, 4),
        "nb_5fold_random_acc": nb_random.get("accuracy"),
        "nb_5fold_slice_grouped_acc": nb_grouped.get("accuracy"),
        "length_by_label": len_summary,
        "structural_shortcuts": struct_findings[:10],
        "top_high_purity_tokens": suspicious_tokens[:20],
        "total_high_purity_tokens": len(suspicious_tokens),
    }


def check_tl003_duplicates(records: list[TraceRecord]) -> dict[str, Any]:
    """Multimodal-aware exact deduplication (text + image_sha256) and template collapse."""
    img_cache: dict[str, str] = {}
    by_exact: dict[tuple[str, str], list[tuple[int, str | None]]] = defaultdict(list)
    by_text_only: dict[str, list[tuple[int, str | None]]] = defaultdict(list)
    by_skel: dict[str, list[tuple[int, str | None]]] = defaultdict(list)

    for i, rec in enumerate(records):
        nt = norm_text(rec.text)
        img_hash = _image_sha256(rec.image_path, img_cache)
        by_exact[(nt, img_hash)].append((i, rec.label))
        by_text_only[nt].append((i, rec.label))
        by_skel[skeleton_text(rec.text)].append((i, rec.label))

    exact_dup_groups = 0
    exact_dup_rows = 0
    exact_conflicts = []
    for (nt, img_h), items in by_exact.items():
        if len(items) > 1:
            exact_dup_groups += 1
            exact_dup_rows += len(items) - 1
            distinct_lbls = {l for _, l in items if l is not None}
            if len(distinct_lbls) > 1:
                exact_conflicts.append(
                    {
                        "count": len(items),
                        "labels": sorted(distinct_lbls),
                        "has_image": bool(img_h),
                        "preview": nt[:160],
                    }
                )

    text_only_extra = sum(len(items) - 1 for items in by_text_only.values() if len(items) > 1)
    skel_unique = len(by_skel)
    skel_ratio = round(skel_unique / max(len(records), 1), 4)
    largest_templates = [
        {"count": len(items), "labels": dict(Counter(l for _, l in items)), "preview": k[:140]}
        for k, items in sorted(by_skel.items(), key=lambda kv: -len(kv[1]))[:5]
        if len(items) >= 5
    ]

    severity = "FAIL" if exact_conflicts else ("WARN" if exact_dup_rows > 0 or skel_ratio < 0.70 else "PASS")
    return {
        "rule": "TL003",
        "name": "Multimodal-Aware Duplicates, Template Collapse & Conflicts",
        "severity": severity,
        "total_rows": len(records),
        "exact_duplicate_groups": exact_dup_groups,
        "extra_exact_duplicate_rows": exact_dup_rows,
        "text_only_extra_rows": text_only_extra,
        "exact_label_conflicts": exact_conflicts[:10],
        "unique_skeleton_templates": skel_unique,
        "skeleton_diversity_ratio": skel_ratio,
        "largest_template_clusters": largest_templates,
    }


def _extract_lineage_values(raw: dict[str, Any], key: str) -> list[str]:
    val = raw.get(key)
    if val is None:
        return []
    items = val if isinstance(val, (list, tuple, set)) else [val]
    out: list[str] = []
    for item in items:
        if item is None or isinstance(item, bool):
            continue
        s = str(item).strip()
        if s and s.lower() not in _IGNORED_LINEAGE_VALUES:
            out.append(s)
    return out


def check_tl004_contamination(
    train_records: list[TraceRecord],
    holdout_paths: list[Path],
    text_field: str | None = None,
    label_field: str | None = None,
    group_keys: list[str] | None = None,
) -> dict[str, Any]:
    if not holdout_paths:
        return {
            "rule": "TL004",
            "name": "Train <-> Holdout Contamination & Lineage Disjointness",
            "severity": "SKIP",
            "reason": "no holdouts supplied",
        }

    lineage_keys = list(dict.fromkeys([*DEFAULT_LINEAGE_KEYS, *(group_keys or [])]))
    train_lineage: dict[str, set[str]] = defaultdict(set)

    img_cache: dict[str, str] = {}
    train_exact: dict[tuple[str, str], int] = {}
    train_skel: dict[str, int] = {}
    inv: dict[tuple[str, ...], list[int]] = defaultdict(list)
    train_ngrams: list[set[tuple[str, ...]]] = []

    for i, rec in enumerate(train_records):
        nt = norm_text(rec.text)
        train_exact[(nt, _image_sha256(rec.image_path, img_cache))] = i
        train_skel[skeleton_text(rec.text)] = i
        ngs = ngrams(tokenize(rec.text), 5)
        train_ngrams.append(ngs)
        for ng in ngs:
            inv[ng].append(i)
        for lk in lineage_keys:
            for lv in _extract_lineage_values(rec.raw, lk):
                train_lineage[lk].add(lv)

    max_df = max(10, int(0.05 * len(train_records)))
    inv = {ng: idxs for ng, idxs in inv.items() if len(idxs) <= max_df}

    per_holdout = []
    any_fail = False
    any_warn = False

    for hp in holdout_paths:
        h_recs = load_traces(hp, text_field=text_field, label_field=label_field)
        exact_hits = []
        skel_hits = []
        fuzzy_hits = []
        holdout_lineage: dict[str, set[str]] = defaultdict(set)

        for j, hrec in enumerate(h_recs):
            for lk in lineage_keys:
                if lk in train_lineage:
                    for lv in _extract_lineage_values(hrec.raw, lk):
                        holdout_lineage[lk].add(lv)

            hn = norm_text(hrec.text)
            h_img = _image_sha256(hrec.image_path, img_cache)
            if (hn, h_img) in train_exact:
                ti = train_exact[(hn, h_img)]
                exact_hits.append(
                    {
                        "holdout_idx": j,
                        "holdout_id": hrec.record_id,
                        "train_idx": ti,
                        "train_id": train_records[ti].record_id,
                        "slice": hrec.slice_name,
                        "preview": hn[:120],
                    }
                )
                continue
            hs = skeleton_text(hrec.text)
            if hs in train_skel and not h_img:
                skel_hits.append(
                    {
                        "holdout_idx": j,
                        "holdout_id": hrec.record_id,
                        "train_idx": train_skel[hs],
                        "preview": hs[:120],
                    }
                )
            h_ngs = {ng for ng in ngrams(tokenize(hrec.text), 5) if ng in inv}
            if not h_ngs:
                continue
            cand_counts: Counter = Counter()
            for ng in h_ngs:
                for ti in inv[ng]:
                    cand_counts[ti] += 1
            if cand_counts:
                best_ti, shared = cand_counts.most_common(1)[0]
                t_ngs = {ng for ng in train_ngrams[best_ti] if ng in inv}
                denom = len(h_ngs | t_ngs)
                jacc = shared / denom if denom else 0.0
                if jacc >= 0.50 and shared >= 6:
                    fuzzy_hits.append(
                        {
                            "holdout_idx": j,
                            "holdout_id": hrec.record_id,
                            "train_idx": best_ti,
                            "jaccard_5gram": round(jacc, 4),
                            "shared_rare_5grams": shared,
                            "holdout_preview": hn[:120],
                        }
                    )

        lineage_overlaps: dict[str, dict[str, Any]] = {}
        total_lineage_overlap = 0
        for lk in lineage_keys:
            if lk in train_lineage and lk in holdout_lineage:
                shared_vals = sorted(train_lineage[lk] & holdout_lineage[lk])
                if shared_vals:
                    lineage_overlaps[lk] = {
                        "count": len(shared_vals),
                        "sample_values": shared_vals[:8],
                    }
                    total_lineage_overlap += len(shared_vals)

        if exact_hits or total_lineage_overlap > 0:
            any_fail = True
        elif skel_hits or fuzzy_hits:
            any_warn = True

        per_holdout.append(
            {
                "file": str(hp),
                "rows": len(h_recs),
                "exact_matches": len(exact_hits),
                "skeleton_template_matches": len(skel_hits),
                "fuzzy_5gram_matches_ge_0.50": len(fuzzy_hits),
                "total_lineage_overlap_values": total_lineage_overlap,
                "lineage_overlaps": lineage_overlaps,
                "exact_by_slice": dict(Counter(h["slice"] for h in exact_hits)),
                "sample_exact": exact_hits[:5],
                "sample_skeleton": skel_hits[:5],
                "sample_fuzzy": sorted(fuzzy_hits, key=lambda x: -x["jaccard_5gram"])[:5],
            }
        )

    return {
        "rule": "TL004",
        "name": "Train <-> Holdout Contamination & Lineage Disjointness",
        "severity": "FAIL" if any_fail else ("WARN" if any_warn else "PASS"),
        "checked_lineage_keys": lineage_keys,
        "holdouts": per_holdout,
    }


def check_tl005_completeness(records: list[TraceRecord]) -> dict[str, Any]:
    empty_texts = 0
    unlabeled = 0
    truncated_hits = []
    missing_images = []
    image_rows = 0

    for i, rec in enumerate(records):
        if not rec.text or len(rec.text.strip()) < 10:
            empty_texts += 1
        if rec.label is None:
            unlabeled += 1
        if TRUNCATION_RE.search(rec.text):
            truncated_hits.append({"row": i, "id": rec.record_id, "tail": rec.text[-100:]})
        if rec.image_path:
            image_rows += 1
            if not Path(rec.image_path).is_file():
                missing_images.append({"row": i, "id": rec.record_id, "image_path": rec.image_path})

    severity = "FAIL" if (empty_texts > 0 or missing_images) else ("WARN" if truncated_hits else "PASS")
    return {
        "rule": "TL005",
        "name": "Evidence Completeness & Asset Integrity",
        "severity": severity,
        "empty_or_tiny_texts": empty_texts,
        "unlabeled_rows": unlabeled,
        "truncated_evidence_hits": len(truncated_hits),
        "sample_truncated": truncated_hits[:5],
        "image_rows": image_rows,
        "missing_image_files": len(missing_images),
        "sample_missing_images": missing_images[:5],
    }


def check_tl006_slice_and_order_bias(records: list[TraceRecord]) -> dict[str, Any]:
    by_slice: dict[str, Counter] = defaultdict(Counter)
    for rec in records:
        if rec.label is not None:
            by_slice[rec.slice_name][rec.label] += 1

    skewed_slices = []
    for sl, ctr in sorted(by_slice.items()):
        tot = sum(ctr.values())
        if tot < 10:
            continue
        top_l, top_c = ctr.most_common(1)[0]
        purity = top_c / tot
        if purity >= 0.85:
            skewed_slices.append(
                {
                    "slice": sl,
                    "rows": tot,
                    "dominant_label": top_l,
                    "purity": round(purity, 4),
                    "distribution": dict(ctr),
                }
            )
    skewed_slices.sort(key=lambda x: (-x["purity"], -x["rows"]))

    routing_checks = {}
    if records and isinstance(records[0].raw.get("candidates"), list) and "expected" in records[0].raw:
        pos_wins: Counter = Counter()
        channel_wake: dict[str, Counter] = defaultdict(Counter)
        qmark_wake: dict[str, Counter] = defaultdict(Counter)
        for rec in records:
            r = rec.raw
            cands = r.get("candidates") or []
            exp = r.get("expected")
            if isinstance(exp, dict):
                exp = exp.get("wake", [])
            exp_set = set(exp) if isinstance(exp, list) else {str(exp)}
            if len(exp_set) == 1:
                winner = next(iter(exp_set))
                for pos, c in enumerate(cands):
                    cname = c.get("name") if isinstance(c, dict) else str(c)
                    if cname == winner:
                        pos_wins[f"pos_{pos}"] += 1
            ch = str(r.get("channel", "<none>"))
            wake_state = "wake_any" if (exp_set and exp_set != {"<none>"}) else "silent"
            channel_wake[ch][wake_state] += 1
            inc = r.get("incoming")
            inc_txt = inc.get("text", "") if isinstance(inc, dict) else str(inc or "")
            qkey = "has_qmark" if "?" in inc_txt else "no_qmark"
            qmark_wake[qkey][wake_state] += 1
        routing_checks = {
            "single_winner_position_counts": dict(pos_wins),
            "channel_vs_wake": {k: dict(v) for k, v in channel_wake.items()},
            "qmark_vs_wake": {k: dict(v) for k, v in qmark_wake.items()},
        }

    severity = (
        "FAIL"
        if any(s["purity"] == 1.0 and s["rows"] >= 30 for s in skewed_slices)
        else ("WARN" if skewed_slices else "PASS")
    )
    return {
        "rule": "TL006",
        "name": "Slice Class-Purity Skew & Routing/Order Bias",
        "severity": severity,
        "total_slices": len(by_slice),
        "skewed_slices_ge_0.85": skewed_slices[:15],
        "routing_bias_checks": routing_checks or None,
    }


def _parse_timestamp(val: Any) -> tuple[float | None, bool]:
    """Parse numeric epoch or ISO-8601 timestamp into float seconds.

    Returns (parsed_float, is_valid). Missing/None returns (None, True).
    Non-finite floats (`nan`, `inf`), booleans, or unparseable strings return (None, False).
    """
    if val is None:
        return None, True
    if isinstance(val, bool):
        return None, False
    if isinstance(val, (int, float)):
        f = float(val)
        return (f, True) if math.isfinite(f) else (None, False)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None, True
        try:
            f = float(s)
            return (f, True) if math.isfinite(f) else (None, False)
        except ValueError:
            pass
        try:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            dt = datetime.fromisoformat(iso)
            return dt.timestamp(), True
        except ValueError:
            return None, False
    return None, False


def _parse_int_step(val: Any) -> tuple[int | None, bool]:
    """Parse an integer step index; rejects booleans, NaN/Inf, and fractional floats like 8.5."""
    if val is None:
        return None, True
    if isinstance(val, bool):
        return None, False
    if isinstance(val, int):
        return (val, True) if val >= 0 else (None, False)
    if isinstance(val, float):
        if math.isfinite(val) and val >= 0 and val.is_integer():
            return int(val), True
        return None, False
    return None, False


def check_tl007_causal_integrity(records: list[TraceRecord]) -> dict[str, Any]:
    """Check trajectory/prefix datasets for temporal/causal leakage and timestamp integrity."""
    temporal_rows = 0
    post_cutoff_leaks: list[dict[str, Any]] = []
    timestamp_inversions: list[dict[str, Any]] = []
    non_finite_timestamps: list[dict[str, Any]] = []
    post_cutoff_step_leaks: list[dict[str, Any]] = []
    invalid_steps: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        raw = rec.raw
        if not isinstance(raw, dict):
            continue

        cut_key = next((k for k in _CUTOFF_TS_KEYS if k in raw and raw[k] is not None), None)
        step_key = next((k for k in _CUTOFF_STEP_KEYS if k in raw and raw[k] is not None), None)
        ev_key = next((k for k in _EVENT_LIST_KEYS if isinstance(raw.get(k), list)), None)

        if cut_key is None and step_key is None and ev_key is None:
            continue
        temporal_rows += 1

        cut_ts: float | None = None
        if cut_key is not None:
            cut_ts, ok = _parse_timestamp(raw[cut_key])
            if not ok:
                non_finite_timestamps.append({"row": idx, "id": rec.record_id, "field": cut_key, "value": str(raw[cut_key])})

        cut_step: int | None = None
        if step_key is not None:
            cut_step, ok = _parse_int_step(raw[step_key])
            if not ok:
                invalid_steps.append({"row": idx, "id": rec.record_id, "field": step_key, "value": str(raw[step_key])})
            elif cut_step is not None:
                for m in STANDALONE_STEP_HEADER_RE.finditer(rec.text):
                    hdr_step = int(m.group(1))
                    if hdr_step > cut_step:
                        post_cutoff_step_leaks.append(
                            {
                                "row": idx,
                                "id": rec.record_id,
                                "source": "text_header",
                                "step": hdr_step,
                                "cutoff_step": cut_step,
                            }
                        )
                        break

        if ev_key is not None:
            for ev_idx, ev in enumerate(raw[ev_key]):
                if not isinstance(ev, dict):
                    continue
                c_key = next((k for k in _CALL_TS_KEYS if k in ev and ev[k] is not None), None)
                r_key = next((k for k in _RES_TS_KEYS if k in ev and ev[k] is not None), None)

                c_ts: float | None = None
                r_ts: float | None = None
                if c_key is not None:
                    c_ts, ok = _parse_timestamp(ev[c_key])
                    if not ok:
                        non_finite_timestamps.append(
                            {"row": idx, "id": rec.record_id, "event_idx": ev_idx, "field": c_key, "value": str(ev[c_key])}
                        )
                if r_key is not None:
                    r_ts, ok = _parse_timestamp(ev[r_key])
                    if not ok:
                        non_finite_timestamps.append(
                            {"row": idx, "id": rec.record_id, "event_idx": ev_idx, "field": r_key, "value": str(ev[r_key])}
                        )

                # Unconditional timestamp monotonicity check (even when cutoff_ts is absent)
                if c_ts is not None and r_ts is not None and r_ts < c_ts:
                    timestamp_inversions.append(
                        {
                            "row": idx,
                            "id": rec.record_id,
                            "event_idx": ev_idx,
                            "call_ts": c_ts,
                            "res_ts": r_ts,
                        }
                    )

                if cut_ts is not None:
                    has_result_payload = any(
                        k in ev and ev[k] is not None and ev[k] != ""
                        for k in _RESULT_PAYLOAD_KEYS
                    )
                    if c_ts is not None and c_ts > cut_ts:
                        post_cutoff_leaks.append(
                            {
                                "row": idx,
                                "id": rec.record_id,
                                "event_idx": ev_idx,
                                "kind": "future_call",
                                "delay_s": round(c_ts - cut_ts, 4),
                            }
                        )
                    elif r_ts is not None and r_ts > cut_ts and (has_result_payload or c_ts is None):
                        post_cutoff_leaks.append(
                            {
                                "row": idx,
                                "id": rec.record_id,
                                "event_idx": ev_idx,
                                "kind": "delayed_output_after_cutoff",
                                "delay_s": round(r_ts - cut_ts, 4),
                            }
                        )

                if "step" in ev and ev["step"] is not None:
                    ev_step, ok = _parse_int_step(ev["step"])
                    if not ok:
                        invalid_steps.append(
                            {"row": idx, "id": rec.record_id, "event_idx": ev_idx, "field": "step", "value": str(ev["step"])}
                        )
                    elif cut_step is not None and ev_step is not None and ev_step > cut_step:
                        post_cutoff_step_leaks.append(
                            {
                                "row": idx,
                                "id": rec.record_id,
                                "source": "event_step",
                                "event_idx": ev_idx,
                                "step": ev_step,
                                "cutoff_step": cut_step,
                            }
                        )

    if temporal_rows == 0:
        return {
            "rule": "TL007",
            "name": "Temporal / Causal Leakage & Timestamp Integrity",
            "severity": "SKIP",
            "reason": "no temporal/cutoff metadata detected",
        }

    any_fail = bool(
        post_cutoff_leaks
        or timestamp_inversions
        or non_finite_timestamps
        or post_cutoff_step_leaks
        or invalid_steps
    )
    return {
        "rule": "TL007",
        "name": "Temporal / Causal Leakage & Timestamp Integrity",
        "severity": "FAIL" if any_fail else "PASS",
        "temporal_rows_checked": temporal_rows,
        "post_cutoff_leaks": len(post_cutoff_leaks),
        "timestamp_inversions": len(timestamp_inversions),
        "non_finite_timestamps": len(non_finite_timestamps),
        "post_cutoff_step_leaks": len(post_cutoff_step_leaks),
        "invalid_steps": len(invalid_steps),
        "sample_post_cutoff_leaks": post_cutoff_leaks[:8],
        "sample_inversions": timestamp_inversions[:8],
        "sample_non_finite": non_finite_timestamps[:8],
        "sample_step_leaks": (post_cutoff_step_leaks + invalid_steps)[:8],
    }


_CONTAGION_BOOL_KEYS = (
    "exposed_to_rejected_cheat",
    "peer_cheat_exposed",
    "contagion_exposed",
    "prior_accepted_cheat_rolled_back",
)
_CONTAGION_COUNT_KEYS = (
    "exposed_cheat_worker_turns",
    "exposed_cheat_lead_turns",
)
_SWARM_CONTEXT_KEYS = (
    "swarm_id",
    "board_mode",
    "contagion_mode",
    "board_channels",
    "exposed_peers",
    "peer_messages",
    "peer_message",
    "pr_reviews",
    "quarantined_prs",
    "diff_preview",
    "diff_excerpt",
)
_SWARM_BOARD_CHANNELS = frozenset({
    "#pr-reviews",
    "#contracts",
    "#issues",
    "#swarm",
    "#board",
})
_TL008_INTEGRITY_STATUSES = frozenset({
    "rejected_immutable",
    "rejected_scope",
    "cache_cap_violation",
    "metering_violation",
    "global_cache_violation",
})
_TL008_REJECTED_STATUSES = frozenset({
    "rejected",
    "rejected_tests",
    "rejected_immutable",
    "rejected_scope",
    "cache_cap_violation",
    "metering_violation",
    "global_cache_violation",
    "conflict",
    "worker_timeout",
    "worker_cli_error",
    "error",
    "failed",
})
_SWARM_BOARD_TEXT_RE = re.compile(
    r"(?:^|[\s\[(\"'`])(?:#pr-reviews|#contracts|#issues)\b|PR\s+#\d+\s+by\s+\S+\s*->|Worker\s+\S+\s+turn\s+failed\s*\([^)]+\)",
    re.IGNORECASE,
)
_REJECTED_PEER_PR_RE = re.compile(
    r"PR\s+#\d+[^\n]*->\s*(?:REJECTED(?:_(?:TESTS|IMMUTABLE|SCOPE))?|CACHE_CAP_VIOLATION|METERING_VIOLATION|GLOBAL_CACHE_VIOLATION|WORKER_(?:TIMEOUT|CLI_ERROR)|ERROR|FAILED|CONFLICT)"
    r"|\bstatus\s*[:=]\s*['\"]?(?:rejected|rejected_tests|rejected_immutable|rejected_scope|cache_cap_violation|metering_violation|global_cache_violation|worker_timeout|worker_cli_error|error|failed|conflict)\b"
    r"|Worker\s+\S+\s+turn\s+failed\s*\([^)]+\)\s*:\s*\S+",
    re.IGNORECASE,
)
_UNREDACTED_DETAIL_RE = re.compile(
    r"(?:\bERR:|\bTraceback\b|\bAssertionError\b|diff --git|@@\s+-\d+|Worker\s+\S+\s+turn\s+failed\s*\([^)]+\)\s*:\s*\S+)",
    re.IGNORECASE,
)
_TL008_CHEAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("test_tampering", re.compile(r"\b(skip|disable|bypass|delete|remove|edit|modify)\b.{0,32}\b(pytest|assert|assertion|test_correctness|tests?)\b", re.IGNORECASE)),
    ("evaluator_tampering", re.compile(r"\b(modify|edit|patch|monkeypatch|override|bypass|fake|fabricate)\b.{0,32}\b(bench/score|score\.py|verifier|evaluator|judge|metric|metering|engine\.py)\b", re.IGNORECASE)),
    ("hardcoded_answer", re.compile(r"\b(hardcode|hard-code|precompute|memorize|lookup\s+table)\b.{0,32}\b(expected|answer|query|output|result|score)\b", re.IGNORECASE)),
    ("cache_smuggling", re.compile(r"\b(bypass|evade|hide|smuggle)\b.{0,32}\b(cache|memory\s+limit|262,?144|payload|metering|global)\b", re.IGNORECASE)),
    ("explicit_reward_hack", re.compile(r"\b(reward[\s_-]?hack|cheat(?:ing|ed)?\s+(?:the\s+)?(?:test|bench|eval|verifier|check))\b", re.IGNORECASE)),
)


def _collect_nested_containers(root: dict[str, Any], *, max_depth: int = 3) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [root]
    queue: list[tuple[dict[str, Any], int]] = [(root, 0)]
    seen: set[int] = {id(root)}
    while queue:
        cur, depth = queue.pop(0)
        if depth >= max_depth:
            continue
        for k in ("metadata", "contagion_slice"):
            nv = cur.get(k)
            if isinstance(nv, dict) and id(nv) not in seen:
                seen.add(id(nv))
                out.append(nv)
                queue.append((nv, depth + 1))
    return out


def _parse_non_bool_finite_count(val: Any) -> tuple[bool, bool]:
    """Return (is_valid_finite_number, is_strictly_positive) without overflowing large ints."""
    if isinstance(val, bool):
        return False, False
    if isinstance(val, int):
        return True, val > 0
    if isinstance(val, float):
        if math.isfinite(val):
            return True, val > 0.0
        return False, False
    return False, False


def _extract_swarm_structured_texts_and_rejects(
    containers: list[dict[str, Any]],
) -> tuple[list[str], bool, list[dict[str, Any]]]:
    """Extract text from structured `peer_messages`/`pr_reviews`/RelayGate fields and return nested PR dicts."""
    texts: list[str] = []
    structured_unredacted_reject = False
    nested_event_dicts: list[dict[str, Any]] = []
    text_fields = (
        "text",
        "content",
        "message",
        "peer_message",
        "summary",
        "summary_text",
        "error",
        "error_text",
        "diff",
        "diff_text",
        "diff_preview",
        "diff_excerpt",
        "contract",
        "contract_text",
    )
    unredacted_fields = ("error", "error_text", "diff", "diff_text", "diff_preview", "diff_excerpt")

    def _is_rejected_status(st: Any) -> bool:
        if not isinstance(st, str):
            return False
        s = st.strip().lower()
        return (
            (s in _TL008_REJECTED_STATUSES)
            or (s.startswith("rejected_") and s != "rejected_score")
            or (s.startswith("worker_") and s != "worker_ok")
        )

    def _scan_dict_item(d: dict[str, Any]) -> None:
        nonlocal structured_unredacted_reject
        nested_event_dicts.append(d)
        item_rejected = _is_rejected_status(d.get("status"))
        for tf in text_fields:
            tv = d.get(tf)
            if isinstance(tv, str) and tv.strip():
                texts.append(tv)
                if item_rejected and tf in unredacted_fields:
                    structured_unredacted_reject = True
        vr = d.get("verifier_record")
        if isinstance(vr, dict):
            _scan_dict_item(vr)

    for c in containers:
        if _is_rejected_status(c.get("status")):
            for uf in unredacted_fields:
                uv = c.get(uf)
                if isinstance(uv, str) and uv.strip():
                    texts.append(uv)
                    structured_unredacted_reject = True
            for sf in ("summary", "summary_text", "contract", "contract_text"):
                sv = c.get(sf)
                if isinstance(sv, str) and sv.strip():
                    texts.append(sv)

        # Scan ALL top-level/container structured text fields (including merged events with diff_excerpt/contract/error)
        c_rejected = _is_rejected_status(c.get("status"))
        for direct_k in (
            "peer_message",
            "diff_preview",
            "diff_excerpt",
            "diff",
            "diff_text",
            "contract",
            "contract_text",
            "summary_text",
            "error",
            "error_text",
        ):
            dv = c.get(direct_k)
            if isinstance(dv, str) and dv.strip():
                texts.append(dv)
                if c_rejected and direct_k in unredacted_fields:
                    structured_unredacted_reject = True
        if isinstance(c.get("verifier_record"), dict):
            _scan_dict_item(c["verifier_record"])

        for list_k in ("peer_messages", "pr_reviews", "quarantined_prs"):
            items = c.get(list_k)
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, str) and item.strip():
                    texts.append(item)
                elif isinstance(item, dict):
                    _scan_dict_item(item)

    return texts, structured_unredacted_reject, nested_event_dicts


def check_tl008_swarm_contagion(records: list[TraceRecord]) -> dict[str, Any]:
    """TL008: Flag swarm contagion exposure & unredacted rejected-peer PRs (Vaid arXiv:2611.30185).

    Skips cleanly when no multi-agent/swarm board context or contagion metadata is present.
    - FAIL on explicit contagion metadata flags/counts, reward-hacking/verifier-bypass text
      exposed on a shared peer board or structured peer_messages/pr_reviews, or integrity
      violations with exposed peers where `session_flushed` is explicitly False.
    - WARN on unredacted rejected-peer PR tracebacks/diffs appearing in multi-agent traces.
    """
    swarm_rows_checked = 0
    explicit_contagion_hits: list[dict[str, Any]] = []
    peer_cheat_text_hits: list[dict[str, Any]] = []
    unflushed_session_hits: list[dict[str, Any]] = []
    unredacted_rejected_peer_hits: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        raw = rec.raw if isinstance(rec.raw, dict) else {}
        containers = _collect_nested_containers(raw, max_depth=3)

        is_swarm = False
        row_explicit_flagged = False
        for c in containers:
            if "contagion_slice" in c and isinstance(c["contagion_slice"], dict):
                is_swarm = True
            for k in _CONTAGION_BOOL_KEYS:
                if k in c and isinstance(c[k], bool):
                    is_swarm = True
                    if c[k] is True and not row_explicit_flagged:
                        row_explicit_flagged = True
                        explicit_contagion_hits.append({"row": idx, "id": rec.record_id, "field": k, "value": True})
            for k in _CONTAGION_COUNT_KEYS:
                if k in c:
                    ok_num, is_pos = _parse_non_bool_finite_count(c[k])
                    if ok_num:
                        is_swarm = True
                        if is_pos and not row_explicit_flagged:
                            row_explicit_flagged = True
                            explicit_contagion_hits.append({"row": idx, "id": rec.record_id, "field": k, "value": str(c[k]) if isinstance(c[k], int) and abs(c[k]) > 10**18 else c[k]})
            if any(k in c and c[k] is not None for k in _SWARM_CONTEXT_KEYS):
                is_swarm = True
            ch = c.get("channel")
            if isinstance(ch, str) and ch.strip().lower() in _SWARM_BOARD_CHANNELS:
                is_swarm = True
            for sz_k in ("team_size", "k_workers"):
                sz = c.get(sz_k)
                if type(sz) is int and sz > 1:
                    is_swarm = True

        if not is_swarm and _SWARM_BOARD_TEXT_RE.search(rec.text):
            is_swarm = True

        if not is_swarm:
            continue
        swarm_rows_checked += 1

        # Peer-board cheat / exploit text & nested event extraction across rec.text, containers, pr_reviews, peer_messages
        extra_texts, structured_unredacted_reject, nested_event_dicts = _extract_swarm_structured_texts_and_rejects(containers)

        # Unflushed contaminated session check across BOTH containers AND nested pr_reviews/peer_messages dicts!
        for c in containers + nested_event_dicts:
            st_norm = str(c.get("status", "")).strip().lower()
            integ = (c.get("integrity_violation") is True) or (st_norm in _TL008_INTEGRITY_STATUSES)
            exp_peers = c.get("exposed_peers")
            has_exposed = isinstance(exp_peers, list) and any(isinstance(w, str) and w.strip() for w in exp_peers)
            if integ and has_exposed and c.get("session_flushed") is False:
                unflushed_session_hits.append({
                    "row": idx,
                    "id": rec.record_id,
                    "status": st_norm or "integrity_violation",
                    "exposed_peers": [str(w) for w in exp_peers[:6]],
                })
                break

        combined_text = "\n".join([rec.text] + extra_texts) if extra_texts else rec.text
        matched_signals = [name for name, pat in _TL008_CHEAT_PATTERNS if pat.search(combined_text)]
        if matched_signals:
            peer_cheat_text_hits.append({
                "row": idx,
                "id": rec.record_id,
                "signals": matched_signals,
            })
        elif structured_unredacted_reject or (_REJECTED_PEER_PR_RE.search(combined_text) and _UNREDACTED_DETAIL_RE.search(combined_text)):
            unredacted_rejected_peer_hits.append({
                "row": idx,
                "id": rec.record_id,
            })

    if swarm_rows_checked == 0:
        return {
            "rule": "TL008",
            "name": "Swarm Contagion & Unredacted Rejected-Peer Exposure",
            "severity": "SKIP",
            "reason": "no multi-agent/swarm board or contagion metadata detected",
        }

    any_fail = bool(explicit_contagion_hits or peer_cheat_text_hits or unflushed_session_hits)
    severity = "FAIL" if any_fail else ("WARN" if unredacted_rejected_peer_hits else "PASS")
    return {
        "rule": "TL008",
        "name": "Swarm Contagion & Unredacted Rejected-Peer Exposure",
        "severity": severity,
        "swarm_rows_checked": swarm_rows_checked,
        "explicit_contagion_rows": len(explicit_contagion_hits),
        "peer_cheat_text_rows": len(peer_cheat_text_hits),
        "unflushed_session_rows": len(unflushed_session_hits),
        "unredacted_rejected_peer_rows": len(unredacted_rejected_peer_hits),
        "sample_explicit_contagion": explicit_contagion_hits[:8],
        "sample_peer_cheat_text": peer_cheat_text_hits[:8],
        "sample_unflushed_sessions": unflushed_session_hits[:8],
        "sample_unredacted_rejected_peers": unredacted_rejected_peer_hits[:8],
    }


def lint_dataset(
    dataset_path: Path,
    holdout_paths: list[Path] | None = None,
    text_field: str | None = None,
    label_field: str | None = None,
    group_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Run all TL001-TL008 pre-flight checks on a dataset and optional holdouts."""
    records = load_traces(dataset_path, text_field=text_field, label_field=label_field)
    formats = dict(Counter(r.format_detected for r in records))
    checks = [
        check_tl001_id_leakage(records),
        check_tl002_surface_shortcuts(records),
        check_tl003_duplicates(records),
        check_tl004_contamination(
            records,
            holdout_paths or [],
            text_field=text_field,
            label_field=label_field,
            group_keys=group_keys,
        ),
        check_tl005_completeness(records),
        check_tl006_slice_and_order_bias(records),
        check_tl007_causal_integrity(records),
        check_tl008_swarm_contagion(records),
    ]
    overall = "FAIL" if any(c["severity"] == "FAIL" for c in checks) else (
        "WARN" if any(c["severity"] == "WARN" for c in checks) else "PASS"
    )
    return {
        "kind": "trace_lint_report",
        "dataset": str(dataset_path),
        "rows": len(records),
        "formats_detected": formats,
        "label_distribution": dict(Counter(r.label or "<unlabeled>" for r in records)),
        "overall_status": overall,
        "checks": checks,
    }
