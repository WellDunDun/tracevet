"""Half 1: Pre-flight Trace & Dataset Linter (Rules TL001-TL006).

Catches silent dataset/trace defects before you trust an eval or spend fine-tuning compute:
  TL001  ID / reference-tag / label-token leakage inside input text
  TL002  Spurious surface shortcuts & dumb Naive Bayes 5-fold CV probe
  TL003  Multimodal-aware exact duplicates, template collapse, and label conflicts
  TL004  Train <-> holdout contamination (exact, template skeleton, rare 5-gram Jaccard)
  TL005  Evidence completeness & asset integrity (empty, truncated, missing image files)
  TL006  Slice class-purity skew & multi-candidate routing/order/channel bias
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .loaders import TraceRecord, load_traces

TOKEN_RE = re.compile(r"[A-Za-z0-9_@./:-]{2,}")
REF_TAG_RE = re.compile(
    r"(\[Ref [^\]]+\]|\([a-z0-9_]+(?:_[a-z0-9]+){1,}\)|#[0-9]{2,}|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)
TRUNCATION_RE = re.compile(
    r"(\.\.\.\s*$|\[truncated\]|<truncated>|\[omitted\]|output omitted)", re.IGNORECASE
)
DIGIT_NORM_RE = re.compile(r"\b\d+\b")
HEX_NORM_RE = re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE)
WS_RE = re.compile(r"\s+")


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

        for m in REF_TAG_RE.findall(rec.text):
            pat = re.sub(r"\d+", "<N>", m)
            ref_tag_by_pattern[pat][rec.label or "<unlabeled>"] += 1
            if len(ref_tag_examples[pat]) < 3:
                ref_tag_examples[pat].append(m)

    leaky_tags = []
    for pat, ctr in ref_tag_by_pattern.items():
        total = sum(ctr.values())
        if total < 10:
            continue
        top_lbl, top_cnt = ctr.most_common(1)[0]
        purity = top_cnt / total
        if purity >= 0.85:
            leaky_tags.append(
                {
                    "pattern": pat,
                    "count": total,
                    "dominant_label": top_lbl,
                    "purity": round(purity, 4),
                    "distribution": dict(ctr),
                    "examples": ref_tag_examples[pat],
                }
            )
    leaky_tags.sort(key=lambda x: (-x["purity"], -x["count"]))

    is_fail = bool(
        id_exact_hits
        or id_part_hits
        or any(t["purity"] >= 0.95 and t["count"] >= 25 for t in leaky_tags)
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


def check_tl004_contamination(
    train_records: list[TraceRecord],
    holdout_paths: list[Path],
    text_field: str | None = None,
    label_field: str | None = None,
) -> dict[str, Any]:
    if not holdout_paths:
        return {
            "rule": "TL004",
            "name": "Train <-> Holdout Contamination",
            "severity": "SKIP",
            "reason": "no holdouts supplied",
        }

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

        for j, hrec in enumerate(h_recs):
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

        if exact_hits:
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
                "exact_by_slice": dict(Counter(h["slice"] for h in exact_hits)),
                "sample_exact": exact_hits[:5],
                "sample_skeleton": skel_hits[:5],
                "sample_fuzzy": sorted(fuzzy_hits, key=lambda x: -x["jaccard_5gram"])[:5],
            }
        )

    return {
        "rule": "TL004",
        "name": "Train <-> Holdout Contamination",
        "severity": "FAIL" if any_fail else ("WARN" if any_warn else "PASS"),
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


def lint_dataset(
    dataset_path: Path,
    holdout_paths: list[Path] | None = None,
    text_field: str | None = None,
    label_field: str | None = None,
) -> dict[str, Any]:
    """Run all TL001-TL006 pre-flight checks on a dataset and optional holdouts."""
    records = load_traces(dataset_path, text_field=text_field, label_field=label_field)
    formats = dict(Counter(r.format_detected for r in records))
    checks = [
        check_tl001_id_leakage(records),
        check_tl002_surface_shortcuts(records),
        check_tl003_duplicates(records),
        check_tl004_contamination(records, holdout_paths or [], text_field=text_field, label_field=label_field),
        check_tl005_completeness(records),
        check_tl006_slice_and_order_bias(records),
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
