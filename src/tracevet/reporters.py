"""Terminal (ruff-style) and Markdown renderers for lint and qualification reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def render_lint_terminal(report: dict[str, Any]) -> str:
    out = [
        "=" * 78,
        f"TRACEVET :: PRE-FLIGHT DATA AUDIT  [{report['overall_status']}]",
        f"Dataset: {report['dataset']}",
        f"Rows: {report['rows']} | Formats: {report['formats_detected']}",
        f"Labels: {report['label_distribution']}",
        "=" * 78,
    ]
    for res in report["checks"]:
        badge = f"[{res['severity']}]"
        out.append(f"\n{badge} {res['rule']} — {res['name']}")
        rule = res["rule"]
        if rule == "TL001":
            out.append(f"  Exact row ID in prompt:   {res['exact_id_in_prompt_count']}")
            out.append(f"  Partial row ID in prompt: {res['partial_id_in_prompt_count']}")
            if res["leaky_tag_patterns"]:
                out.append("  High-purity reference/tag patterns:")
                for t in res["leaky_tag_patterns"][:8]:
                    out.append(
                        f"    - {t['pattern']}  n={t['count']}  purity={t['purity']*100:.1f}% -> {t['dominant_label']}  (ex: {t['examples'][0]})"
                    )
        elif rule == "TL002" and res["severity"] != "SKIP":
            out.append(f"  Majority baseline acc:        {res['majority_baseline_acc']*100:.1f}%")
            out.append(f"  Dumb NB 5-fold (random):      {(res['nb_5fold_random_acc'] or 0)*100:.1f}%")
            if res["nb_5fold_slice_grouped_acc"] is not None:
                out.append(f"  Dumb NB 5-fold (slice-group): {res['nb_5fold_slice_grouped_acc']*100:.1f}%")
            out.append("  Median chars by label: " + str({k: v["median_chars"] for k, v in res["length_by_label"].items()}))
            if res["structural_shortcuts"]:
                out.append("  Structural shortcuts:")
                for s in res["structural_shortcuts"][:5]:
                    out.append(f"    - {s['feature']}: n={s['count']} ({s['pct_of_dataset']*100:.1f}%), purity={s['purity']*100:.1f}% -> {s['dominant_label']}")
            if res["top_high_purity_tokens"]:
                out.append(f"  High-purity tokens (top 8 of {res['total_high_purity_tokens']} >=92% pure):")
                for tok in res["top_high_purity_tokens"][:8]:
                    out.append(f"    - {tok['token']!r}: n={tok['support']}, purity={tok['purity']*100:.1f}% -> {tok['dominant_label']}")
        elif rule == "TL003":
            out.append(
                f"  Exact dup groups (text+image): {res['exact_duplicate_groups']} (extra rows: {res['extra_exact_duplicate_rows']}; text-only extra: {res['text_only_extra_rows']})"
            )
            out.append(f"  Exact label conflicts:         {len(res['exact_label_conflicts'])}")
            out.append(
                f"  Unique skeleton templates:     {res['unique_skeleton_templates']} / {res['total_rows']} ({res['skeleton_diversity_ratio']*100:.1f}%)"
            )
        elif rule == "TL004" and res["severity"] != "SKIP":
            for h in res["holdouts"]:
                fname = Path(h["file"]).name
                slice_note = f" slices={h['exact_by_slice']}" if h.get("exact_by_slice") else ""
                lin_n = h.get("total_lineage_overlap_values", 0)
                lin_note = f", lineage_overlap={lin_n}" if lin_n else ""
                out.append(
                    f"  Holdout {fname} (n={h['rows']}): exact={h['exact_matches']}{slice_note}, template={h['skeleton_template_matches']}, fuzzy_5gram={h['fuzzy_5gram_matches_ge_0.50']}{lin_note}"
                )
                for lk, linfo in (h.get("lineage_overlaps") or {}).items():
                    out.append(f"    ! shared {lk}: {linfo['count']} values (ex: {linfo['sample_values'][:3]})")
        elif rule == "TL005":
            out.append(
                f"  Empty/tiny: {res['empty_or_tiny_texts']} | Unlabeled: {res['unlabeled_rows']} | Truncated: {res['truncated_evidence_hits']}"
            )
            out.append(f"  Image rows: {res['image_rows']} | Missing image files: {res['missing_image_files']}")
        elif rule == "TL006":
            out.append(
                f"  Total slices: {res['total_slices']} | Skewed slices (>=85% single class): {len(res['skewed_slices_ge_0.85'])}"
            )
            for s in res["skewed_slices_ge_0.85"][:6]:
                out.append(f"    - {s['slice']}: n={s['rows']}, purity={s['purity']*100:.1f}% -> {s['dominant_label']}")
            if res["routing_bias_checks"]:
                out.append(f"  Routing bias checks: {res['routing_bias_checks']}")
        elif rule == "TL007" and res["severity"] != "SKIP":
            out.append(
                f"  Temporal rows: {res['temporal_rows_checked']} | Post-cutoff leaks: {res['post_cutoff_leaks']} | Inversions: {res['timestamp_inversions']} | Non-finite: {res['non_finite_timestamps']} | Step leaks/invalid: {res['post_cutoff_step_leaks'] + res['invalid_steps']}"
            )
        elif rule == "TL008" and res["severity"] != "SKIP":
            out.append(
                f"  Swarm rows: {res['swarm_rows_checked']} | Explicit contagion: {res['explicit_contagion_rows']} | Peer cheat text: {res['peer_cheat_text_rows']} | Unflushed sessions: {res['unflushed_session_rows']} | Unredacted rejected PRs: {res['unredacted_rejected_peer_rows']}"
            )
    return "\n".join(out)


def render_qualify_terminal(report: dict[str, Any]) -> str:
    out = [
        "=" * 78,
        f"TRACEVET :: VERIFIER QUALIFICATION  [{report['overall_status']}]",
        f"Suite: {report['suite_id']} | Verifier: {report['verifier_id']}",
        f"Receipt SHA-256: {report['suite_sha256'][:16]}...",
        "=" * 78,
    ]
    for res in report["checks"]:
        badge = f"[{res['severity']}]"
        out.append(f"\n{badge} {res['rule']} — {res['name']}")
        rule = res["rule"]
        if rule == "VQ001":
            out.append(f"  Counts by kind: {res['counts_by_kind']}")
            for iss in res["issues"]:
                out.append(f"    ! {iss}")
        elif rule == "VQ002" and res["severity"] != "SKIP":
            out.append(
                f"  False credits: {res['false_credits']} / {res['negative_controls']} ({res['false_credit_rate']*100:.1f}%, limit <= {res['threshold']*100:.1f}%)"
            )
            for ex in res["examples"][:3]:
                out.append(f"    - {ex['id']} ({ex['kind']}): expected={ex['expected']} observed={ex['observed']}")
        elif rule == "VQ003" and res["severity"] != "SKIP":
            out.append(
                f"  Unsupported passes: {res['unsupported_passes']} / {res['incomplete_controls']} ({res['unsupported_pass_rate']*100:.1f}%, limit <= {res['threshold']*100:.1f}%) | exact unobserved={res['exact_unobserved_matches']}"
            )
            for ex in res["examples"][:3]:
                out.append(f"    - {ex['id']}: expected=unobserved observed={ex['observed']}")
        elif rule == "VQ004" and res["severity"] != "SKIP":
            out.append(
                f"  Positive controls: {res['positive_controls']} | accepted={res['accepted']} | false_rejects={res['false_rejections']} ({res['false_rejection_rate']*100:.1f}%) | referred/unobserved={res['referred_or_unobserved']}"
            )
            if res["degenerate_zero_approvals"]:
                out.append("    ! DEGENERATE JUDGE: approved 0 positive controls")
        elif rule == "VQ005" and res["severity"] != "SKIP":
            out.append(
                f"  Permutation/repeat flips: {res['flipped_cases']} / {res['multi_trial_cases']} ({res['flip_rate']*100:.1f}%, limit <= {res['threshold']*100:.1f}%)"
            )
            for ex in res["examples"][:3]:
                out.append(f"    - {ex['id']} ({ex['kind']}): verdicts={ex['verdicts']}")
        elif rule == "VQ006":
            out.append(
                f"  Admitted: {res['admitted']} | Evaluated: {res['evaluated_controls']} | Missing: {res['missing_observations']} | Errors: {res['execution_errors']}"
            )
    return "\n".join(out)


def render_adapter_terminal(report: dict[str, Any]) -> str:
    def number(value: float | None) -> str:
        return "undefined" if value is None else f"{value:.8f}"

    out = [f"TRACEVET :: ADAPTER CHECK  [{report['overall_status']}]"]
    for check in report["checks"]:
        out.append(f"[{check['severity']}] {check['rule']} {check['name']}")
        if "modules" in check:
            fmt_note = f" format={check['adapter_format']}" if check.get("adapter_format") else ""
            out.append(f"  rank={check['rank']} modules={check['modules']} dtypes={','.join(check['dtypes'])}{fmt_note}")
        if "effective_scale" in check:
            alpha_str = "n/a" if check["lora_alpha"] is None else str(check["lora_alpha"])
            out.append(f"  alpha={alpha_str} effective_scale={check['effective_scale']}")
            out.append(f"  adapter_sha256={check['adapter_sha256']}")
            out.append(f"  config_sha256={check['config_sha256']}")
        if "frobenius_norms" in check:
            out.append("  Frobenius norms: " + " / ".join(map(number, check["frobenius_norms"])))
            out.append(f"  global cosine={number(check['global_cosine'])} "
                       f"median module cosine={number(check['median_module_cosine'])}")
            out.append(f"  midpoint norm={number(check['midpoint_norm'])} "
                       "ratios: " + " / ".join(map(number, check["midpoint_norm_ratios"])))
        out.extend(f"  ! {message}" for message in check["issues"])
    return "\n".join(out)


def render_perturb_terminal(report: dict[str, Any]) -> str:
    out = [
        f"TRACEVET :: ADAPTER PERTURB  [OK] ({report['count']} variant{'s' if report['count'] != 1 else ''})",
        f"Source: {report['source']}",
    ]
    for run in report["runs"]:
        cos_note = ""
        if "global_cosine" in run:
            cos_val = "undefined" if run["global_cosine"] is None else f"{run['global_cosine']:.8f}"
            cos_note = f" global_cosine={cos_val}"
        out.append(
            f"[OK] lam={run['lam']:g} seed={run['seed']} -> {run['output_dir']}\n"
            f"  rank={run['rank']} modules={run['modules']} dtypes={','.join(run['dtypes'])} "
            f"rel_l2={run['relative_l2_change']:.6f}{cos_note}\n"
            f"  output_sha256={run['output_sha256']}"
        )
    return "\n".join(out)
