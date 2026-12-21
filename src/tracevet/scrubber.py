"""Deterministic, provenance-logged trace/dataset scrubber (`tracevet scrub`).

Fixes concrete TL001/TL003/TL004 defects without silently mutating source files:
  - `--strip-ref-tags`: removes leaky `[Ref ...]` and parenthesized ID tags like `(tr2_att_133)`
  - `--dedupe`: multimodal-aware exact deduplication on `(normalized_text, image_sha256)`
  - `--drop-holdout-overlap`: drops any row matching a holdout file on exact `(text, image_sha256)`
Writes cleaned JSONL + a SHA-256 `.scrub-receipt.json` provenance audit.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .linter import _image_sha256, norm_text
from .loaders import load_traces

STRIP_REF_BRACKET_RE = re.compile(r"\s*\[Ref\s+[^\]]+\]")
STRIP_PAREN_ID_RE = re.compile(r"(?<![A-Za-z0-9_])[ \t]*\((?=[a-z0-9_]*\d)[a-z0-9]+(?:_[a-z0-9]+){1,}\)")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def _scrub_string(text: str) -> tuple[str, int]:
    """Remove leaky reference tags while preserving line structure."""
    count = 0

    def _sub_bracket(_m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return ""

    def _sub_paren(_m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return ""

    out = STRIP_REF_BRACKET_RE.sub(_sub_bracket, text)
    out = STRIP_PAREN_ID_RE.sub(_sub_paren, out)
    out = "\n".join(MULTI_SPACE_RE.sub(" ", line).rstrip() for line in out.splitlines())
    return out, count


def scrub_dataset(
    dataset_path: Path,
    out_path: Path,
    strip_ref_tags: bool = True,
    dedupe: bool = True,
    drop_holdouts: list[Path] | None = None,
    text_field: str | None = None,
    label_field: str | None = None,
) -> dict[str, Any]:
    """Scrub a JSON/JSONL dataset and emit a deterministic SHA-256 provenance receipt."""
    records = load_traces(dataset_path, text_field=text_field, label_field=label_field)
    input_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()

    img_cache: dict[str, str] = {}
    holdout_keys: set[tuple[str, str]] = set()
    for hp in drop_holdouts or []:
        for hrec in load_traces(hp, text_field=text_field, label_field=label_field):
            ht = hrec.text
            if strip_ref_tags:
                ht, _ = _scrub_string(ht)
            holdout_keys.add((norm_text(ht), _image_sha256(hrec.image_path, img_cache)))

    seen_keys: set[tuple[str, str]] = set()
    kept_rows: list[dict[str, Any]] = []
    tags_stripped_rows = 0
    tags_stripped_total = 0
    dropped_dupes = 0
    dropped_dupes_by_slice: Counter = Counter()
    dropped_holdout_overlap = 0
    dropped_overlap_by_slice: Counter = Counter()

    for rec in records:
        row = dict(rec.raw) if rec.raw else {"id": rec.record_id, "state": rec.text}
        cur_text = rec.text
        if strip_ref_tags:
            target_keys = [text_field] if text_field else ["state", "untrusted_raw", "prompt", "input", "text"]
            row_changed = False
            for k in target_keys:
                if k and isinstance(row.get(k), str):
                    cleaned, n_sub = _scrub_string(row[k])
                    if n_sub > 0:
                        row[k] = cleaned
                        tags_stripped_total += n_sub
                        row_changed = True
            cur_text, _ = _scrub_string(cur_text)
            if row_changed:
                tags_stripped_rows += 1

        key = (norm_text(cur_text), _image_sha256(rec.image_path, img_cache))

        if holdout_keys and key in holdout_keys:
            dropped_holdout_overlap += 1
            dropped_overlap_by_slice[rec.slice_name] += 1
            continue

        if dedupe and key in seen_keys:
            dropped_dupes += 1
            dropped_dupes_by_slice[rec.slice_name] += 1
            continue

        seen_keys.add(key)
        kept_rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in kept_rows) + ("\n" if kept_rows else "")
    out_path.write_text(payload, encoding="utf-8")
    output_sha256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    receipt_path = out_path.with_suffix(out_path.suffix + ".scrub-receipt.json")
    receipt = {
        "kind": "tracevet_scrub_receipt",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": str(dataset_path),
        "source_sha256": input_sha256,
        "output": str(out_path),
        "output_sha256": output_sha256,
        "options": {
            "strip_ref_tags": strip_ref_tags,
            "dedupe": dedupe,
            "drop_holdouts": [str(p) for p in (drop_holdouts or [])],
        },
        "counts": {
            "input_rows": len(records),
            "output_rows": len(kept_rows),
            "rows_with_tags_stripped": tags_stripped_rows,
            "total_tags_stripped": tags_stripped_total,
            "dropped_exact_duplicates": dropped_dupes,
            "dropped_holdout_overlaps": dropped_holdout_overlap,
        },
        "dropped_duplicates_by_slice": dict(dropped_dupes_by_slice),
        "dropped_overlaps_by_slice": dict(dropped_overlap_by_slice),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    receipt["receipt_path"] = str(receipt_path)
    return receipt
