"""Universal zero-dependency loaders for agent traces, evals, and fine-tuning files.

Supports:
  - Generic JSONL and JSON arrays (Checkhound, Tinker, OpenAI chat JSONL, wake-sym-v2)
  - OpenTelemetry OTLP JSON exports (`resourceSpans`)
  - Langfuse / LangSmith trace exports (`traces` / `observations` / `runs`)
  - Local coding-agent session transcripts (Claude Code / Codex JSONL)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TraceRecord:
    """Normalized record representation used by linter and compiler modules."""

    record_id: str
    text: str
    label: str | None = None
    slice_name: str = "<unknown>"
    image_path: str | None = None
    format_detected: str = "generic"
    raw: dict[str, Any] = field(default_factory=dict)


def canonicalize_label(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, list):
        return ",".join(sorted(str(x) for x in val)) or "<none>"
    if isinstance(val, dict):
        if "wake" in val:
            return canonicalize_label(val["wake"])
        if "verdict" in val:
            return canonicalize_label(val["verdict"])
        return json.dumps(val, sort_keys=True, ensure_ascii=False)
    return str(val)


def _flatten_messages(messages: list[Any]) -> str:
    parts = []
    for msg in messages:
        if isinstance(msg, dict):
            role = msg.get("role") or msg.get("type") or "msg"
            content = msg.get("content")
            if isinstance(content, list):
                text_bits = []
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text" and item.get("text"):
                            text_bits.append(str(item["text"]))
                        elif item.get("type") == "tool_use":
                            text_bits.append(f"[tool_use:{item.get('name')}({json.dumps(item.get('input', {}), sort_keys=True)})]")
                        elif item.get("type") == "tool_result":
                            text_bits.append(f"[tool_result:{str(item.get('content', ''))[:300]}]")
                    else:
                        text_bits.append(str(item))
                content_str = " ".join(text_bits)
            else:
                content_str = str(content or "")
            parts.append(f"{role}: {content_str}")
        else:
            parts.append(str(msg))
    return "\n".join(parts)


def _extract_otlp_records(payload: dict[str, Any]) -> list[TraceRecord]:
    """Flatten OpenTelemetry OTLP JSON `resourceSpans` into per-trace records."""
    by_trace: dict[str, list[dict[str, Any]]] = {}
    for rs in payload.get("resourceSpans", []):
        for ss in rs.get("scopeSpans", []):
            for span in ss.get("spans", []):
                tid = str(span.get("traceId") or span.get("spanId") or "unknown")
                by_trace.setdefault(tid, []).append(span)

    records: list[TraceRecord] = []
    for tid, spans in by_trace.items():
        lines = []
        label = None
        slice_name = "otlp"
        for sp in spans:
            name = sp.get("name", "span")
            attrs = {}
            for kv in sp.get("attributes", []):
                key = kv.get("key")
                val_obj = kv.get("value", {})
                if isinstance(val_obj, dict) and val_obj:
                    attrs[key] = next(iter(val_obj.values()))
            if "gen_ai.system" in attrs:
                slice_name = str(attrs["gen_ai.system"])
            if "eval.verdict" in attrs:
                label = str(attrs["eval.verdict"])
            elif "eval.label" in attrs:
                label = str(attrs["eval.label"])
            lines.append(f"span={name} attrs={json.dumps(attrs, sort_keys=True, ensure_ascii=False)}")
        records.append(
            TraceRecord(
                record_id=tid,
                text="\n".join(lines),
                label=label,
                slice_name=slice_name,
                format_detected="otlp",
                raw={"traceId": tid, "spans": spans},
            )
        )
    return records


def _extract_id(row: dict[str, Any]) -> str:
    for k in ("case_id", "id", "row_id", "trace_id", "session_id", "sessionId", "uid"):
        if row.get(k) is not None:
            return str(row[k])
    return ""


def _extract_slice(row: dict[str, Any]) -> str:
    for k in ("surface", "source", "family", "slice", "domain", "project", "harness"):
        if row.get(k) is not None:
            return str(row[k])
    return "<unknown>"


def _extract_label(row: dict[str, Any], label_field: str | None = None) -> str | None:
    if label_field:
        return canonicalize_label(row.get(label_field))
    for k in ("expected_choice", "expected", "label", "verdict", "target", "class", "outcome"):
        if k in row and row[k] is not None:
            return canonicalize_label(row[k])
    # OpenAI SFT chat format: last assistant message as label if short (<64 chars)
    if isinstance(row.get("messages"), list) and row["messages"]:
        last = row["messages"][-1]
        if isinstance(last, dict) and last.get("role") == "assistant":
            content = str(last.get("content", "")).strip()
            if content and len(content) <= 48:
                return content
    return None


def _extract_text(row: dict[str, Any], text_field: str | None = None) -> tuple[str, str]:
    if text_field and text_field in row and row[text_field] is not None:
        val = row[text_field]
        return (val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, sort_keys=True)), "explicit"

    # Routing/multi-candidate format (e.g. wake-sym-v2)
    if "incoming" in row and "candidates" in row:
        parts = []
        if row.get("channel"):
            parts.append(f"channel: {row['channel']}")
        if row.get("delivery"):
            parts.append(f"delivery: {json.dumps(row['delivery'], ensure_ascii=False, sort_keys=True)}")
        parts.append(f"candidates: {json.dumps(row['candidates'], ensure_ascii=False, sort_keys=True)}")
        if row.get("history"):
            parts.append(f"history: {json.dumps(row['history'], ensure_ascii=False, sort_keys=True)}")
        parts.append(f"incoming: {json.dumps(row['incoming'], ensure_ascii=False, sort_keys=True)}")
        return "\n".join(parts), "routing_trace"

    # OpenAI / Tinker chat SFT format (exclude final assistant label message if it's used as label)
    if isinstance(row.get("messages"), list):
        msgs = row["messages"]
        if len(msgs) >= 2 and isinstance(msgs[-1], dict) and msgs[-1].get("role") == "assistant":
            last_content = str(msgs[-1].get("content", "")).strip()
            if len(last_content) <= 48:
                return _flatten_messages(msgs[:-1]), "chat_sft"
        return _flatten_messages(msgs), "chat_messages"

    # Claude Code / Codex local transcript event
    if "message" in row and isinstance(row["message"], dict) and row.get("type") in ("user", "assistant", "tool_result"):
        return _flatten_messages([row["message"]]), "harness_transcript"

    # Langfuse / LangSmith export row
    if "input" in row and "output" in row:
        inp = row["input"] if isinstance(row["input"], str) else json.dumps(row["input"], ensure_ascii=False, sort_keys=True)
        out = row["output"] if isinstance(row["output"], str) else json.dumps(row["output"], ensure_ascii=False, sort_keys=True)
        return f"INPUT:\n{inp}\nOUTPUT:\n{out}", "trace_io"

    for k in ("state", "prompt", "input", "text", "query", "content"):
        if k in row and row[k] is not None:
            val = row[k]
            return (val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, sort_keys=True)), "generic"

    return json.dumps(row, ensure_ascii=False, sort_keys=True), "raw_json"


def load_traces(
    path: Path,
    text_field: str | None = None,
    label_field: str | None = None,
) -> list[TraceRecord]:
    """Load and normalize a trace/eval/fine-tuning file into TraceRecord objects."""
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    rows: list[dict[str, Any]]
    if path.suffix.lower() == ".jsonl" or (raw_text.startswith("{") and "\n{" in raw_text):
        rows = [json.loads(line) for line in raw_text.split("\n") if line.strip()]
    else:
        data = json.loads(raw_text)
        if isinstance(data, dict) and "resourceSpans" in data:
            return _extract_otlp_records(data)
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict):
            rows = []
            for key in ("cases", "rows", "data", "items", "examples", "traces", "runs"):
                if isinstance(data.get(key), list):
                    rows = data[key]
                    break
            if not rows:
                rows = [data]
        else:
            raise ValueError(f"Unsupported JSON root type in {path}: {type(data).__name__}")

    records: list[TraceRecord] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            records.append(TraceRecord(record_id=str(idx), text=str(row)))
            continue
        text, fmt = _extract_text(row, text_field=text_field)
        img = row.get("image_path")
        records.append(
            TraceRecord(
                record_id=_extract_id(row) or str(idx),
                text=text,
                label=_extract_label(row, label_field=label_field),
                slice_name=_extract_slice(row),
                image_path=str(img) if img else None,
                format_detected=fmt,
                raw=row,
            )
        )
    return records
