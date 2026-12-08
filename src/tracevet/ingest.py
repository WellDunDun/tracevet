"""Local coding-agent trace importer (`tracevet ingest`).

Reads local Claude Code (`~/.claude/projects/**/*.jsonl`) and Codex CLI
(`~/.codex/sessions/**/*.jsonl`) session logs with zero external dependencies,
redacts local home paths by default, and emits normalized JSONL ready for
`tracevet lint`, `tracevet qualify`, and `tracevet compile`.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

SKILL_PATH_RE = re.compile(r"([A-Za-z0-9._-]+/SKILL\.md|SKILL\.md)", re.IGNORECASE)
HOME_DIR = str(Path.home())


def _redact(text: str, redact_paths: bool) -> str:
    if not redact_paths or not text:
        return text
    out = text.replace(HOME_DIR, "~")
    out = re.sub(r"/Users/[A-Za-z0-9._-]+", "~", out)
    out = re.sub(r"/home/[A-Za-z0-9._-]+", "~", out)
    return out


def _extract_claude_text(content: Any) -> tuple[str, list[str], int, list[str]]:
    """Return (text, tool_names, tool_errors, skills_read) from a Claude message content field."""
    if isinstance(content, str):
        return content, [], 0, SKILL_PATH_RE.findall(content)
    if not isinstance(content, list):
        return "", [], 0, []
    texts: list[str] = []
    tools: list[str] = []
    errors = 0
    skills: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "text" and item.get("text"):
            t = str(item["text"])
            texts.append(t)
            skills.extend(SKILL_PATH_RE.findall(t))
        elif itype == "tool_use":
            name = str(item.get("name") or "unknown_tool")
            tools.append(name)
            inp_str = json.dumps(item.get("input", {}), ensure_ascii=False)
            skills.extend(SKILL_PATH_RE.findall(inp_str))
        elif itype == "tool_result":
            if item.get("is_error"):
                errors += 1
            res_str = str(item.get("content", ""))
            skills.extend(SKILL_PATH_RE.findall(res_str))
    return "\n".join(texts), tools, errors, skills


def _iter_bounded_lines(path: Path, max_lines: int = 2000, max_line_bytes: int = 262_144):
    """Stream up to `max_lines` from a JSONL file without loading multi-100MB logs into RAM."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                if idx >= max_lines:
                    break
                if len(line) > max_line_bytes:
                    continue
                if line.strip():
                    yield line
    except OSError:
        return


def parse_claude_session(path: Path, redact_paths: bool = True) -> dict[str, Any] | None:
    """Parse one Claude Code JSONL transcript into a normalized session trace record."""
    session_id = path.stem
    project = path.parent.name
    first_user_prompt = ""
    user_turns = 0
    assistant_turns = 0
    tools_called: list[str] = []
    tool_errors = 0
    skills_read: list[str] = []
    timestamp = ""
    last_assistant_text = ""

    for line in _iter_bounded_lines(path):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not timestamp and obj.get("timestamp"):
            timestamp = str(obj["timestamp"])
        if obj.get("sessionId"):
            session_id = str(obj["sessionId"])
        otype = obj.get("type")
        msg = obj.get("message")
        if otype == "user" and isinstance(msg, dict):
            txt, _, errs, sk = _extract_claude_text(msg.get("content"))
            tool_errors += errs
            skills_read.extend(sk)
            clean = txt.strip()
            if clean and not clean.startswith("<command-message>") and not clean.startswith("<local-command"):
                user_turns += 1
                if not first_user_prompt:
                    first_user_prompt = clean
        elif otype == "assistant" and isinstance(msg, dict):
            txt, tools, errs, sk = _extract_claude_text(msg.get("content"))
            assistant_turns += 1
            tools_called.extend(tools)
            tool_errors += errs
            skills_read.extend(sk)
            if txt.strip():
                last_assistant_text = txt.strip()

    if not first_user_prompt:
        return None

    prompt_clean = _redact(first_user_prompt[:1500], redact_paths)
    final_clean = _redact(last_assistant_text[:800], redact_paths)
    project_clean = _redact(project, redact_paths)
    uniq_skills = sorted(set(skills_read))
    state = (
        f"Harness: claude-code\n"
        f"User request: {prompt_clean}\n"
        f"Tools called ({len(tools_called)}): {', '.join(tools_called[:20]) or 'none'}\n"
        f"Tool errors: {tool_errors}\n"
        f"Final response: {final_clean or '(none)'}"
    )
    return {
        "case_id": f"claude_{session_id[:16]}",
        "harness": "claude-code",
        "surface": f"claude:{project_clean[:40]}",
        "timestamp": timestamp,
        "user_turns": user_turns,
        "assistant_turns": assistant_turns,
        "tools_called": tools_called[:50],
        "tool_error_count": tool_errors,
        "skills_read": uniq_skills,
        "prompt": prompt_clean,
        "state": state,
    }


def parse_codex_session(path: Path, redact_paths: bool = True) -> dict[str, Any] | None:
    """Parse one Codex CLI session JSONL rollout into a normalized session trace record."""
    session_id = path.stem
    first_user_prompt = ""
    user_turns = 0
    tools_called: list[str] = []
    tool_errors = 0
    skills_read: list[str] = []
    timestamp = ""
    last_assistant_text = ""

    for line in _iter_bounded_lines(path):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not timestamp and obj.get("timestamp"):
            timestamp = str(obj["timestamp"])
        otype = obj.get("type")
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}

        if otype == "session_meta" and payload.get("id"):
            session_id = str(payload["id"])
        elif otype == "response_item":
            ptype = payload.get("type")
            role = payload.get("role")
            if ptype == "message" and role == "user":
                content = payload.get("content") or []
                txt_parts = [
                    str(c.get("text", ""))
                    for c in content
                    if isinstance(c, dict) and c.get("type") in ("input_text", "text")
                ]
                joined = "\n".join(txt_parts).strip()
                if joined and not joined.startswith("<environment_context>") and not joined.startswith("<permissions"):
                    user_turns += 1
                    if not first_user_prompt:
                        first_user_prompt = joined
            elif ptype == "message" and role == "assistant":
                content = payload.get("content") or []
                txt_parts = [
                    str(c.get("text", ""))
                    for c in content
                    if isinstance(c, dict) and c.get("type") in ("output_text", "text")
                ]
                joined = "\n".join(txt_parts).strip()
                if joined:
                    last_assistant_text = joined
            elif ptype in ("function_call", "custom_tool_call"):
                tname = str(payload.get("name") or "tool")
                tools_called.append(tname)
                skills_read.extend(SKILL_PATH_RE.findall(json.dumps(payload, ensure_ascii=False)))
            elif ptype in ("function_call_output", "custom_tool_call_output"):
                out_str = str(payload.get("output", ""))
                skills_read.extend(SKILL_PATH_RE.findall(out_str))
                if '"error"' in out_str.lower() or "traceback" in out_str.lower() or "exit code: 1" in out_str.lower():
                    tool_errors += 1

    if not first_user_prompt:
        return None

    prompt_clean = _redact(first_user_prompt[:1500], redact_paths)
    final_clean = _redact(last_assistant_text[:800], redact_paths)
    uniq_skills = sorted(set(skills_read))
    state = (
        f"Harness: codex\n"
        f"User request: {prompt_clean}\n"
        f"Tools called ({len(tools_called)}): {', '.join(tools_called[:20]) or 'none'}\n"
        f"Tool errors: {tool_errors}\n"
        f"Final response: {final_clean or '(none)'}"
    )
    return {
        "case_id": f"codex_{session_id[:16]}",
        "harness": "codex",
        "surface": "codex:local",
        "timestamp": timestamp,
        "user_turns": user_turns,
        "tools_called": tools_called[:50],
        "tool_error_count": tool_errors,
        "skills_read": uniq_skills,
        "prompt": prompt_clean,
        "state": state,
    }


def ingest_local_traces(
    out_path: Path,
    harness: str = "auto",
    source_dir: Path | None = None,
    limit: int = 100,
    redact_paths: bool = True,
) -> dict[str, Any]:
    """Scan local Claude Code and/or Codex session logs and emit normalized JSONL."""
    results: list[dict[str, Any]] = []
    scanned_files = 0
    by_harness: dict[str, int] = {}

    targets: list[tuple[str, Path]] = []
    if source_dir is not None:
        h = "claude-code" if harness == "claude-code" else ("codex" if harness == "codex" else "auto")
        targets.append((h, source_dir))
    else:
        if harness in ("auto", "claude-code"):
            targets.append(("claude-code", Path.home() / ".claude" / "projects"))
        if harness in ("auto", "codex"):
            targets.append(("codex", Path.home() / ".codex" / "sessions"))

    for h_kind, root in targets:
        if not root.exists():
            continue
        files = sorted(root.rglob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        for fp in files:
            if len(results) >= limit:
                break
            scanned_files += 1
            rec = None
            if h_kind == "claude-code":
                rec = parse_claude_session(fp, redact_paths=redact_paths)
            elif h_kind == "codex":
                rec = parse_codex_session(fp, redact_paths=redact_paths)
            else:
                rec = parse_claude_session(fp, redact_paths=redact_paths) or parse_codex_session(
                    fp, redact_paths=redact_paths
                )
            if rec is not None:
                results.append(rec)
                bh = rec["harness"]
                by_harness[bh] = by_harness.get(bh, 0) + 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + ("\n" if results else "")
    out_path.write_text(payload, encoding="utf-8")
    return {
        "output": str(out_path),
        "scanned_files": scanned_files,
        "ingested_sessions": len(results),
        "by_harness": by_harness,
        "paths_redacted": redact_paths,
    }
