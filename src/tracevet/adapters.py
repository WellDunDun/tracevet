"""Read-only checks for uniform-rank PEFT LoRA adapters."""

from __future__ import annotations

import hashlib
import json
import math
import operator
import re
import statistics
import struct
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, BinaryIO

from .project import sha256_file

try:
    from math import sumprod as _dot
except ImportError:  # Python 3.10 and 3.11
    def _dot(x, y):
        return math.fsum(map(operator.mul, x, y))


@dataclass(frozen=True)
class _Tensor:
    name: str
    rows: int
    cols: int
    dtype: str
    offset: int
    size: int

    def values(self, stream: BinaryIO) -> tuple[float, ...]:
        stream.seek(self.offset)
        raw = stream.read(self.size)
        if len(raw) != self.size:
            raise ValueError(f"{self.name}: truncated tensor")
        if self.dtype == "BF16":
            # BF16 is the upper half of an IEEE binary32 word.
            expanded = bytearray(2 * self.size)
            expanded[2::4], expanded[3::4] = raw[::2], raw[1::2]
            raw = expanded
        code = "e" if self.dtype == "F16" else "f"
        return struct.unpack(f"<{self.rows * self.cols}{code}", raw)


_Pairs = dict[str, tuple[_Tensor, _Tensor]]
_Check = dict[str, Any]


@dataclass
class _Adapter:
    weights: Path
    pairs: _Pairs
    rank: int
    scale: float
    base: str | None
    revision: str | None
    mlx_repo: str | None
    mlx_rev: str | None
    targets: dict | None


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _object(raw: bytes) -> dict:
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _ints(value: Any, minimum: int) -> bool:
    return (isinstance(value, list) and len(value) == 2
            and all(type(n) is int and n >= minimum for n in value))


def _read_pairs(path: Path, rank: int) -> _Pairs:
    size = path.stat().st_size
    factors: dict[str, dict[str, _Tensor]] = {}
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= min(size - 8, 100_000_000):
            raise ValueError("invalid safetensors header length")
        header = _object(stream.read(length))
        header.pop("__metadata__", None)
        start = 8 + length
        for name, info in header.items():
            match = re.fullmatch(r"(.+)\.lora_([AB])(?:\.([^.]+))?\.weight", name)
            if not match or not isinstance(info, dict):
                raise ValueError(f"unsupported tensor {name!r}, expected linear LoRA weights")
            module, side, tag = match.groups()
            if tag:
                module += f"[{tag}]"
            dtype = info.get("dtype")
            if dtype not in ("F32", "F16", "BF16"):
                raise ValueError(f"{name}: unsupported dtype {dtype!r}")
            if not _ints(info.get("shape"), 1) or not _ints(info.get("data_offsets"), 0):
                raise ValueError(f"{name}: invalid shape or data_offsets")
            rows, cols = info["shape"]
            inner = rows if side == "A" else cols
            if inner != rank:
                raise ValueError(f"{name}: tensor rank {inner} != config r={rank}")
            lo, hi = info["data_offsets"]
            if hi - lo != rows * cols * (4 if dtype == "F32" else 2) or start + hi > size:
                raise ValueError(f"{name}: data_offsets disagree with shape or file size")
            group = factors.setdefault(module, {})
            if side in group:
                raise ValueError(f"{name}: duplicate factor")
            group[side] = _Tensor(name, rows, cols, dtype, start + lo, hi - lo)

        if not factors:
            raise ValueError("no LoRA weights")
        pairs = {}
        for module, group in sorted(factors.items()):
            if len(group) != 2:
                raise ValueError(f"{module}: missing lora_{'B' if 'A' in group else 'A'}")
            pairs[module] = group["A"], group["B"]

        tensors = [t for pair in pairs.values() for t in pair]
        for tensor in sorted(tensors, key=lambda t: t.offset):
            if tensor.offset != start:
                raise ValueError(f"{tensor.name}: gap or overlap in tensor data")
            if not all(map(math.isfinite, tensor.values(stream))):
                raise ValueError(f"{tensor.name}: non-finite weights")
            start += tensor.size
        if start != size:
            raise ValueError("unreferenced bytes after tensor data")
    return pairs


def _check(rule: str, name: str, **fields) -> _Check:
    return dict(rule=rule, name=name, severity="PASS", issues=[], **fields)


def _issue(check: _Check, message: str, severity: str = "FAIL") -> None:
    if check["severity"] != "FAIL":
        check["severity"] = severity
    check["issues"].append(message)


def _text(obj: dict, key: str) -> str | None:
    value = obj.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value.strip() or None


def _validate_targets(targets: dict, pairs: _Pairs) -> None:
    remaining = {a.name: (a, b) for a, b in pairs.values()}
    if not isinstance(targets, dict):
        raise ValueError("plan targets must map projections to slices")
    for target, slices in targets.items():
        if not isinstance(slices, list) or not slices:
            raise ValueError(f"{target}: invalid target slices")
        spans = []
        for item in slices:
            if not isinstance(item, dict) or not isinstance(item.get("a"), str):
                raise ValueError(f"{target}: invalid slice")
            pair = remaining.pop(item["a"], None)
            if not pair or pair[1].name != item.get("b"):
                raise ValueError(f"{target}: unknown, repeated or mismatched factor pair")
            start = item.get("start", 0)
            if type(start) is not int or start < 0:
                raise ValueError(f"{target}: invalid slice start")
            spans.append((start, start + pair[1].rows))
        spans.sort()
        if any(x[1] > y[0] for x, y in zip(spans, spans[1:])):
            raise ValueError(f"{target}: overlapping output slices")
    if remaining:
        raise ValueError(f"plan targets omit {len(remaining)} factor pairs")


def _inputs(paths: list[Path]):
    """A standalone weights file can optionally be followed by its config."""
    files = []
    for path in paths:
        if path.name == "adapter_config.json" and files and files[-1][1] is None:
            files[-1] = (files[-1][0], path)
        elif path.suffix == ".safetensors":
            files.append((path, None))
        else:
            files.append((path / "adapter_model.safetensors", path / "adapter_config.json"))
    for weights, config in files:
        label = weights.parent.name if weights.name == "adapter_model.safetensors" else weights.name
        yield label or str(weights), weights, config or weights.with_name("adapter_config.json")


def _inspect(label: str, weights: Path, config_path: Path, plan_path: Path | None,
             expected_rank: int | None, checks: list[_Check]) -> _Adapter | None:
    integrity = _check("AD001", label)
    checks.append(integrity)
    current = integrity
    try:
        config_bytes = config_path.read_bytes()
        config = _object(config_bytes)
        rank = config.get("r")
        if type(rank) is not int or rank <= 0:
            raise ValueError("config r must be a positive integer")
        integrity["rank"] = rank
        if config.get("peft_type", "LORA") != "LORA" or any(
            config.get(k) for k in ("rank_pattern", "alpha_pattern", "use_dora")
        ):
            raise ValueError("only uniform-rank, uniform-scale LoRA is supported")
        pairs = _read_pairs(weights, rank)
        integrity["modules"] = len(pairs)
        integrity["dtypes"] = sorted({t.dtype for pair in pairs.values() for t in pair})
        if expected_rank is not None and expected_rank != rank:
            _issue(integrity, f"expected rank {expected_rank}, found {rank}")

        current = _check("AD002", label, adapter_sha256=sha256_file(weights),
                         config_sha256=hashlib.sha256(config_bytes).hexdigest())
        checks.append(current)
        alpha = config.get("lora_alpha")
        rs = config.get("use_rslora", False)
        if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("lora_alpha must be finite and positive")
        if type(rs) is not bool:
            raise ValueError("use_rslora must be boolean")
        scale = alpha / (math.sqrt(rank) if rs else rank)
        current.update(lora_alpha=alpha, use_rslora=rs, effective_scale=scale)
        plan = _object(plan_path.read_bytes()) if plan_path else {}
        base = _text(config, "base_model_name_or_path")
        for key in ("base_model_name_or_path", "base_model"):
            declared = _text(plan, key)
            if base and declared and base != declared:
                _issue(current, f"plan {key}={declared!r} disagrees with {base!r}")
            base = base or declared
        revision = _text(config, "revision")
        declared_rev = _text(plan, "base_revision")
        if revision and declared_rev and revision != declared_rev:
            _issue(current, "plan base_revision disagrees with config revision")
        revision = revision or declared_rev
        repo, rev = _text(plan, "mlx_repo"), _text(plan, "mlx_rev")
        current.update(base_model_name_or_path=base, revision=revision, mlx_repo=repo, mlx_rev=rev)
        if not base and not (repo and rev):
            _issue(current, "missing base_model_name_or_path and no pinned plan base", "WARN")

        for key in ("rank", "r"):
            if key in plan and (type(plan[key]) is not int or plan[key] != rank):
                _issue(integrity, f"plan {key}={plan[key]!r} disagrees with rank {rank}")
        for key in ("scale", "effective_scale"):
            if key in plan and (type(plan[key]) not in (float, int)
                                or not math.isclose(plan[key], scale, rel_tol=1e-9)):
                _issue(current, f"plan {key}={plan[key]!r} disagrees with effective scale {scale}")
        expected = {
            "adapter_sha256": current["adapter_sha256"],
            "config_sha256": current["config_sha256"],
            "adapter_config_sha256": current["config_sha256"],
            "adapter_bytes": weights.stat().st_size, "n_factor_pairs": len(pairs),
            "lora_alpha": alpha,
        }
        for key, actual in expected.items():
            if key in plan and (type(plan[key]) is bool or plan[key] != actual):
                _issue(current, f"plan {key} mismatch (actual {actual})")
        if "targets" in plan:
            _validate_targets(plan["targets"], pairs)
        if plan_path and not (plan.keys() & (expected.keys() | {
            "targets", "rank", "r", "scale", "effective_scale", "base_model",
            "base_model_name_or_path", "base_revision", "mlx_repo", "mlx_rev",
        })):
            _issue(current, "merge plan contains no recognized checks")
        return _Adapter(weights, pairs, rank, scale, base, revision, repo, rev, plan.get("targets"))
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        _issue(current, str(exc))
        return None


def _vectors(stream: BinaryIO, pair: tuple[_Tensor, _Tensor]):
    a, b = pair
    # One vector pair per rank component: rows of A and columns of B.
    rows, cols = a.values(stream), b.values(stream)
    return [(rows[i*a.cols:(i+1)*a.cols], cols[i::b.cols]) for i in range(a.rows)]


def _inner(left, right) -> float:
    # <B A, D C>_F = sum((B.T @ D) * (A @ C.T)). Exploit symmetry for self-products.
    if left is right:
        return math.fsum((1 if i == j else 2) * _dot(a, c) * _dot(b, d)
                         for i, (a, b) in enumerate(left)
                         for j, (c, d) in enumerate(right[:i+1]))
    return math.fsum(_dot(a, c) * _dot(b, d) for a, b in left for c, d in right)


def _geometry(left: _Adapter, right: _Adapter) -> dict:
    squares_l, squares_r, products, cosines = [], [], [], []
    with left.weights.open("rb") as f, right.weights.open("rb") as g:
        for name in left.pairs:
            x, y = _vectors(f, left.pairs[name]), _vectors(g, right.pairs[name])
            xx = max(_inner(x, x), 0.0) * left.scale ** 2
            yy = max(_inner(y, y), 0.0) * right.scale ** 2
            xy = _inner(x, y) * left.scale * right.scale
            if not all(map(math.isfinite, (xx, yy, xy))):
                raise ValueError(f"{name}: non-finite update product")
            squares_l.append(xx)
            squares_r.append(yy)
            products.append(xy)
            if xx and yy:
                cosines.append(xy / (math.sqrt(xx) * math.sqrt(yy)))
    ll, rr, lr = map(math.fsum, (squares_l, squares_r, products))
    lnorm, rnorm = math.sqrt(ll), math.sqrt(rr)
    midpoint = 0.5 * math.sqrt(max(0.0, math.fsum((ll, rr, lr, lr))))
    return dict(frobenius_norms=[lnorm, rnorm],
                global_cosine=lr / (lnorm * rnorm) if ll and rr else None,
                median_module_cosine=statistics.median(cosines) if cosines else None,
                cosine_modules=len(cosines), midpoint_norm=midpoint,
                midpoint_norm_ratios=[midpoint / n if n else None for n in (lnorm, rnorm)])


def _compare(left: _Adapter, right: _Adapter, name: str) -> _Check:
    check = _check("AD003", name)
    for key in ("base", "revision", "mlx_repo", "mlx_rev", "targets"):
        a, b = getattr(left, key), getattr(right, key)
        if a and b and a != b:
            _issue(check, f"different {key}")
    if not ((left.base and right.base) or (left.mlx_repo and right.mlx_repo)):
        _issue(check, "no shared base identifier to compare", "WARN")
    if left.rank != right.rank:
        _issue(check, f"different ranks ({left.rank} vs {right.rank})", "WARN")
    if not math.isclose(left.scale, right.scale):
        _issue(check, f"different effective scales ({left.scale} vs {right.scale})", "WARN")
    if left.pairs.keys() != right.pairs.keys():
        _issue(check, f"different target modules: {sorted(left.pairs.keys() ^ right.pairs.keys())[:5]}")
    else:
        for key, (a, b) in left.pairs.items():
            c, d = right.pairs[key]
            if a.cols != c.cols or b.rows != d.rows:
                _issue(check, f"{key}: different input or output dimensions")
                break
    if check["severity"] != "FAIL":
        try:
            check.update(_geometry(left, right))
            if check["cosine_modules"] < len(left.pairs):
                _issue(check, "zero updates excluded from module cosine median", "WARN")
        except (OSError, ValueError, OverflowError) as exc:
            _issue(check, str(exc))
    return check


def check_adapters(paths: list[Path], *, merge_plans: list[Path] | None = None,
                   expected_rank: int | None = None) -> dict:
    """Check each adapter, then compare all pairs in input order."""
    plans = merge_plans or []
    inputs = list(_inputs(paths))
    if not inputs or len(plans) > len(inputs):
        raise ValueError("supply at least one adapter and at most one plan per adapter")
    checks: list[_Check] = []
    adapters = []
    for i, (label, weights, config) in enumerate(inputs):
        plan = plans[i] if i < len(plans) else None
        adapter = _inspect(label, weights, config, plan, expected_rank, checks)
        if adapter:
            adapters.append((label, adapter))
    for (a, left), (b, right) in combinations(adapters, 2):
        checks.append(_compare(left, right, f"{a} vs {b}"))
    status = max((c["severity"] for c in checks), key=("PASS", "WARN", "FAIL").index)
    return {"overall_status": status, "checks": checks}
