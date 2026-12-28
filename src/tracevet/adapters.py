"""Read-only checks and deterministic perturbation for uniform-rank PEFT & MLX-LoRA adapters."""

from __future__ import annotations

import hashlib
import json
import math
import operator
import random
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
    adapter_format: str
    base: str | None
    revision: str | None
    mlx_repo: str | None
    mlx_rev: str | None
    targets: dict | None


def _io_dims(adapter_format: str, a: _Tensor, b: _Tensor) -> tuple[int, int]:
    """Return (in_dim, out_dim) for a LoRA (A, B) factor pair."""
    if adapter_format == "mlx_lora":
        return a.rows, b.cols
    return a.cols, b.rows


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


def _read_pairs(path: Path, rank: int, adapter_format: str = "peft") -> _Pairs:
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
            if adapter_format == "mlx_lora":
                match = re.fullmatch(r"(.+)\.lora_([ab])", name)
                if not match or not isinstance(info, dict):
                    raise ValueError(f"unsupported tensor {name!r}, expected MLX-LoRA lora_a/lora_b weights")
                module, raw_side = match.groups()
                side = raw_side.upper()
            else:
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
            if adapter_format == "mlx_lora":
                inner = cols if side == "A" else rows
            else:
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
                missing = "b" if "A" in group else "a"
                missing = missing if adapter_format == "mlx_lora" else missing.upper()
                raise ValueError(f"{module}: missing lora_{missing}")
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


def _resolve_dir_weights(path: Path) -> Path:
    peft_w = path / "adapter_model.safetensors"
    mlx_w = path / "adapters.safetensors"
    if not peft_w.exists() and mlx_w.exists():
        return mlx_w
    return peft_w


def _inputs(paths: list[Path]):
    """A standalone weights file can optionally be followed by its config."""
    files = []
    for path in paths:
        if path.name == "adapter_config.json" and files and files[-1][1] is None:
            files[-1] = (files[-1][0], path, False)
        elif path.suffix == ".safetensors":
            files.append((path, None, False))
        else:
            files.append((_resolve_dir_weights(path), path / "adapter_config.json", True))
    for weights, config, from_dir in files:
        label = (
            weights.parent.name
            if weights.name in ("adapter_model.safetensors", "adapters.safetensors")
            else weights.name
        )
        yield label or str(weights), weights, config or weights.with_name("adapter_config.json"), from_dir


def _inspect(label: str, weights: Path, config_path: Path, plan_path: Path | None,
             expected_rank: int | None, checks: list[_Check], *, from_dir: bool = False) -> _Adapter | None:
    integrity = _check("AD001", label)
    checks.append(integrity)
    current = integrity
    try:
        if from_dir:
            peft_w = weights.parent / "adapter_model.safetensors"
            mlx_w = weights.parent / "adapters.safetensors"
            if peft_w.exists() and mlx_w.exists():
                raise ValueError(
                    "ambiguous adapter directory: contains both adapter_model.safetensors and adapters.safetensors"
                )
        config_bytes = config_path.read_bytes()
        config = _object(config_bytes)
        has_peft_r = "r" in config
        has_mlx_params = "lora_parameters" in config or "fine_tune_type" in config
        if has_peft_r and has_mlx_params:
            raise ValueError("ambiguous adapter_config.json: mixes PEFT r with MLX lora_parameters")

        adapter_format = "mlx_lora" if has_mlx_params else "peft"
        integrity["adapter_format"] = adapter_format

        if adapter_format == "mlx_lora":
            ft_type = config.get("fine_tune_type", "lora")
            if ft_type != "lora":
                raise ValueError(f"unsupported MLX fine_tune_type {ft_type!r}; only 'lora' is supported")
            lp = config.get("lora_parameters")
            if not isinstance(lp, dict):
                raise ValueError("MLX lora_parameters must be a JSON object")
            if any(lp.get(k) for k in ("rank_pattern", "alpha_pattern", "use_dora")):
                raise ValueError("only uniform-rank, uniform-scale LoRA is supported")
            rank = lp.get("rank")
            if type(rank) is not int or rank <= 0:
                raise ValueError("MLX lora_parameters.rank must be a positive integer")
            if "num_layers" in config:
                nl = config["num_layers"]
                if type(nl) is not int or (nl <= 0 and nl != -1):
                    raise ValueError("MLX num_layers must be a positive integer or -1")
            integrity["rank"] = rank
            pairs = _read_pairs(weights, rank, adapter_format="mlx_lora")
            integrity["modules"] = len(pairs)
            integrity["dtypes"] = sorted({t.dtype for pair in pairs.values() for t in pair})
            if expected_rank is not None and expected_rank != rank:
                _issue(integrity, f"expected rank {expected_rank}, found {rank}")

            current = _check("AD002", label, adapter_format=adapter_format,
                             adapter_sha256=sha256_file(weights),
                             config_sha256=hashlib.sha256(config_bytes).hexdigest())
            checks.append(current)
            raw_scale = lp.get("scale")
            if type(raw_scale) not in (int, float) or not math.isfinite(raw_scale) or raw_scale <= 0:
                raise ValueError("MLX lora_parameters.scale must be finite and positive")
            alpha = None
            rs = False
            scale = float(raw_scale)
            current.update(lora_alpha=alpha, use_rslora=rs, effective_scale=scale)
        else:
            rank = config.get("r")
            if type(rank) is not int or rank <= 0:
                raise ValueError("config r must be a positive integer")
            integrity["rank"] = rank
            if config.get("peft_type", "LORA") != "LORA" or any(
                config.get(k) for k in ("rank_pattern", "alpha_pattern", "use_dora")
            ):
                raise ValueError("only uniform-rank, uniform-scale LoRA is supported")
            pairs = _read_pairs(weights, rank, adapter_format="peft")
            integrity["modules"] = len(pairs)
            integrity["dtypes"] = sorted({t.dtype for pair in pairs.values() for t in pair})
            if expected_rank is not None and expected_rank != rank:
                _issue(integrity, f"expected rank {expected_rank}, found {rank}")

            current = _check("AD002", label, adapter_format=adapter_format,
                             adapter_sha256=sha256_file(weights),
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
        config_model = _text(config, "model") if adapter_format == "mlx_lora" else None
        base = _text(config, "base_model_name_or_path") or config_model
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
        if adapter_format == "mlx_lora" and config_model and repo and config_model != repo:
            _issue(current, f"plan mlx_repo={repo!r} disagrees with config model={config_model!r}")
        repo = repo or config_model
        current.update(base_model_name_or_path=base, revision=revision, mlx_repo=repo, mlx_rev=rev)
        if not base and not (repo and rev):
            _issue(current, "missing base_model_name_or_path and no pinned plan base", "WARN")

        if "adapter_format" in plan:
            declared_fmt = _text(plan, "adapter_format")
            allowed = ("mlx_lora",) if adapter_format == "mlx_lora" else ("peft", "peft_fuse")
            if declared_fmt not in allowed:
                _issue(current, f"plan adapter_format={declared_fmt!r} disagrees with {adapter_format!r}")
        if "adapter_filename" in plan:
            declared_fname = _text(plan, "adapter_filename")
            if declared_fname and weights.name != declared_fname:
                _issue(current, f"plan adapter_filename={declared_fname!r} disagrees with {weights.name!r}")
        if "num_layers" in plan and "num_layers" in config:
            if type(plan["num_layers"]) is not int or plan["num_layers"] != config["num_layers"]:
                _issue(current, f"plan num_layers={plan['num_layers']!r} disagrees with config {config['num_layers']!r}")
        if "lora_parameters" in plan:
            plan_lp = plan["lora_parameters"]
            if not isinstance(plan_lp, dict):
                _issue(current, "plan lora_parameters must be an object")
            else:
                if "rank" in plan_lp and (type(plan_lp["rank"]) is not int or plan_lp["rank"] != rank):
                    _issue(integrity, f"plan lora_parameters.rank={plan_lp['rank']!r} disagrees with rank {rank}")
                if "scale" in plan_lp and (
                    type(plan_lp["scale"]) not in (float, int)
                    or not math.isclose(plan_lp["scale"], scale, rel_tol=1e-9)
                ):
                    _issue(current, f"plan lora_parameters.scale={plan_lp['scale']!r} disagrees with effective scale {scale}")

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
        }
        if alpha is not None:
            expected["lora_alpha"] = alpha
        for key, actual in expected.items():
            if key in plan and (type(plan[key]) is bool or plan[key] != actual):
                _issue(current, f"plan {key} mismatch (actual {actual})")
        if "targets" in plan:
            _validate_targets(plan["targets"], pairs)
        if plan_path and not (plan.keys() & (expected.keys() | {
            "targets", "rank", "r", "scale", "effective_scale", "base_model",
            "base_model_name_or_path", "base_revision", "mlx_repo", "mlx_rev",
            "adapter_format", "adapter_filename", "num_layers", "lora_parameters", "lora_alpha",
        })):
            _issue(current, "merge plan contains no recognized checks")
        return _Adapter(weights, pairs, rank, scale, adapter_format, base, revision, repo, rev, plan.get("targets"))
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        _issue(current, str(exc))
        return None


def _vectors(stream: BinaryIO, pair: tuple[_Tensor, _Tensor], adapter_format: str = "peft"):
    a, b = pair
    rows, cols = a.values(stream), b.values(stream)
    if adapter_format == "mlx_lora":
        # MLX LoRALinear: delta = scale * (lora_b.T @ lora_a.T), with lora_a=(in, r), lora_b=(r, out).
        # Rank component i uses column i of lora_a (len=in) and row i of lora_b (len=out).
        return [(rows[i::a.cols], cols[i * b.cols:(i + 1) * b.cols]) for i in range(b.rows)]
    # PEFT LoRA: delta = scale * (lora_B @ lora_A), with lora_A=(r, in), lora_B=(out, r).
    # One vector pair per rank component: rows of A and columns of B.
    return [(rows[i * a.cols:(i + 1) * a.cols], cols[i::b.cols]) for i in range(a.rows)]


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
            x = _vectors(f, left.pairs[name], left.adapter_format)
            y = _vectors(g, right.pairs[name], right.adapter_format)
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
    if left.adapter_format != right.adapter_format:
        _issue(check, f"different adapter formats ({left.adapter_format} vs {right.adapter_format})")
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
            if _io_dims(left.adapter_format, a, b) != _io_dims(right.adapter_format, c, d):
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


def _pack_values(values: list[float] | tuple[float, ...], dtype: str, name: str) -> bytes:
    if dtype == "BF16":
        packed = struct.pack(f"<{len(values)}f", *values)
        out = bytearray(2 * len(values))
        out[0::2], out[1::2] = packed[2::4], packed[3::4]
        raw = bytes(out)
        expanded = bytearray(4 * len(values))
        expanded[2::4], expanded[3::4] = raw[::2], raw[1::2]
        roundtrip = struct.unpack(f"<{len(values)}f", expanded)
    else:
        code = "e" if dtype == "F16" else "f"
        try:
            raw = struct.pack(f"<{len(values)}{code}", *values)
        except OverflowError as exc:
            raise ValueError(f"{name}: perturbed weights overflow {dtype}") from exc
        roundtrip = struct.unpack(f"<{len(values)}{code}", raw)
    if not all(map(math.isfinite, roundtrip)):
        raise ValueError(f"{name}: perturbed weights are non-finite in {dtype}")
    return raw


def _tensor_seed(seed: int, tensor_name: str) -> int:
    digest = hashlib.sha256(f"{seed}:{tensor_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _format_lam_tag(lam: float) -> str:
    return f"{lam:g}".replace(".", "p").replace("-", "m").replace("+", "")


def perturb_adapter(
    source: Path,
    out_dir: Path,
    *,
    lam: float,
    seed: int = 0,
    config_path: Path | None = None,
    expected_rank: int | None = None,
    merge_plan: Path | None = None,
    overwrite: bool = False,
    compute_cosine: bool = False,
    strict: bool = False,
) -> dict:
    """Create a deterministic, norm-matched Gaussian-perturbed copy of a LoRA adapter.

    For every LoRA factor tensor T:
        T(lam) = (1 - lam) * T + lam * R,   with ||R||_F == ||T||_F.

    Validates the source adapter with AD001/AD002 before writing any output files.
    """
    if type(lam) is bool or not isinstance(lam, (int, float)) or not math.isfinite(lam) or not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be a finite number in [0, 1], got {lam!r}")
    if type(seed) is bool or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    if config_path is not None:
        from_dir = source.is_dir()
        src_weights = _resolve_dir_weights(source) if from_dir else source
        src_config = config_path
        label = (
            src_weights.parent.name
            if src_weights.name in ("adapter_model.safetensors", "adapters.safetensors")
            else src_weights.name
        )
    else:
        inputs = list(_inputs([source]))
        if len(inputs) != 1:
            raise ValueError("supply exactly one source adapter")
        label, src_weights, src_config, from_dir = inputs[0]

    checks: list[_Check] = []
    adapter = _inspect(label, src_weights, src_config, merge_plan, expected_rank, checks, from_dir=from_dir)
    src_status = max((c["severity"] for c in checks), key=("PASS", "WARN", "FAIL").index)
    if adapter is None or src_status == "FAIL" or (strict and src_status == "WARN"):
        issues = [msg for c in checks for msg in c["issues"]]
        raise ValueError(f"source adapter failed pre-flight validation ({src_status}): {'; '.join(issues)}")

    weights_filename = "adapters.safetensors" if adapter.adapter_format == "mlx_lora" else "adapter_model.safetensors"
    dst_weights = out_dir / weights_filename
    dst_config = out_dir / "adapter_config.json"
    if dst_weights.resolve() == src_weights.resolve() or dst_config.resolve() == src_config.resolve():
        raise ValueError("output directory must differ from source adapter directory")
    if not overwrite and (dst_weights.exists() or dst_config.exists()):
        raise ValueError(f"output already exists in {out_dir} (pass overwrite=True / --overwrite to replace)")

    with src_weights.open("rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = _object(f.read(header_len))
        meta = header.pop("__metadata__", None)

    out_header: dict[str, Any] = {}
    if meta is not None:
        out_header["__metadata__"] = meta
    body = bytearray()
    total_orig_sq = 0.0
    total_out_sq = 0.0
    total_diff_sq = 0.0
    tensors = sorted((t for pair in adapter.pairs.values() for t in pair), key=lambda t: t.name)

    with src_weights.open("rb") as stream:
        for tensor in tensors:
            vals = tensor.values(stream)
            norm_sq = math.fsum(v * v for v in vals)
            total_orig_sq += norm_sq
            if lam == 0.0 or norm_sq == 0.0:
                out_vals: list[float] | tuple[float, ...] = vals
            else:
                rng = random.Random(_tensor_seed(seed, tensor.name))
                noise = [rng.gauss(0.0, 1.0) for _ in range(len(vals))]
                noise_sq = math.fsum(x * x for x in noise)
                scale = math.sqrt(norm_sq / noise_sq) if noise_sq > 0.0 else 0.0
                out_vals = [(1.0 - lam) * v + lam * scale * n for v, n in zip(vals, noise)]

            raw = _pack_values(out_vals, tensor.dtype, tensor.name)
            start = len(body)
            body.extend(raw)
            out_header[tensor.name] = {
                "dtype": tensor.dtype,
                "shape": [tensor.rows, tensor.cols],
                "data_offsets": [start, len(body)],
            }
            # Measure post-quantization norms/drift on the exact bytes written.
            if tensor.dtype == "BF16":
                expanded = bytearray(2 * len(raw))
                expanded[2::4], expanded[3::4] = raw[::2], raw[1::2]
                rt = struct.unpack(f"<{len(vals)}f", expanded)
            else:
                code = "e" if tensor.dtype == "F16" else "f"
                rt = struct.unpack(f"<{len(vals)}{code}", raw)
            total_out_sq += math.fsum(v * v for v in rt)
            total_diff_sq += math.fsum((a - b) ** 2 for a, b in zip(vals, rt))

    header_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % 8)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_weights.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + body)
    dst_config.write_bytes(src_config.read_bytes())

    orig_norm = math.sqrt(total_orig_sq)
    out_norm = math.sqrt(total_out_sq)
    diff_norm = math.sqrt(total_diff_sq)

    result: dict[str, Any] = {
        "source": str(src_weights),
        "output_dir": str(out_dir),
        "output_weights": str(dst_weights),
        "output_config": str(dst_config),
        "adapter_format": adapter.adapter_format,
        "source_status": src_status,
        "lam": float(lam),
        "seed": seed,
        "rank": adapter.rank,
        "effective_scale": adapter.scale,
        "modules": len(adapter.pairs),
        "tensors": len(tensors),
        "dtypes": sorted({t.dtype for t in tensors}),
        "source_sha256": sha256_file(src_weights),
        "output_sha256": sha256_file(dst_weights),
        "config_sha256": sha256_file(dst_config),
        "orig_factor_frobenius": orig_norm,
        "perturbed_factor_frobenius": out_norm,
        "relative_l2_change": diff_norm / orig_norm if orig_norm > 0.0 else 0.0,
    }
    if compute_cosine:
        out_checks: list[_Check] = []
        dst_adapter = _inspect(out_dir.name, dst_weights, dst_config, None, adapter.rank, out_checks)
        if dst_adapter is None:
            raise ValueError("generated perturbed adapter failed post-write verification")
        geom = _geometry(adapter, dst_adapter)
        result["update_frobenius_norms"] = geom["frobenius_norms"]
        result["global_cosine"] = geom["global_cosine"]
        result["median_module_cosine"] = geom["median_module_cosine"]
    return result


def perturb_adapter_grid(
    source: Path,
    out_root: Path,
    *,
    lambdas: list[float],
    seeds: list[int],
    config_path: Path | None = None,
    expected_rank: int | None = None,
    merge_plan: Path | None = None,
    overwrite: bool = False,
    compute_cosine: bool = False,
    strict: bool = False,
) -> dict:
    """Generate one perturbed adapter (directly into out_root) or a (lam, seed) sweep."""
    if not lambdas or not seeds:
        raise ValueError("supply at least one --lam and one --seed")
    single = len(lambdas) == 1 and len(seeds) == 1
    plan_items: list[tuple[float, int, Path]] = []
    seen_dirs: set[Path] = set()
    for lam in lambdas:
        for seed in seeds:
            target_dir = out_root if single else out_root / f"lam_{_format_lam_tag(lam)}_seed_{seed}"
            resolved = target_dir.resolve()
            if resolved in seen_dirs:
                raise ValueError(f"duplicate or colliding (lam={lam}, seed={seed}) target directory: {target_dir}")
            seen_dirs.add(resolved)
            plan_items.append((lam, seed, target_dir))
    runs = [
        perturb_adapter(
            source,
            target_dir,
            lam=lam,
            seed=seed,
            config_path=config_path,
            expected_rank=expected_rank,
            merge_plan=merge_plan,
            overwrite=overwrite,
            compute_cosine=compute_cosine,
            strict=strict,
        )
        for lam, seed, target_dir in plan_items
    ]
    return {
        "source": str(source),
        "out_root": str(out_root),
        "count": len(runs),
        "lambdas": [float(x) for x in lambdas],
        "seeds": list(seeds),
        "runs": runs,
    }


def check_adapters(paths: list[Path], *, merge_plans: list[Path] | None = None,
                   expected_rank: int | None = None) -> dict:
    """Check each adapter, then compare all pairs in input order."""
    plans = merge_plans or []
    inputs = list(_inputs(paths))
    if not inputs or len(plans) > len(inputs):
        raise ValueError("supply at least one adapter and at most one plan per adapter")
    checks: list[_Check] = []
    adapters = []
    for i, (label, weights, config, from_dir) in enumerate(inputs):
        plan = plans[i] if i < len(plans) else None
        adapter = _inspect(label, weights, config, plan, expected_rank, checks, from_dir=from_dir)
        if adapter:
            adapters.append((label, adapter))
    for (a, left), (b, right) in combinations(adapters, 2):
        checks.append(_compare(left, right, f"{a} vs {b}"))
    status = max((c["severity"] for c in checks), key=("PASS", "WARN", "FAIL").index)
    return {"overall_status": status, "checks": checks}
