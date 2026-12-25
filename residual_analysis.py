#!/usr/bin/env python3
"""
Residual analysis v3.2: sink attribution, attention sinks, unembedding norms,
quantization comparison, tokenizer round-trip, run metadata and fingerprint diffs.

All public functions return fingerprint records (dicts) with a `type` and `measured: true`,
except compare_fingerprints / compare_quantized, which return a diff report.
Measurements are real forward passes or weight reads; nothing here is a placeholder.
Layer indices are 0-based (`layer_idx0`).
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch

from residual_scanner import _layer_stack, _resolve_layers, build_token_fingerprint

Records = List[Dict[str, Any]]
ModelOrFingerprint = Union[torch.nn.Module, Callable[..., Records], Records]


def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _as_input_ids(input_ids, device) -> torch.Tensor:
    t = input_ids if isinstance(input_ids, torch.Tensor) else torch.tensor(input_ids)
    if t.dim() == 1:
        t = t.unsqueeze(0)
    return t.to(device=device, dtype=torch.long)


def _out_tensor(out) -> torch.Tensor:
    return out[0] if isinstance(out, (tuple, list)) else out


# ---------------------------------------------------------------------------
# 1. Sink attribution
# ---------------------------------------------------------------------------

def _component_modules(layer) -> Dict[str, torch.nn.Module]:
    attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None) or getattr(layer, "attention", None)
    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
    if attn is None or mlp is None:
        raise AttributeError(
            "Could not find attention (self_attn) and MLP (mlp) submodules on a decoder layer; "
            "adjust _component_modules for this architecture."
        )
    return {"attention": attn, "mlp": mlp}


def _dim_stats(t: torch.Tensor, dims: Sequence[int]) -> List[Dict[str, Any]]:
    x = t.detach().float().reshape(-1, t.shape[-1])
    sq = x.pow(2)
    total = sq.sum().clamp_min(1e-30)
    rows = []
    for d in dims:
        rows.append(
            {
                "dim": int(d),
                "energy_frac": round(float(sq[:, d].sum() / total), 6),
                "signed_sum": round(float(x[:, d].sum()), 6),
                "signed_mean": round(float(x[:, d].mean()), 6),
                "abs_mean": round(float(x[:, d].abs().mean()), 6),
            }
        )
    return rows


def attribute_sink_writers(
    model,
    input_ids,
    dims: Iterable[int],
    layers: Iterable[int] = (6, 19, 39),
) -> Records:
    """
    Per layer, capture the attention output (self_attn, after o_proj) and the MLP output
    separately, and report what each writes into the given residual dimensions:
    energy_frac (share of that component's output energy in the dim), signed_sum / signed_mean
    (signed projection onto the dim, summed / averaged over batch and positions) and abs_mean.
    `larger_writer` names the component with the larger energy_frac in that dim.
    Also records the residual-stream value entering the layer (layer input) and leaving it
    (layer output) in the same dims, for reference.
    Returns one record per layer, type "sink_attribution".
    """
    dims = [int(d) for d in dims]
    layer_mods, layer_idx = _resolve_layers(model, layers)
    hidden = model.get_input_embeddings().weight.shape[1]
    bad = [d for d in dims if not 0 <= d < hidden]
    if bad:
        raise ValueError(f"dims {bad} out of range for hidden size {hidden}")

    captured: Dict[Tuple[int, str], torch.Tensor] = {}
    handles = []
    try:
        for li in layer_idx:
            layer = layer_mods[li]
            for name, mod in _component_modules(layer).items():
                def _h(m, inp, out, key=(li, name)):
                    captured[key] = _out_tensor(out).detach()
                handles.append(mod.register_forward_hook(_h))

            def _lh(m, inp, out, li=li):
                captured[(li, "layer_input")] = _out_tensor(inp).detach()
                captured[(li, "layer_output")] = _out_tensor(out).detach()
            handles.append(layer.register_forward_hook(_lh))
        model.eval()
        with torch.no_grad():
            model(input_ids=_as_input_ids(input_ids, _model_device(model)))
    finally:
        for h in handles:
            h.remove()

    records: Records = []
    for li in layer_idx:
        comps = {name: _dim_stats(captured[(li, name)], dims) for name in ("attention", "mlp")}
        per_dim = []
        for i, d in enumerate(dims):
            a, m = comps["attention"][i], comps["mlp"][i]
            if a["energy_frac"] > m["energy_frac"]:
                writer = "attention"
            elif m["energy_frac"] > a["energy_frac"]:
                writer = "mlp"
            else:
                writer = "tie"
            per_dim.append({"dim": d, "attention": a, "mlp": m, "larger_writer": writer})
        records.append(
            {
                "type": "sink_attribution",
                "layer_idx0": li,
                "dims": dims,
                "seq_len": int(_as_input_ids(input_ids, "cpu").shape[1]),
                "per_dim": per_dim,
                "layer_input": _dim_stats(captured[(li, "layer_input")], dims),
                "layer_output": _dim_stats(captured[(li, "layer_output")], dims),
                "measured": True,
            }
        )
    return records


# ---------------------------------------------------------------------------
# 2. Attention sink
# ---------------------------------------------------------------------------

def measure_attention_sink(model, input_ids, token_position: int = 0) -> Records:
    """
    Fraction of attention mass that each head puts on `token_position` (0-based key position),
    averaged over query positions. Per layer, reports mean and max over heads, plus per-head values.
    Requires attention weights: load the model with attn_implementation="eager".
    Raises RuntimeError if the model does not return attentions.
    Returns one record per layer, type "attention_sink".
    """
    ids = _as_input_ids(input_ids, _model_device(model))
    seq = int(ids.shape[1])
    pos = int(token_position)
    if pos < 0:
        pos += seq
    if not 0 <= pos < seq:
        raise ValueError(f"token_position {token_position} out of range for sequence length {seq}")
    model.eval()
    with torch.no_grad():
        out = model(input_ids=ids, output_attentions=True)
    attns = getattr(out, "attentions", None)
    if not attns or any(a is None for a in attns):
        impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
        raise RuntimeError(
            "The model did not return attention weights"
            + (f" (attn_implementation={impl!r})" if impl else "")
            + '. Load it with attn_implementation="eager" to measure attention sinks.'
        )
    records: Records = []
    for li, a in enumerate(attns):
        # a: (batch, heads, query, key)
        mass = a.detach().float()[..., pos].mean(dim=-1)  # (batch, heads), mean over queries
        per_head = mass.mean(dim=0)  # (heads,)
        records.append(
            {
                "type": "attention_sink",
                "layer_idx0": li,
                "token_position": pos,
                "seq_len": seq,
                "n_heads": int(per_head.numel()),
                "mean_over_heads": round(float(per_head.mean()), 6),
                "max_over_heads": round(float(per_head.max()), 6),
                "per_head": [round(float(v), 6) for v in per_head.tolist()],
                "measured": True,
            }
        )
    return records


# ---------------------------------------------------------------------------
# 3. Unembedding (lm_head) row norms
# ---------------------------------------------------------------------------

def _embeddings_tied(model) -> Optional[bool]:
    try:
        inp = model.get_input_embeddings().weight
        out = model.get_output_embeddings()
    except Exception:
        return None
    # Dynamically quantized Linear modules expose weight as a method, not a tensor.
    ow = getattr(out, "weight", None)
    if not isinstance(ow, torch.Tensor) or not isinstance(inp, torch.Tensor):
        cfg_tied = getattr(getattr(model, "config", None), "tie_word_embeddings", None)
        return bool(cfg_tied) if cfg_tied is not None else None
    return ow is inp or ow.data_ptr() == inp.data_ptr()


def _unembedding_weight(model) -> torch.Tensor:
    out = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if out is None or not hasattr(out, "weight"):
        raise AttributeError("Model has no output embedding (lm_head) with a weight.")
    w = out.weight
    if not isinstance(w, torch.Tensor) and callable(w):
        w = w()  # dynamically quantized Linear: weight is a method returning the dequantized/quantized tensor
    if w.is_quantized:
        w = w.dequantize()
    return w.detach()


def lm_head_row_norms(model, token_ids: Iterable[int]) -> Records:
    """
    L2 norm of the unembedding (lm_head) row for each token id, with its rank among all rows
    (1 = smallest norm). `embeddings_tied` says whether lm_head shares the input embedding weight;
    when tied, `identical_to_input_embedding` is true and `input_embedding_l2` is included.
    Returns one record per token id, type "lm_head_norm".
    """
    w = _unembedding_weight(model)
    norms = w.float().norm(dim=1)
    order = torch.argsort(norms)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(1, norms.numel() + 1, device=norms.device)
    tied = _embeddings_tied(model)
    inp = model.get_input_embeddings().weight.detach()
    records: Records = []
    for t in token_ids:
        t = int(t)
        if not 0 <= t < norms.numel():
            raise ValueError(f"token id {t} out of range for unembedding with {norms.numel()} rows")
        rec = {
            "type": "lm_head_norm",
            "id": t,
            "lm_head_l2": round(float(norms[t]), 6),
            "rank_smallest": int(ranks[t]),
            "n_rows": int(norms.numel()),
            "median_lm_head_l2": round(float(norms.median()), 6),
            "embeddings_tied": tied,
            "measured": True,
        }
        if tied:
            rec["identical_to_input_embedding"] = True
        if t < inp.shape[0]:
            rec["input_embedding_l2"] = round(float(inp[t].float().norm()), 6)
        records.append(rec)
    return records


def scan_low_norm_lm_head(model, quantile: float = 0.01, max_report: int = 100) -> Records:
    """
    Unembedding rows with L2 norm at or below the given quantile, lowest first.
    Same record shape as lm_head_row_norms, plus `quantile` and `threshold`.
    """
    w = _unembedding_weight(model)
    norms = w.float().norm(dim=1)
    threshold = torch.quantile(norms, quantile)
    ids = (norms <= threshold).nonzero(as_tuple=True)[0]
    ids = ids[torch.argsort(norms[ids])][:max_report].tolist()
    records = lm_head_row_norms(model, ids)
    for r in records:
        r["quantile"] = quantile
        r["threshold"] = round(float(threshold), 6)
    return records


# ---------------------------------------------------------------------------
# 5. Tokenizer round-trip
# ---------------------------------------------------------------------------

def tokenizer_roundtrip(tokenizer, token_ids: Iterable[int]) -> Records:
    """
    For each id: decode([id]) and re-encode the text with add_special_tokens=False.
    `roundtrip` is "exact" if the result is [id], "empty" if nothing is returned,
    otherwise "other_ids". Ids that do not round-trip can be unreachable as a single token
    through normal text (the Magikarp distinction between unreachable and under-trained tokens).
    Returns one record per id, type "tokenizer_roundtrip".
    """
    records: Records = []
    for t in token_ids:
        t = int(t)
        text = tokenizer.decode([t])
        back = [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
        if back == [t]:
            status = "exact"
        elif not back:
            status = "empty"
        else:
            status = "other_ids"
        records.append(
            {
                "type": "tokenizer_roundtrip",
                "id": t,
                "decoded": text,
                "reencoded_ids": back,
                "roundtrip": status,
                "measured": True,
            }
        )
    return records


# ---------------------------------------------------------------------------
# 6. Metadata
# ---------------------------------------------------------------------------

def _hash_state_dict(model) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        v = sd[k]
        h.update(k.encode("utf-8"))
        if not isinstance(v, torch.Tensor):
            h.update(repr(v).encode("utf-8"))
            continue
        t = v.detach().cpu()
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        if t.is_quantized:
            t = t.dequantize()
        if t.layout != torch.strided:
            t = t.to_dense()
        h.update(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _hash_weight_files(path: Path) -> Optional[Dict[str, str]]:
    files = sorted(
        p for p in path.iterdir()
        if p.is_file() and p.suffix in (".safetensors", ".bin", ".gguf", ".npz", ".pt")
    )
    if not files:
        return None
    out = {}
    for p in files:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        out[p.name] = h.hexdigest()
    return out


def fingerprint_metadata(model, tokenizer=None, revision: Optional[str] = None) -> Dict[str, Any]:
    """
    Run metadata for a fingerprint: model name_or_path, revision/commit if known, dtype,
    parameter count, sha256 of the state_dict, sha256 of local weight files when name_or_path
    is a local directory, tokenizer vocab size and sha256 of the sorted vocab,
    torch / transformers versions, and a UTC timestamp.
    Cost: hashing reads every weight once on CPU (a full copy for GPU / low-precision models),
    so it is linear in model size; hashing local weight files reads them from disk.
    Returns one record, type "metadata".
    """
    cfg = getattr(model, "config", None)
    name = getattr(cfg, "_name_or_path", None) or getattr(model, "name_or_path", None)
    rev = revision or getattr(cfg, "_commit_hash", None)
    try:
        dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    except StopIteration:
        dtype = None
    try:
        n_params = int(sum(p.numel() for p in model.parameters()))
    except Exception:
        n_params = None
    rec: Dict[str, Any] = {
        "type": "metadata",
        "model_name_or_path": str(name) if name is not None else None,
        "revision": rev,
        "dtype": dtype,
        "n_parameters": n_params,
        "embeddings_tied": _embeddings_tied(model),
        "measured": True,
    }
    try:
        rec["state_dict_sha256"] = _hash_state_dict(model)
    except Exception as e:  # keep the rest of the metadata if hashing is not possible
        rec["state_dict_sha256"] = None
        rec["state_dict_hash_error"] = f"{type(e).__name__}: {e}"
    if name and Path(str(name)).is_dir():
        wf = _hash_weight_files(Path(str(name)))
        if wf:
            rec["weight_files_sha256"] = wf
    if tokenizer is not None and hasattr(tokenizer, "get_vocab"):
        vocab = tokenizer.get_vocab()
        items = sorted((str(k), int(v)) for k, v in vocab.items())
        rec["tokenizer_name_or_path"] = getattr(tokenizer, "name_or_path", None)
        rec["tokenizer_vocab_size"] = len(vocab)
        rec["tokenizer_vocab_sha256"] = hashlib.sha256(
            json.dumps(items, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    try:
        import transformers
        rec["transformers_version"] = transformers.__version__
    except Exception:
        rec["transformers_version"] = None
    rec["torch_version"] = torch.__version__
    rec["timestamp_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    return rec


# ---------------------------------------------------------------------------
# 4 + 7. Comparison
# ---------------------------------------------------------------------------

def load_fingerprint(src: Union[str, Path, Records]) -> Records:
    """Return records from a list, or read them from a JSONL path."""
    if isinstance(src, (str, Path)):
        lines = Path(src).read_text(encoding="utf-8").splitlines()
        return [json.loads(l) for l in lines if l.strip()]
    return list(src)


def _record_type(r: Dict[str, Any]) -> str:
    if "type" in r:
        return str(r["type"])
    if "mode" in r or "mode_criterion" in r:
        return "mode"
    return "low_norm_scan"


def _record_key(r: Dict[str, Any]) -> Tuple:
    layer = r.get("layer_idx0")
    if isinstance(layer, bool):
        layer = None
    return (_record_type(r), r.get("id"), layer, r.get("prefix_len"), r.get("prefix_text"))


def _flatten(obj: Any, prefix: str = "") -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flat.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            flat.update(_flatten(v, f"{prefix}[{i}]"))
    else:
        flat[prefix] = obj
    return flat


_IGNORED_FIELDS = {"timestamp_utc"}


def _diff_record(a: Dict[str, Any], b: Dict[str, Any], tol: float, rel_tol: float) -> Dict[str, Any]:
    fa, fb = _flatten(a), _flatten(b)
    deltas: Dict[str, Any] = {}
    changed_fields: List[str] = []
    for k in sorted(set(fa) | set(fb)):
        if k in _IGNORED_FIELDS:
            continue
        va, vb = fa.get(k), fb.get(k)
        if isinstance(va, bool) or isinstance(vb, bool) or not isinstance(va, (int, float)) or not isinstance(vb, (int, float)):
            if va != vb:
                changed_fields.append(k)
                deltas[k] = {"a": va, "b": vb}
            continue
        d = float(vb) - float(va)
        if abs(d) > tol + rel_tol * abs(float(va)):
            changed_fields.append(k)
            deltas[k] = {
                "a": va,
                "b": vb,
                "delta": round(d, 8),
                "relative_change": round(d / abs(float(va)), 6) if va != 0 else None,
            }
    return {"changed_fields": changed_fields, "deltas": deltas}


def compare_fingerprints(
    a_records: Union[str, Path, Records],
    b_records: Union[str, Path, Records],
    tol: float = 1e-6,
    rel_tol: float = 0.0,
) -> Dict[str, Any]:
    """
    Plain diff of two fingerprints (lists of records or JSONL paths).
    Records are matched by (type, id, layer_idx0, prefix_len, prefix_text); records without `type` are
    keyed as "mode" (mode records) or "low_norm_scan". Duplicate keys are paired in order.
    A numeric field counts as changed if |b - a| > tol + rel_tol * |a|; other fields on inequality.
    Reports kept, changed (with numeric deltas and relative change), only_in_a, only_in_b,
    and metadata_flags when metadata records name different models, revisions, weights or tokenizers.
    """
    a, b = load_fingerprint(a_records), load_fingerprint(b_records)

    def group(recs):
        g: Dict[Tuple, List[Dict[str, Any]]] = {}
        for r in recs:
            g.setdefault(_record_key(r), []).append(r)
        return g

    ga, gb = group(a), group(b)
    kept, changed, only_a, only_b = [], [], [], []

    def label(key, i):
        t, rid, layer, plen, ptext = key
        d = {"type": t, "id": rid, "layer_idx0": layer}
        if plen is not None:
            d["prefix_len"] = plen
        if ptext is not None:
            d["prefix_text"] = ptext
        if i:
            d["occurrence"] = i
        return d

    for key in list(ga) + [k for k in gb if k not in ga]:
        la, lb = ga.get(key, []), gb.get(key, [])
        for i in range(max(len(la), len(lb))):
            if i >= len(lb):
                only_a.append({**label(key, i), "record": la[i]})
            elif i >= len(la):
                only_b.append({**label(key, i), "record": lb[i]})
            else:
                d = _diff_record(la[i], lb[i], tol, rel_tol)
                if d["changed_fields"]:
                    changed.append({**label(key, i), **d})
                else:
                    kept.append(label(key, i))

    flags: List[str] = []
    ma = next((r for r in a if r.get("type") == "metadata"), None)
    mb = next((r for r in b if r.get("type") == "metadata"), None)
    if ma and mb:
        for field, msg in (
            ("model_name_or_path", "different model names"),
            ("revision", "different revisions"),
            ("state_dict_sha256", "different model weights (state_dict hash)"),
            ("tokenizer_vocab_sha256", "different tokenizers (vocab hash)"),
            ("dtype", "different dtypes"),
        ):
            if ma.get(field) is not None and mb.get(field) is not None and ma.get(field) != mb.get(field):
                flags.append(msg)
    return {
        "type": "fingerprint_comparison",
        "tol": tol,
        "rel_tol": rel_tol,
        "n_kept": len(kept),
        "n_changed": len(changed),
        "n_only_in_a": len(only_a),
        "n_only_in_b": len(only_b),
        "kept": kept,
        "changed": changed,
        "only_in_a": only_a,
        "only_in_b": only_b,
        "metadata_flags": flags,
        "measured": True,
    }


def fake_quantize_int8_per_row(model, include_embeddings: bool = True, inplace: bool = False):
    """
    Simple fake quantization: every nn.Linear weight (and embedding weight if include_embeddings)
    is rounded to symmetric int8 per output row and dequantized back to its original dtype.
    Returns a quantized copy unless inplace=True. This approximates weight-only int8 rounding;
    it is not GGUF or MLX quantization.
    """
    q = model if inplace else copy.deepcopy(model)
    with torch.no_grad():
        for mod in q.modules():
            is_lin = isinstance(mod, torch.nn.Linear)
            is_emb = isinstance(mod, torch.nn.Embedding)
            if not (is_lin or (is_emb and include_embeddings)):
                continue
            w = mod.weight
            if w.is_quantized or not w.is_floating_point() or w.dim() != 2:
                continue
            wf = w.detach().float()
            scale = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            wq = torch.round(wf / scale).clamp(-127, 127) * scale
            w.copy_(wq.to(w.dtype))
    return q


def _fingerprint_side(
    side: ModelOrFingerprint,
    token_ids: Sequence[int],
    tokenizer,
    layers_to_check,
    mode_criterion: str,
    prefix_texts,
    fingerprint_fn: Optional[Callable] = None,
) -> Records:
    if isinstance(side, (list, tuple)):
        return list(side)
    if fingerprint_fn is not None:
        return list(fingerprint_fn(side))
    if isinstance(side, torch.nn.Module):
        recs: Records = [fingerprint_metadata(side, tokenizer)]
        for t in token_ids:
            recs.extend(
                build_token_fingerprint(
                    side, int(t), tokenizer=tokenizer, prefix_texts=prefix_texts,
                    mode_criterion=mode_criterion, layers_to_check=layers_to_check,
                )
            )
            recs.extend(lm_head_row_norms(side, [int(t)]))
            if tokenizer is not None:
                recs.extend(tokenizer_roundtrip(tokenizer, [int(t)]))
        return recs
    if callable(side):
        return list(side(token_ids))
    raise TypeError("Each side must be a torch model, a callable returning records, or a list of records.")


def compare_quantized(
    model_fp: ModelOrFingerprint,
    model_q: ModelOrFingerprint,
    token_ids: Sequence[int],
    *,
    tokenizer=None,
    layers_to_check: Iterable[int] = (6, 19, 39),
    mode_criterion: str = "entropy_last_logits",
    prefix_texts: Optional[Sequence[str]] = None,
    tol: float = 1e-6,
    rel_tol: float = 0.0,
    fingerprint_fn: Optional[Callable] = None,
) -> Dict[str, Any]:
    """
    Fingerprint the full-precision side and the quantized side, then diff them with
    compare_fingerprints. Each side may be:
      - a torch model (fingerprinted here: metadata, build_token_fingerprint, lm_head_row_norms,
        and tokenizer_roundtrip when a tokenizer is given),
      - a list of records (an already computed fingerprint),
      - a callable taking token_ids and returning records, e.g. a wrapper that runs the same
        measurements on a model loaded by another runtime.
    `fingerprint_fn(model) -> records` overrides how torch models are fingerprinted.
    Returns the compare_fingerprints report plus "quantized_comparison": true.
    """
    a = _fingerprint_side(model_fp, token_ids, tokenizer, layers_to_check, mode_criterion, prefix_texts, fingerprint_fn)
    b = _fingerprint_side(model_q, token_ids, tokenizer, layers_to_check, mode_criterion, prefix_texts, fingerprint_fn)
    report = compare_fingerprints(a, b, tol=tol, rel_tol=rel_tol)
    report["quantized_comparison"] = True
    report["token_ids"] = [int(t) for t in token_ids]
    return report
