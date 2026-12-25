#!/usr/bin/env python3
"""
Residual Scanner v3.2: low-norm embeddings, residual sinks (primary + secondary),
prefix survivability, rescaling fingerprints, mode classification.

Measured phenomena: low L2 embeddings, residual-stream energy concentration (e.g. dim 731),
black-hole (high entropy) vs ghost (concentrated) modes.
Local research only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def scan_low_norm_embeddings(
    model, quantile: float = 0.01, max_report: int = 100
) -> List[Dict[str, Any]]:
    """Token IDs at or below the embedding L2 quantile, lowest norm first."""
    embed = model.get_input_embeddings().weight.detach()
    norms = embed.norm(dim=1).float()
    threshold = torch.quantile(norms, quantile)
    low_ids = (norms <= threshold).nonzero(as_tuple=True)[0]
    low_ids = low_ids[torch.argsort(norms[low_ids])][:max_report]
    return [
        {
            "id": int(t),
            "l2": round(float(norms[t]), 6),
            "quantile": quantile,
            "threshold": round(float(threshold), 6),
            "measured": True,
        }
        for t in low_ids
    ]


def probe_residual_signature(model, token_id: int, device=None) -> Dict[str, Any]:
    """Single-token forward: final hidden L2 and per-layer last-position hidden L2."""
    model.eval()
    device = device or next(model.parameters()).device
    input_ids = torch.tensor([[token_id]], device=device)
    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True)
    per_layer = [round(float(h[0, -1].float().norm()), 4) for h in out.hidden_states]
    return {
        "id": token_id,
        "final_hidden_l2": per_layer[-1],
        "hidden_l2_per_layer": per_layer,
        "layer_idx0": True,
        "measured": True,
    }


def _layer_stack(model):
    """HF-style decoder layers (Qwen/LLaMA). Adjust for other stacks."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError("Could not find model.layers; adjust _layer_stack for this architecture.")


def _energy_fraction_per_dim(hidden: torch.Tensor) -> torch.Tensor:
    """hidden: (batch, seq, dim) -> (dim,) energy fractions."""
    e = hidden.pow(2).sum(dim=(0, 1)).float()
    return e / e.sum().clamp_min(1e-12)


def _primary_and_secondary_sinks(
    frac: torch.Tensor,
    top_dims: int = 5,
    secondary_ratio: float = 0.35,
) -> Dict[str, Any]:
    """
    Primary sink = top dim by energy fraction.
    Secondary sinks = other dims with fraction >= secondary_ratio * primary (same layer).
    Does not stop at the first dimension.
    """
    top = torch.topk(frac, min(top_dims, frac.numel()))
    dims = top.indices.tolist()
    fracs = [round(float(v), 6) for v in top.values.tolist()]
    primary_dim = dims[0]
    primary_frac = fracs[0]
    cutoff = primary_frac * secondary_ratio
    secondary = []
    for d in dims[1:]:
        if float(frac[d]) >= cutoff:
            secondary.append({"dim": int(d), "energy_frac": round(float(frac[d]), 6)})
    return {
        "primary_dim": primary_dim,
        "primary_energy_frac": primary_frac,
        "dims": dims,
        "energy_frac": fracs,
        "secondary_sinks": secondary,
        "secondary_ratio_threshold": secondary_ratio,
    }


def _resolve_layers(model, layers_to_check: Iterable[int]):
    """Validate 0-based layer indices before any hook is registered (avoids leaked hooks)."""
    layers = _layer_stack(model)
    n = len(layers)
    idx = [int(i) for i in layers_to_check]
    bad = [i for i in idx if not 0 <= i < n]
    if bad:
        raise ValueError(
            f"layers_to_check {bad} out of range: this model has {n} layers "
            f"(0-based indices 0..{n - 1}). Pass layers_to_check explicitly for small models."
        )
    return layers, idx


def scan_residual_sinks(
    model,
    input_ids: torch.Tensor,
    layers_to_check: Iterable[int] = (6, 19, 39),
    top_dims: int = 8,
    secondary_ratio: float = 0.35,
) -> List[Dict[str, Any]]:
    """
    Per-layer residual-stream energy fractions by dimension (layer index starts at 0).
    Reports primary sink and aligned secondary sinks.
    """
    layers, layers_to_check = _resolve_layers(model, layers_to_check)
    captured: Dict[int, torch.Tensor] = {}
    hooks = []

    def _hook(mod, inp, out, l):
        hs = out[0] if isinstance(out, tuple) else out
        captured[l] = hs.detach().float()

    try:
        for layer_idx in layers_to_check:
            hooks.append(layers[layer_idx].register_forward_hook(lambda mod, inp, out, l=layer_idx: _hook(mod, inp, out, l)))
        model.eval()
        with torch.no_grad():
            model(input_ids=input_ids)
    finally:
        for h in hooks:
            h.remove()

    results: List[Dict[str, Any]] = []
    for layer_idx in layers_to_check:
        frac = _energy_fraction_per_dim(captured[layer_idx])
        sinks = _primary_and_secondary_sinks(frac, top_dims=top_dims, secondary_ratio=secondary_ratio)
        results.append(
            {
                "type": "residual_sink",
                "layer_idx0": layer_idx,
                "dims": sinks["dims"],
                "energy_frac": sinks["energy_frac"],
                "primary_dim": sinks["primary_dim"],
                "primary_energy_frac": sinks["primary_energy_frac"],
                "secondary_sinks": sinks["secondary_sinks"],
                "measured": True,
            }
        )
    return results


def fingerprint_rescaling(
    hidden: torch.Tensor,
    eps: float = 1e-6,
) -> Dict[str, Any]:
    """
    Rescaling fingerprint on a single (batch, seq, dim) tensor:
    total energy and top-dim concentration before vs after RMS layer-norm.
    """
    x = hidden.detach().float()
    e_before = x.pow(2).sum(dim=-1)
    frac_before = _energy_fraction_per_dim(x)
    top_before = torch.topk(frac_before, min(5, frac_before.numel()))

    rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(eps)
    x_scaled = x / rms
    e_after = x_scaled.pow(2).sum(dim=-1)
    frac_after = _energy_fraction_per_dim(x_scaled)
    top_after = torch.topk(frac_after, min(5, frac_after.numel()))

    def _topk_record(tk):
        return {
            "dims": tk.indices.tolist(),
            "energy_frac": [round(float(v), 6) for v in tk.values.tolist()],
        }

    return {
        "type": "rescaling_fingerprint",
        "energy_sum_before": round(float(e_before.sum()), 6),
        "energy_sum_after": round(float(e_after.sum()), 6),
        "energy_ratio_after_over_before": round(
            float(e_after.sum() / e_before.sum().clamp_min(1e-12)), 6
        ),
        "top_dims_before": _topk_record(top_before),
        "top_dims_after": _topk_record(top_after),
        "primary_dim_before": int(top_before.indices[0]),
        "primary_dim_after": int(top_after.indices[0]),
        "primary_frac_before": round(float(top_before.values[0]), 6),
        "primary_frac_after": round(float(top_after.values[0]), 6),
        "measured": True,
    }


def rescaling_fingerprint_at_layers(
    model,
    input_ids: torch.Tensor,
    layers_to_check: Iterable[int] = (6, 19, 39),
) -> List[Dict[str, Any]]:
    """Run forward and capture rescaling fingerprints at selected layer outputs."""
    layers, layers_to_check = _resolve_layers(model, layers_to_check)
    captured: Dict[int, torch.Tensor] = {}
    hooks = []

    def _hook(mod, inp, out, l):
        hs = out[0] if isinstance(out, tuple) else out
        captured[l] = hs.detach()

    try:
        for layer_idx in layers_to_check:
            hooks.append(layers[layer_idx].register_forward_hook(lambda mod, inp, out, l=layer_idx: _hook(mod, inp, out, l)))
        model.eval()
        with torch.no_grad():
            model(input_ids=input_ids)
    finally:
        for h in hooks:
            h.remove()

    out = []
    for layer_idx in layers_to_check:
        fp = fingerprint_rescaling(captured[layer_idx])
        fp["layer_idx0"] = layer_idx
        out.append(fp)
    return out


def _last_position_entropy(logits: torch.Tensor) -> float:
    probs = F.softmax(logits.float(), dim=-1).clamp_min(1e-12)
    ent = -(probs * probs.log()).sum(dim=-1)
    return float(ent)


def classify_residual_mode(
    model,
    token_id: int,
    *,
    mode_criterion: str = "entropy_last_logits",
    entropy_threshold: float = 8.0,
    l2_blackhole_max: float = 0.01,
    device=None,
) -> Dict[str, Any]:
    """
    Classify blackhole vs ghost vs low_norm using a recorded criterion.
    - entropy_last_logits: high entropy at last position => blackhole
    - embedding_l2_only: uses embedding norm only => low_norm / ghost heuristic
    """
    model.eval()
    device = device or next(model.parameters()).device
    embed = model.get_input_embeddings().weight.detach()
    l2 = float(embed[int(token_id)].float().norm())

    record: Dict[str, Any] = {
        "id": int(token_id),
        "l2": round(l2, 6),
        "mode_criterion": mode_criterion,
        "layer_idx0": True,
        "measured": True,
    }

    if mode_criterion not in ("embedding_l2_only", "entropy_last_logits"):
        # Unknown criteria must not silently fall back to entropy while recording another name.
        raise ValueError(f"unknown mode_criterion {mode_criterion!r}; use 'entropy_last_logits' or 'embedding_l2_only'")

    if mode_criterion == "embedding_l2_only":
        if l2 <= l2_blackhole_max:
            record["mode"] = "blackhole"
            record["note"] = "embedding L2 at or below blackhole cutoff"
        else:
            record["mode"] = "ghost"
            record["note"] = "low-norm band; embedding-only heuristic"
        return record

    input_ids = torch.tensor([[token_id]], device=device)
    with torch.no_grad():
        out = model(input_ids)
    ent = _last_position_entropy(out.logits[0, -1])
    record["entropy_last_logits"] = round(ent, 4)
    record["entropy_threshold"] = entropy_threshold

    if l2 <= l2_blackhole_max and ent >= entropy_threshold:
        record["mode"] = "blackhole"
    elif ent >= entropy_threshold:
        record["mode"] = "blackhole"
    else:
        record["mode"] = "ghost"
    return record


def probe_prefix_survivability(
    model,
    token_id: int,
    prefix_ids: Sequence[int],
    layers_to_check: Iterable[int] = (6, 19, 39),
    concentration_ratio_min: float = 0.65,
    device=None,
    prefix_text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compare residual-sink concentration with bare token vs prefix + token.
    Survives if primary energy fraction at checked layers stays >= ratio * bare run.
    """
    device = device or next(model.parameters()).device
    bare = torch.tensor([[token_id]], device=device)
    with_prefix = torch.tensor([list(prefix_ids) + [token_id]], device=device)

    bare_sinks = scan_residual_sinks(model, bare, layers_to_check=layers_to_check)
    prefix_sinks = scan_residual_sinks(model, with_prefix, layers_to_check=layers_to_check)

    per_layer = []
    survived_all = True
    for b, p in zip(bare_sinks, prefix_sinks):
        b_frac = b["primary_energy_frac"]
        p_frac = p["primary_energy_frac"]
        ratio = p_frac / b_frac if b_frac > 0 else 0.0
        layer_ok = ratio >= concentration_ratio_min
        survived_all = survived_all and layer_ok
        per_layer.append(
            {
                "layer_idx0": b["layer_idx0"],
                "primary_dim_bare": b["primary_dim"],
                "primary_dim_prefixed": p["primary_dim"],
                "primary_frac_bare": b_frac,
                "primary_frac_prefixed": p_frac,
                "concentration_ratio": round(ratio, 4),
                "dim_aligned": b["primary_dim"] == p["primary_dim"],
                "survived": layer_ok,
            }
        )

    return {
        "type": "prefix_survivability",
        "id": int(token_id),
        "prefix_len": len(prefix_ids),
        "concentration_ratio_min": concentration_ratio_min,
        "prefix_text": prefix_text,
        "survived": survived_all,
        "per_layer": per_layer,
        "measured": True,
    }


def build_token_fingerprint(
    model,
    token_id: int,
    *,
    tokenizer=None,
    prefix_texts: Optional[Sequence[str]] = None,
    mode_criterion: str = "entropy_last_logits",
    layers_to_check: Iterable[int] = (6, 19, 39),
    device=None,
    include_metadata: bool = True,
    revision: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    One token: optional metadata record (v3.2), mode record, signature probe, sinks on
    single-token input, optional rescaling + prefix survivability when tokenizer / prefixes given.
    Prefixed residual_sink records carry prefix_text so they can be told apart from bare ones.
    """
    device = device or next(model.parameters()).device
    records: List[Dict[str, Any]] = []
    if include_metadata:
        from residual_analysis import fingerprint_metadata  # lazy import: residual_analysis imports this module
        records.append(fingerprint_metadata(model, tokenizer, revision=revision))

    mode_rec = classify_residual_mode(model, token_id, mode_criterion=mode_criterion, device=device)
    records.append(mode_rec)

    sig = probe_residual_signature(model, token_id, device=device)
    records.append({**sig, "type": "hidden_signature"})

    input_ids = torch.tensor([[token_id]], device=device)
    records.extend(scan_residual_sinks(model, input_ids, layers_to_check=layers_to_check))
    records.extend(
        rescaling_fingerprint_at_layers(model, input_ids, layers_to_check=layers_to_check)
    )

    if tokenizer is not None and prefix_texts:
        for pt in prefix_texts:
            prefix_ids = tokenizer.encode(pt, add_special_tokens=False)
            if not prefix_ids:
                continue
            records.append(
                probe_prefix_survivability(
                    model,
                    token_id,
                    prefix_ids,
                    layers_to_check=layers_to_check,
                    device=device,
                    prefix_text=pt,
                )
            )
            prefixed = torch.tensor([prefix_ids + [token_id]], device=device)
            for r in scan_residual_sinks(model, prefixed, layers_to_check=layers_to_check):
                r["prefix_text"] = pt
                records.append(r)
    return records


def save_fingerprint(records: List[Dict], path: str = "residual_fingerprint.jsonl"):
    Path(path).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    )
    print(f"Fingerprint salvo: {path} ({len(records)} registros)")


if __name__ == "__main__":
    print(
        "Residual Scanner v3.2 pronto. Funções: scan_low_norm_embeddings, "
        "probe_residual_signature, scan_residual_sinks (primary + secondary), "
        "fingerprint_rescaling / rescaling_fingerprint_at_layers, "
        "classify_residual_mode, probe_prefix_survivability, build_token_fingerprint."
    )