#!/usr/bin/env python3
"""
Residual Preserve v3.1: freeze embedding rows during continued training / baking.

Anti-remediation policy (research): do not center low-norm rows toward the mean or
rewrite frozen rows after restore — preserve measured residual signatures.

Row freeze uses gradient masking + snapshot restore (weight[tid].requires_grad = False
does not work on row views). Token rows and sink dims are tracked separately for quant exclusion.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Set, Tuple

import torch


def freeze_residual_rows(
    model, token_ids: Iterable[int]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero grads on selected embedding rows; return (idx, snapshot) for restore_residual_rows."""
    w = model.get_input_embeddings().weight
    ids = sorted({int(t) for t in token_ids if 0 <= int(t) < w.shape[0]})
    idx = torch.as_tensor(ids, dtype=torch.long, device=w.device)
    snapshot = w.detach()[idx].clone().float()

    def _mask(grad):
        g = grad.clone()
        g[idx] = 0
        return g

    w.register_hook(_mask)
    print(f"Linhas residuais congeladas: {len(ids)}")
    return idx, snapshot


@torch.no_grad()
def restore_residual_rows(model, idx: torch.Tensor, snapshot: torch.Tensor):
    """Call after each optimizer.step() when weight decay or momentum would move frozen rows."""
    w = model.get_input_embeddings().weight
    w[idx] = snapshot.to(dtype=w.dtype, device=w.device)


def check_no_remediation(
    model,
    idx: torch.Tensor,
    snapshot: torch.Tensor,
    *,
    max_l2_drift: float = 1e-5,
    forbid_mean_centering: bool = True,
    embed_mean: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """
    Verify frozen rows were not remediated: L2 drift vs snapshot, optional mean-pull check.
    Raises ValueError if remediation detected.
    """
    w = model.get_input_embeddings().weight.detach().float()
    current = w[idx]
    snap = snapshot.to(device=current.device)
    drift = (current - snap).norm(dim=1)
    max_drift = float(drift.max())

    report: Dict[str, object] = {
        "max_l2_drift": round(max_drift, 8),
        "max_l2_drift_allowed": max_l2_drift,
        "rows_ok": max_drift <= max_l2_drift,
    }

    if forbid_mean_centering and embed_mean is None:
        embed_mean = w.mean(dim=0)
    if forbid_mean_centering and embed_mean is not None:
        snap_toward = (snap - embed_mean.to(snap.device)).norm(dim=1)
        cur_toward = (current - embed_mean.to(current.device)).norm(dim=1)
        pulled = float((cur_toward < snap_toward * 0.99).sum())
        report["rows_pulled_toward_mean"] = int(pulled)
        report["mean_centering_ok"] = pulled == 0

    if not report["rows_ok"] or report.get("mean_centering_ok") is False:
        raise ValueError(f"Residual remediation detected: {report}")
    return report


def mark_for_quant_exclude(
    token_ids: Iterable[int], sink_dims: Optional[Iterable[int]] = None
) -> Dict[str, Set[int]]:
    """Rows / dims excluded from aggressive quantization calibration."""
    return {
        "token_rows": {int(t) for t in token_ids},
        "sink_dims": {int(d) for d in (sink_dims or [])},
    }


def apply_residual_preservation(
    model,
    residual_ids: Iterable[int],
    sink_dims: Optional[Iterable[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Set[int]]]:
    residual_ids = list(residual_ids)
    idx, snapshot = freeze_residual_rows(model, residual_ids)
    exclude = mark_for_quant_exclude(residual_ids, sink_dims)
    print(
        f"Exclusão da quantização: {len(exclude['token_rows'])} linhas, "
        f"dims de sink {sorted(exclude['sink_dims'])}"
    )
    return idx, snapshot, exclude


if __name__ == "__main__":
    print(
        "Residual Preserve v3.1 pronto. apply_residual_preservation + restore_residual_rows; "
        "check_no_remediation para auditar que nada foi remediado."
    )