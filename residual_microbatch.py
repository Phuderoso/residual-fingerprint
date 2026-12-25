#!/usr/bin/env python3
"""
Residual Microbatch v3.1: short sequences that re-inject the residual regime.

Residual token id is appended as an id (not decimal text). Optional prefix-length sweep
for prefix-survivability training (short prefix without losing concentration).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence


def generate_microbatch(
    token_ids: List[int],
    stable_contexts: List[str],
    n_samples: int = 64,
    out_path: str = "residual_microbatch.jsonl",
    tokenizer=None,
    suffix: Optional[str] = None,
    prefix_trunc_lengths: Optional[Sequence[int]] = None,
) -> List[dict]:
    """
    Build JSONL training lines with input_ids = context token ids + residual_id [+ suffix].

    prefix_trunc_lengths: if set, for each sample emit one row per N (first N context tokens,
    then residual id). N=0 means residual token only.
    """
    samples: List[dict] = []

    if tokenizer is None:
        for i in range(n_samples):
            tid = int(token_ids[i % len(token_ids)])
            ctx = stable_contexts[i % len(stable_contexts)]
            samples.append(
                {
                    "residual_id": tid,
                    "context": ctx,
                    "input_ids": [tid],
                    "context_not_tokenized": True,
                }
            )
        Path(out_path).write_text(
            "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n"
        )
        print(f"Microbatch gravado: {out_path} ({len(samples)} amostras)")
        print("AVISO: sem tokenizer — não serve para treino com contexto.")
        return samples

    lengths: Optional[List[int]] = None
    if prefix_trunc_lengths is not None:
        lengths = sorted({max(0, int(n)) for n in prefix_trunc_lengths})

    for i in range(n_samples):
        tid = int(token_ids[i % len(token_ids)])
        ctx = stable_contexts[i % len(stable_contexts)]
        ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
        plen_candidates = lengths if lengths is not None else [len(ctx_ids)]

        for plen in plen_candidates:
            plen = min(plen, len(ctx_ids))
            prefix = ctx_ids[:plen]
            ids = prefix + [tid]
            if suffix:
                ids += tokenizer.encode(suffix, add_special_tokens=False)
            row = {
                "residual_id": tid,
                "context": ctx,
                "input_ids": ids,
                "prefix_len": plen,
            }
            if lengths is not None:
                row["prefix_survivability_probe"] = True
            samples.append(row)

    Path(out_path).write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n"
    )
    print(f"Microbatch gravado: {out_path} ({len(samples)} amostras)")
    return samples


def generate_survivability_sweep(
    token_ids: List[int],
    stable_contexts: List[str],
    tokenizer,
    prefix_lengths: Sequence[int] = (0, 1, 2, 4, 8),
    n_samples: int = 64,
    out_path: str = "residual_microbatch_survivability.jsonl",
) -> List[dict]:
    """Microbatch with explicit short-prefix grid for survivability experiments."""
    return generate_microbatch(
        token_ids,
        stable_contexts,
        n_samples=n_samples,
        out_path=out_path,
        tokenizer=tokenizer,
        prefix_trunc_lengths=prefix_lengths,
    )


if __name__ == "__main__":
    ids = [127572, 83971, 88372]
    contexts = ["residual", "The", "[", "value", "package"]
    generate_microbatch(ids, contexts)