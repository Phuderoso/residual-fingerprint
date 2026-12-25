# residual-fingerprint (v3.2)

Research tools for finding, measuring and preserving low-norm (under-trained / "glitch") token embeddings and residual-stream sinks in open LLMs, using PyTorch and Hugging Face Transformers.

## What this is

Some vocabulary entries are rarely or never seen during training. Their input embeddings tend to keep a very low L2 norm, and feeding them alone can produce unusual residual-stream behaviour: energy concentrated in a few hidden dimensions (residual-stream "sinks"), a high-entropy next-token distribution, or a narrow, brittle response.

These scripts help you:

- **Scan** input embeddings for low L2 norms and probe hidden-state norms for a single token.
- **Measure residual sinks**: the energy fraction of each hidden dimension at chosen layers, reporting the primary sink and secondary sinks (other dimensions whose fraction is at least a set ratio of the primary one).
- **Record rescaling fingerprints**: total energy and top-dimension concentration of a layer output before and after an RMS normalisation.
- **Test prefix survivability**: whether sink concentration measured for a bare token is kept when a short prefix comes before it.
- **Classify a mode** (`blackhole` / `ghost`) under one explicit, recorded criterion (`mode_criterion`).
- **Preserve** selected embedding rows during local continued training or fine-tuning, and audit afterwards that they did not move.
- **Build micro-batches** that place the residual token id after a context, optionally sweeping prefix lengths.
- **Attribute sink writers** (v3.2): measure what the attention output and the MLP output of each layer write into chosen residual dimensions.
- **Measure attention sinks** (v3.2): the share of attention mass that heads put on a given position.
- **Measure unembedding norms** (v3.2): L2 norms of `lm_head` rows, noting tied embeddings.
- **Check tokenizer round-trips** (v3.2): whether `decode([id])` re-encodes to exactly `[id]`.
- **Record run metadata** (v3.2): model name, revision, dtype, parameter count, weight hash, tokenizer vocab hash, library versions, UTC time.
- **Compare fingerprints** (v3.2), including before vs after quantization.

## Background

- S. Land and M. Bartolo, *Fishing for Magikarp: Automatically Detecting Under-trained Tokens in Large Language Models*, EMNLP 2024. [arXiv:2405.05417](https://arxiv.org/abs/2405.05417)
- Y. Li et al., *Glitch Tokens in Large Language Models: Categorization Taxonomy and Effective Detection* (introduces GlitchHunter), FSE 2024. [arXiv:2404.09894](https://arxiv.org/abs/2404.09894)

The sink, mode and survivability measurements here are exploratory and specific to the models they are run on; they are not claims from the papers above.

## Files

| File | Contents |
|------|----------|
| `residual_analysis.py` | v3.2: `attribute_sink_writers`, `measure_attention_sink`, `lm_head_row_norms`, `scan_low_norm_lm_head`, `tokenizer_roundtrip`, `fingerprint_metadata`, `compare_fingerprints`, `compare_quantized`, `fake_quantize_int8_per_row`, `load_fingerprint` |
| `residual_scanner.py` | `scan_low_norm_embeddings`, `probe_residual_signature`, `scan_residual_sinks` (primary + secondary), `fingerprint_rescaling`, `rescaling_fingerprint_at_layers`, `classify_residual_mode`, `probe_prefix_survivability`, `build_token_fingerprint`, `save_fingerprint` |
| `residual_preserve.py` | `freeze_residual_rows`, `restore_residual_rows`, `apply_residual_preservation`, `check_no_remediation`, `mark_for_quant_exclude` |
| `residual_microbatch.py` | `generate_microbatch`, `generate_survivability_sweep` |
| `examples/example_fingerprint.jsonl` | **Example data only**, showing the record format (see below) |
| `tests/test_smoke.py` | Smoke tests on a toy model and a tiny random Llama built from config (no downloads) |

## Install

```bash
pip install -r requirements.txt   # torch; transformers is optional but needed for the scanner on real models
```

## Usage

```python
from residual_scanner import scan_low_norm_embeddings, build_token_fingerprint, save_fingerprint
from residual_preserve import apply_residual_preservation, restore_residual_rows, check_no_remediation
from residual_microbatch import generate_microbatch, generate_survivability_sweep

low = scan_low_norm_embeddings(model, quantile=0.01)

records = build_token_fingerprint(
    model,
    token_id,
    tokenizer=tokenizer,
    prefix_texts=["residual", "The"],
    mode_criterion="entropy_last_logits",
    layers_to_check=(6, 19, 39),   # 0-based; must exist in the model
)
save_fingerprint(records, "residual_fingerprint.jsonl")

# v3.2
from residual_analysis import (
    attribute_sink_writers, measure_attention_sink, lm_head_row_norms, scan_low_norm_lm_head,
    tokenizer_roundtrip, fingerprint_metadata, compare_fingerprints, compare_quantized,
    fake_quantize_int8_per_row,
)

ids = tokenizer.encode("The residual token", return_tensors="pt")
attribute_sink_writers(model, ids, dims=[731], layers=(6, 19, 39))
measure_attention_sink(model, ids, token_position=0)      # model loaded with attn_implementation="eager"
lm_head_row_norms(model, [token_id])
scan_low_norm_lm_head(model, quantile=0.01)
tokenizer_roundtrip(tokenizer, [token_id])
fingerprint_metadata(model, tokenizer)

diff = compare_fingerprints("fingerprint_a.jsonl", "fingerprint_b.jsonl", tol=1e-4)
quantized = fake_quantize_int8_per_row(model)
compare_quantized(model, quantized, [token_id], tokenizer=tokenizer, layers_to_check=(6, 19, 39))

idx, snap, exclude = apply_residual_preservation(model, [token_id], sink_dims=[731])
for batch in loader:
    loss = model(**batch).loss
    loss.backward()
    optimizer.step()
    restore_residual_rows(model, idx, snap)   # after every step: weight decay / momentum still move rows
check_no_remediation(model, idx, snap)

generate_survivability_sweep([token_id], ["residual", "The"], tokenizer, prefix_lengths=(0, 1, 2, 4, 8))
```

```bash
python -m unittest discover -s tests -v
```

### Model assumptions

- The scanner and preserver expect a PyTorch model with `get_input_embeddings()`.
- Sink, rescaling and survivability hooks look for decoder layers at `model.model.layers` (Llama / Qwen style) or `model.layers`. Other architectures need `_layer_stack` adjusted. MLX models are not supported directly.
- `layers_to_check` defaults to `(6, 19, 39)`, which suits models with at least 40 layers. For smaller models, pass indices that exist; out-of-range or negative indices raise `ValueError`.
- `attribute_sink_writers` looks for `self_attn` and `mlp` on each decoder layer (Llama / Qwen style).
- `measure_attention_sink` needs attention weights. Transformers' default `sdpa` attention does not return them, so load with `attn_implementation="eager"` (or call `model.set_attn_implementation("eager")`). Otherwise the function raises `RuntimeError` saying so.

## Fingerprint JSONL records

| `type` | Contents |
|----------|----------|
| (none) | Token `mode`, `mode_criterion`, embedding `l2`, and `entropy_last_logits` when that criterion is used |
| `hidden_signature` | Hidden-state L2 at the last position, per layer, for a single-token forward pass |
| `residual_sink` | `primary_dim`, `primary_energy_frac`, `secondary_sinks`, top dims and fractions, `layer_idx0` |
| `rescaling_fingerprint` | Energy and top-dimension concentration before vs after RMS normalisation, `layer_idx0` |
| `prefix_survivability` | Bare vs prefixed sink concentration per layer, `survived`, `prefix_text` |
| `metadata` | v3.2: model name, revision, dtype, parameter count, `state_dict_sha256`, tokenizer vocab size and hash, versions, `timestamp_utc` |
| `sink_attribution` | v3.2: per layer, attention and MLP output statistics in each chosen dim, `larger_writer`, layer input/output |
| `attention_sink` | v3.2: per layer, attention mass on `token_position`, mean and max over heads, `per_head` |
| `lm_head_norm` | v3.2: unembedding row L2, rank, `embeddings_tied`, `identical_to_input_embedding` when tied |
| `tokenizer_roundtrip` | v3.2: `decoded`, `reencoded_ids`, `roundtrip` = `exact` / `other_ids` / `empty` |

`build_token_fingerprint` puts a `metadata` record first (disable with `include_metadata=False`). Prefixed `residual_sink` records carry `prefix_text`, so bare and prefixed sink records can be told apart.

Conventions:

- Use **one** `mode_criterion` across a study (`entropy_last_logits` or `embedding_l2_only`) so records stay comparable. An unknown criterion raises `ValueError`.
- Layer indices are **0-based**. On per-layer records, `layer_idx0` holds the 0-based layer index. On token-level records (`mode`, `hidden_signature`), `"layer_idx0": true` means "layer numbering in this file is 0-based".

### About `examples/example_fingerprint.jsonl`

The file only illustrates the record format. Its numbers (token ids, L2 norms, modes, dim 731, energy fractions, survivability) are **example values that have not been re-measured** for this release, and the `"measured": true` flags in it describe the format, not a verified run. Re-run the scripts on the target model to get real measurements.

## v3.2 measurements

- **Sink attribution** (`attribute_sink_writers`): for each layer, hooks the attention module output (after `o_proj`) and the MLP output. For each requested dim it reports, per component, `energy_frac` (share of that component's output energy in the dim), `signed_sum` and `signed_mean` (the signed value written into the dim, summed or averaged over batch and positions) and `abs_mean`. `larger_writer` is the component with the larger `energy_frac` in that dim. The layer input and output in the same dims are recorded too. On Llama / Qwen layers, input + attention + MLP equals the layer output in each dim (checked in the tests). `energy_frac` is relative to each component's own total output energy, so it compares how much a component concentrates on a dim, not absolute magnitude; use `signed_sum` / `abs_mean` for magnitude.
- **Attention sink** (`measure_attention_sink`): for each layer and head, the attention weight on `token_position`, averaged over query positions (and batch), then mean and max over heads. Negative positions count from the end.
- **Unembedding norms** (`lm_head_row_norms`, `scan_low_norm_lm_head`): row L2 of `lm_head`, rank among all rows (1 = smallest), and the input embedding L2 for comparison. If `lm_head` shares the input embedding weight, `embeddings_tied` is true and `identical_to_input_embedding` is set. Dynamically quantized `lm_head` modules are supported.
- **Tokenizer round-trip** (`tokenizer_roundtrip`): `decode([id])` then `encode(..., add_special_tokens=False)`. `exact` means the id came back alone; `other_ids` means different ids (for example a leading-space token plus the id); `empty` means nothing came back. Ids that do not round-trip cannot be produced as that single token from their own decoded text, which is the Magikarp distinction between unreachable and under-trained tokens. Results depend on tokenizer normalisation, so read `decoded` and `reencoded_ids` too.
- **Metadata** (`fingerprint_metadata`): `state_dict_sha256` hashes every tensor in the state dict (sorted by name, with shape and dtype), so it changes if any weight changes. If `name_or_path` is a local directory, weight files there are also hashed (`weight_files_sha256`). Cost is linear in model size and needs a CPU copy of the weights. The tokenizer hash is over the sorted vocabulary.
- **Comparison** (`compare_fingerprints`): a plain diff of two fingerprints (lists or JSONL paths). Records are matched by `(type, id, layer_idx0, prefix_len, prefix_text)`; records without `type` are keyed as `mode` or `low_norm_scan`. It reports `kept`, `changed` (fields with `a`, `b`, `delta` and `relative_change`), `only_in_a`, `only_in_b`, and `metadata_flags` when metadata records name different models, revisions, weights, tokenizers or dtypes. A numeric field counts as changed when `|b - a| > tol + rel_tol * |a|`. Timestamps are ignored.

### Quantization comparison

`compare_quantized(model_fp, model_q, token_ids, ...)` fingerprints both sides (metadata, `build_token_fingerprint`, `lm_head_row_norms`, and `tokenizer_roundtrip` if a tokenizer is given) and returns the `compare_fingerprints` report.

Tested in this repository with:

- `fake_quantize_int8_per_row`: symmetric int8 rounding per output row of every `nn.Linear` and embedding weight, dequantized back to the original dtype;
- `torch.ao.quantization.quantize_dynamic(..., {nn.Linear}, dtype=torch.qint8)`.

GGUF and MLX models were **not** tested here. To compare against them, pass the quantized side as records or as a callable:

- run the same measurements in the other runtime and save the records as JSONL, then call `compare_quantized(records_fp, records_q, token_ids)`; or
- pass a callable `f(token_ids) -> records` that loads the GGUF / MLX model and returns records with the same `type` and field names.

Each side may also be a list of records. `fingerprint_fn(model) -> records` overrides how torch models are fingerprinted.

## Notes on correctness

- **Row freezing** uses a gradient hook that zeroes the gradient of the selected rows, plus a snapshot that `restore_residual_rows` writes back after each optimiser step. Setting `requires_grad = False` on a row view (`weight[tid]`) does not work in PyTorch; it raises `RuntimeError`.
- **Micro-batches** insert the residual token as an id: `input_ids = context token ids + [residual_id]`. Writing the number as text would tokenise it into digits and never touch that embedding row. Without a tokenizer, rows contain only the residual id and are marked `context_not_tokenized`.
- `check_no_remediation` compares frozen rows with the snapshot (L2 drift) and flags rows that moved toward the embedding mean.

## Preserving what is measured

When studying these tokens, avoid "fixing" them as a side effect: do not re-centre low-norm rows toward the mean, and do not replace the residual id with its decimal text in training data. Use `check_no_remediation` after training steps to confirm the frozen rows still match the snapshot.

## Links

- Hugging Face dataset (record format and example records): https://huggingface.co/datasets/Phuderoso/residual-fingerprint

## License

Apache-2.0. See [LICENSE](LICENSE).
