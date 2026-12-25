# residual-fingerprint (v3.1)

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

## Background

- S. Land and M. Bartolo, *Fishing for Magikarp: Automatically Detecting Under-trained Tokens in Large Language Models*, EMNLP 2024. [arXiv:2405.05417](https://arxiv.org/abs/2405.05417)
- Y. Li et al., *Glitch Tokens in Large Language Models: Categorization Taxonomy and Effective Detection* (introduces GlitchHunter), FSE 2024. [arXiv:2404.09894](https://arxiv.org/abs/2404.09894)

The sink, mode and survivability measurements here are exploratory and specific to the models they are run on; they are not claims from the papers above.

## Files

| File | Contents |
|------|----------|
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

## Fingerprint JSONL records

| `type` | Contents |
|----------|----------|
| (none) | Token `mode`, `mode_criterion`, embedding `l2`, and `entropy_last_logits` when that criterion is used |
| `hidden_signature` | Hidden-state L2 at the last position, per layer, for a single-token forward pass |
| `residual_sink` | `primary_dim`, `primary_energy_frac`, `secondary_sinks`, top dims and fractions, `layer_idx0` |
| `rescaling_fingerprint` | Energy and top-dimension concentration before vs after RMS normalisation, `layer_idx0` |
| `prefix_survivability` | Bare vs prefixed sink concentration per layer, `survived` |

Conventions:

- Use **one** `mode_criterion` across a study (`entropy_last_logits` or `embedding_l2_only`) so records stay comparable. An unknown criterion raises `ValueError`.
- Layer indices are **0-based**. On per-layer records, `layer_idx0` holds the 0-based layer index. On token-level records (`mode`, `hidden_signature`), `"layer_idx0": true` means "layer numbering in this file is 0-based".

### About `examples/example_fingerprint.jsonl`

The file only illustrates the record format. Its numbers (token ids, L2 norms, modes, dim 731, energy fractions, survivability) are **example values that have not been re-measured** for this release, and the `"measured": true` flags in it describe the format, not a verified run. Re-run the scripts on the target model to get real measurements.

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
