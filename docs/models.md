# Model interfaces

Each model requires its own compatible checkpoint for inference.

## Sequence energy

`score_record` returns `single`, `pair` and `total` energies. See the [usage guide](usage.md) for the input format, configuration and example.

## Classification

`load_classifier` accepts a local checkpoint, its expected SHA-256 digest and a normalization profile. Use the profile and input representation associated with the checkpoint.

| Profile | Checkpoint family |
| --- | --- |
| `mhc` | MHC class I or class II |
| `tcr_legacy` | TCR |

`classify_record(model, record, config)` returns a scalar `logit` and its sigmoid transform, `score`. A binary call requires a threshold validated for the task. The score alone does not establish a calibrated probability.

## Inverse model

`inverse_logits` returns per-residue and pairwise logits over the full complex, together with the peptide mask. See [Inverse model](inverse.md) for the required structural inputs and output shapes.
