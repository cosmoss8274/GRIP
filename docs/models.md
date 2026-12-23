# Model reference

## Sequence energy

`GRIP-Energy` scores a peptide conditioned on MHC and/or TCR sequences using a stack of Evoformer blocks (`model.num_layers`: `4` by default, `16` for deep models) and a Potts MRF energy head. By default, `model.use_triangle_attention` is `false` to reduce memory usage via triangle multiplication updates (`TriOut`/`TriIn`); set it to `true` to enable triangle self-attention.

See the [sequence scoring guide](usage.md) for the input format and Python interface.

## Classification

`GRIP-CLA` fine-tunes the energy model for binary binding prediction using length-normalized single-site and pairwise energies.

```python
from grip_models import classify_record, load_classifier


def classification_score(record, checkpoint, digest, config_path=None):
    model, config = load_classifier(checkpoint, sha256=digest, config_path=config_path)
    return classify_record(model, record, config)["score"]
```

Higher scores indicate stronger support for the predicted interaction. Compare scores within the same task and receptor context.

## Inverse model

The [inverse model](inverse.md) predicts residue and residue-pair potentials from a peptide–MHC–TCR complex structure.

## *De novo* peptide design

The [REMC design module](design.md) samples candidate peptides across the composite Potts MRF and optional physics-based energy landscape (Methods, Algorithm 2).
