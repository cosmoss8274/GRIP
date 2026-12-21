# Model reference

## Sequence energy

GRIP-Energy evaluates a peptide in its MHC or TCR context. The total energy combines contributions from individual positions and pairs of positions. See the [sequence scoring guide](usage.md) for the input format and Python interface.

## Classification

GRIP-CLA ranks peptides by predicted MHC binding or TCR recognition. Use the [sequence input format](usage.md#prepare-a-record) and select the profile associated with the classifier checkpoint.

```python
from grip_models import classify_record, load_classifier


def classification_score(record, checkpoint, digest, profile):
    model, config = load_classifier(checkpoint, sha256=digest, profile=profile)
    return classify_record(model, record, config)["score"]
```

| Profile | Checkpoint family |
| --- | --- |
| `mhc` | MHC class I or class II |
| `tcr_legacy` | TCR |

Higher scores indicate stronger support for the predicted interaction. Compare scores within the same task and receptor context.

## Inverse model

The [inverse model](inverse.md) estimates amino acid preferences at individual positions and pairs of positions from a peptide–MHC–TCR structure.
