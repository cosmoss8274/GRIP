# Sequence energy model

## Prepare a record

Save the following synthetic example as `record.json`. The peptide goes in `epitope_sequence`. The `mhc` field contains the MHC sequence representation expected by the model.

```json
{
  "epitope_sequence": "AAAAAAAA",
  "mhc": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQ"
}
```

Use uppercase standard amino-acid letters without spaces. Each sequence must fit `data.max_length`, which defaults to 500.

For TCR-conditioned scoring, supply the amino-acid sequences of the TCR alpha-chain V and J regions in `l_v` and `l_j`, and the beta-chain V, CDR3 and J regions in `h_v`, `cdr3_b` and `h_j`. The training representation uses the associated MHC chain sequence when MHC accompanies TCR inputs. Provide amino acid sequences for at least one MHC or TCR component. Omit unused fields or leave them empty.

## Try input encoding

```bash
python examples/core.py encode
python examples/core.py encode --record record.json
```

Without `--record`, the command reports component lengths and tensor count for a synthetic example. To inspect a saved record in Python, use `prepare_record`.

```python
import json
from pathlib import Path

from grip_models import load_config, prepare_record

record = json.loads(Path("record.json").read_text())
config = load_config()
batch = prepare_record(record, config)
```

## Local checkpoints

Scoring requires a compatible local checkpoint, its trusted SHA-256 digest and the matching configuration. See `python examples/core.py score --help` for the command-line options.

## Python interface

| Public name | Purpose |
| --- | --- |
| `load_config(path=None)` | Load core defaults with optional JSON overrides |
| `prepare_record(record, config)` | Encode one record as CPU tensors |
| `BaseEnergyModel(config)` | Construct the base energy model |
| `load_weights(model, path, sha256=..., state_dict_key=None)` | Load a matching local state dictionary |
| `score_record(model, record, config)` | Return one record's energy values |
| `SequenceDataset` | Lower-level sequence dataset |

`TrainingDataGenerator` remains an alias for `SequenceDataset` for existing scripts. Classification and structure-conditioned logits use the [model interfaces](models.md).

For direct model calls, group records by the lengths of the peptide and every receptor component. Both `score_record` and `classify_record` evaluate one record at a time.

## Development

Run the CPU checks from the repository root in a fresh Python 3.12 environment.

```bash
python -m pip install -r requirements-test.txt build
python -m build
python tools/check_distribution.py
python -m pip install --no-deps dist/*.whl
python -m pip check
python -I -m unittest discover -s tests/core
python -I -m unittest discover -s tests/runtime
```

The tests use the installed wheel.
