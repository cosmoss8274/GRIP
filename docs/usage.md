# Sequence scoring

## Prepare a record

Provide one JSON record per peptide. The example below illustrates the format of `record.json`. Use the MHC sequence representation associated with your checkpoint.

```json
{
  "epitope_sequence": "AAAAAAAA",
  "mhc": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQ"
}
```

Use uppercase standard amino-acid letters without spaces. Each sequence must fit `data.max_length`, which defaults to 500.

Include at least one MHC or TCR component. For TCR-conditioned scoring, provide the amino acid sequences for the corresponding receptor regions. Unused fields may be omitted.

| Field | Sequence |
| :--- | :--- |
| `epitope_sequence` | Peptide |
| `mhc` | MHC sequence for the selected model |
| `l_v`, `l_j` | TCR α-chain variable and joining regions |
| `h_v`, `cdr3_b`, `h_j` | TCR β-chain variable region, CDR3 and joining region |

## Check the input

```bash
python examples/core.py encode --record record.json
```

## Score a peptide

Use a local checkpoint with its expected SHA-256 digest and matching configuration.

```python
import json
from pathlib import Path

from grip_models import BaseEnergyModel, load_config, load_weights, score_record


def peptide_energy(record_path, checkpoint, digest, config_path=None):
    record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    config = load_config(config_path)
    model = BaseEnergyModel(config)
    load_weights(model, checkpoint, sha256=digest)
    return score_record(model.eval(), record, config)
```

The result contains the single-site (`single`), pairwise (`pair`) and total (`total`) energies. Run `python examples/core.py score --help` for command-line options.

## Python interface

| Public name | Purpose |
| --- | --- |
| `load_config(config_path=None)` | Load model settings with optional JSON overrides |
| `prepare_record(record, config)` | Validate and encode a sequence record |
| `BaseEnergyModel(config)` | Construct the base energy model |
| `load_weights(model, checkpoint_path, sha256=..., state_dict_key=None)` | Load a matching local checkpoint |
| `score_record(model, record, config)` | Return one record's energy values |
| `SequenceDataset` | Prepare a collection of sequence records |

See the [model reference](models.md) for classification and structure-based design.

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
