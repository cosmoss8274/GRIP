# GRIP

GRIP models peptide interactions with major histocompatibility complex (MHC) molecules and T-cell receptors. This repository contains the model implementations, input encoders and tests for *Energy-guided de novo design of functional immunogenic neoantigens*.

[Project website](https://zhanggroup.org/GRIP/) · [Usage](docs/usage.md) · [Model interfaces](docs/models.md)

## Getting started

Use a fresh Python environment with Python 3.10 or later.

```bash
git clone https://github.com/cosmoss8274/GRIP-paper.git
cd GRIP-paper
python -m pip install .
python examples/core.py encode
```

The example encodes a synthetic record and reports component lengths and the number of tensors. It runs offline after installation.

## Models

| Model | Output |
| --- | --- |
| [Sequence energy](src/grip_models/model/energy.py) | Single-site, pairwise and total energies |
| [GRIP-CLA](src/grip_models/model/classifier.py) | Interaction logit and sigmoid score |
| [Inverse model](src/grip_models/inverse.py) | Structure-conditioned residue and residue-pair logits |

The repository contains source code only. Trained model weights are not included.

## License

GRIP is distributed under the [MIT license](LICENSE). See [Dependencies](docs/dependencies.md) for third-party software and model resources.
