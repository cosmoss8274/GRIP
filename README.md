<p align="center">
  <img src="docs/assets/grip-logo.png" width="260" alt="GRIP">
</p>

<h3 align="center">Energy-guided <em>de novo</em> design of functional immunogenic neoantigens</h3>

<p align="center">
  <a href="https://zhanggroup.org/GRIP/">Project website</a> ·
  <a href="docs/usage.md">Usage</a> ·
  <a href="docs/models.md">Model interfaces</a> ·
  <a href="docs/dependencies.md">Dependencies</a>
</p>

GRIP models peptide interactions with major histocompatibility complex (MHC) molecules and T-cell receptors. It combines position-specific amino acid preferences and pairwise couplings to describe how peptide sequence affects molecular recognition.

## Models

| Model | Output |
| --- | --- |
| [Sequence energy](src/grip_models/model/energy.py) | Single-site, pairwise and total energies |
| [GRIP-CLA](src/grip_models/model/classifier.py) | Interaction logit and sigmoid score |
| [Inverse model](src/grip_models/inverse.py) | Structure-conditioned residue and residue-pair logits |

This repository provides source code, examples and tests. Trained weights are not included.

## Getting started

Use a fresh environment with Python 3.10 or later.

```bash
git clone https://github.com/cosmoss8274/GRIP.git
cd GRIP
python -m pip install .
python examples/core.py encode
```

The example encodes a synthetic record and reports component lengths and the number of tensors. It runs offline without trained weights. See the [usage guide](docs/usage.md) for input formats and the [inverse model guide](docs/inverse.md) for structural inputs.

## License

The GRIP source code is distributed under the [MIT license](LICENSE). Third-party software and model resources are covered by their [respective licenses](docs/dependencies.md#attribution).
