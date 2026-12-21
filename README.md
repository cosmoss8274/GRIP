<p align="center">
  <img src="docs/assets/grip-logo.png" width="260" alt="GRIP">
</p>

<h3 align="center">Energy-guided <em>de novo</em> design of functional immunogenic neoantigens</h3>

<p align="center">
  <a href="https://zhanggroup.org/GRIP/">Web server</a> ·
  <a href="#installation">Installation</a> ·
  <a href="docs/usage.md">User guide</a> ·
  <a href="docs/models.md">Model reference</a> ·
  <a href="#citation">Citation</a>
</p>

**GRIP** (Generator for Receptor-directed Immunological Peptides) is a generative framework for predicting peptide binding to major histocompatibility complex (MHC) molecules and designing peptides for recognition by specific T cell receptors (TCRs).

GRIP models peptide sequences with a conditional Markov random field parameterized by a neural network. Given the MHC sequence and, optionally, the TCR sequence, the network predicts position-specific amino acid preferences and pairwise residue couplings. Together, these terms define an energy landscape for peptide scoring and *de novo* design.

## Models

| Model | Application |
| :--- | :--- |
| [GRIP-Energy](src/grip_models/model/energy.py) | Score peptide sequences and assess the effects of amino acid substitutions. |
| [GRIP-CLA](src/grip_models/model/classifier.py) | Rank candidate peptides by predicted MHC binding or TCR recognition. |
| [Inverse model](src/grip_models/inverse.py) | Guide peptide design from the structure of a peptide–MHC–TCR complex. |

## Installation

GRIP requires Python 3.10 or later.

```bash
git clone https://github.com/cosmoss8274/GRIP.git
cd GRIP
python -m pip install .
```

For the inverse model, install the [additional dependencies](docs/dependencies.md#inverse-model).

## Usage

Use the [GRIP web server](https://zhanggroup.org/GRIP/) to rank peptides for MHC class I or class II.

The guides cover [sequence scoring](docs/usage.md), [classification](docs/models.md#classification) and [structure-based design](docs/inverse.md). Local inference requires a trained checkpoint, which is not included in this repository.

## Citation

Chai, Y., Zhu, R., Wang, Y., Li, Y., Li, G. & Zhang, Y. Energy-guided *de novo* design of functional immunogenic neoantigens. Manuscript (2026).

## License

GRIP is released under the [MIT license](LICENSE). [Third-party software and models](docs/dependencies.md#attribution) retain their original licenses.
