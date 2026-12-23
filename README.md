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

**GRIP** (Generator for Receptor-directed Immunological Peptides) provides a suite of models for predicting antigen recognition and designing peptides *de novo*.

GRIP-Energy learns a receptor-conditioned energy landscape over peptide sequences. This landscape captures how sequence variation influences binding to major histocompatibility complex (MHC) molecules and recognition by T cell receptors (TCRs). A complementary inverse model guides peptide design from the structure of a peptide–MHC–TCR complex.

## Models

| Model | Application |
| :--- | :--- |
| [GRIP-Energy](src/grip_models/model/energy.py) | Score peptides and assess the effects of amino acid substitutions. |
| [GRIP-CLA](src/grip_models/model/classifier.py) | Rank peptides by predicted MHC binding or TCR recognition. |
| [Inverse model](src/grip_models/inverse.py) | Assess the structural compatibility of peptide sequences with a given MHC–TCR complex. |
| [REMC design](src/grip_models/design.py) | Design peptides *de novo* by two-stage energy-guided replica-exchange Monte Carlo sampling. |

## Installation

GRIP requires Python 3.10 or later.

```bash
git clone https://github.com/cosmoss8274/GRIP.git
cd GRIP
python -m pip install .
```

For the inverse model, install the [additional dependencies](docs/dependencies.md#inverse-model).

## Usage

Use the [GRIP web server](https://zhanggroup.org/GRIP/) to run peptide–MHC binding prediction online.

The guides cover [sequence scoring](docs/usage.md), [classification](docs/models.md#classification), [structure-based inverse modeling](docs/inverse.md) and [*de novo* peptide design](docs/design.md). Pretrained model checkpoints and their SHA-256 digests will be publicly released upon publication; local inference loads a verified checkpoint via `load_weights`.

## Citation

Chai, Y., Zhu, R., Wang, Y., Li, Y., Li, G. & Zhang, Y. Energy-guided *de novo* design of functional immunogenic neoantigens. Manuscript (2026).

## License

GRIP is released under the [MIT license](LICENSE). [Third-party software and models](docs/dependencies.md#attribution) retain their original licenses.
