# *De novo* peptide design

GRIP generates peptides *de novo* by two-stage energy-guided replica-exchange
Monte Carlo (REMC) sampling over the learned Potts Markov random field (MRF)
energy landscape (Methods, Algorithm 2).

## Stage 1: neural energy exploration

Compute the receptor-conditioned single-site fields $h^{(1)}$ and pairwise
couplings $e^{(1)}$ from `BaseEnergyModel` (and optionally $h^{(2)}, e^{(2)}$
from the [inverse model](inverse.md) for structure-conditioned design), then
run `design_peptides`:

```python
from grip_models import REMCConfig, design_peptides

config = REMCConfig(
    temperatures=(0.1, 0.25, 0.5, 1.0),
    n_greedy=100,
    n_random=100,
    n_steps_stage1=2000,
    w1=1.0,
    w2=0.0,
    top_k=50,
    seed=42,
)
candidates = design_peptides(seq_fields, seq_couplings, config=config)
```

For TCR-directed optimization where specific anchor or contact residues should
remain unchanged, pass `fixed_positions={0: "V", 4: "A"}` (0-based indices).

## Stage 2: hybrid neural–physical refinement

To incorporate physics-based stability and binding energies
$E_{\mathrm{full}}(x) = E_{\mathrm{nn}}(x) + w_u (E_{\mathrm{stab}}(x) + E_{\mathrm{bind}}(x))$
(for example using UniDesign / EvoEF2), provide a callback returning
`(energy_stab, energy_bind)` for a candidate sequence:

```python
def evoef2_terms(sequence: str) -> tuple[float, float]:
    # Compute complex stability and cross-interface binding free energy.
    return e_stab, e_bind


refined = design_peptides(
    seq_fields,
    seq_couplings,
    inv_fields=inv_fields,
    inv_couplings=inv_couplings,
    physical_energy_fn=evoef2_terms,
    config=REMCConfig(w1=1.0, w2=1.0, wu=0.1, n_steps_stage2=200, top_k=20, seed=42),
)
```

Each returned dictionary contains `sequence`, `energy_nn`, `energy_stab`,
`energy_bind` and `energy_full`, sorted in ascending order of `energy_full`.
