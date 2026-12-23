"""Two-stage energy-guided replica-exchange Monte Carlo peptide design (Algorithm 2)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
_AA_TO_INDEX = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}
_NUM_AA = len(AMINO_ACIDS)


@dataclass(frozen=True)
class REMCConfig:
    """Configuration for two-stage REMC peptide design (Methods, Algorithm 2)."""

    temperatures: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)
    n_greedy: int = 100
    n_random: int = 100
    greedy_prob: float = 0.7
    n_steps_stage1: int = 2000
    n_steps_stage2: int = 200
    exchange_interval: int = 5
    early_stop_patience: int = 1000
    w1: float = 1.0
    w2: float = 0.0
    wu: float = 0.1
    top_k: int = 100
    seed: int | None = None

    def __post_init__(self):
        if not self.temperatures or any(
            not math.isfinite(temp) or temp <= 0.0 for temp in self.temperatures
        ):
            raise ValueError("temperatures must be a nonempty sequence of positive finite numbers")
        if list(self.temperatures) != sorted(self.temperatures):
            raise ValueError("temperatures must be sorted in ascending order")
        if self.n_greedy < 0 or self.n_random < 0 or (self.n_greedy + self.n_random) == 0:
            raise ValueError("n_greedy and n_random must be non-negative with positive sum")
        if not (0.0 <= self.greedy_prob <= 1.0):
            raise ValueError("greedy_prob must lie in [0, 1]")
        if self.n_steps_stage1 <= 0 or self.n_steps_stage2 <= 0:
            raise ValueError("n_steps_stage1 and n_steps_stage2 must be positive")
        if self.exchange_interval <= 0 or self.early_stop_patience <= 0:
            raise ValueError("exchange_interval and early_stop_patience must be positive")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        for name in ("w1", "w2", "wu"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.w1 == 0.0 and self.w2 == 0.0:
            raise ValueError("At least one of w1 or w2 must be positive")


def _to_numpy(array) -> np.ndarray:
    if hasattr(array, "detach"):
        array = array.detach().cpu().numpy()
    result = np.asarray(array, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Energy parameters must contain only finite values")
    return result


def _prepare_fields(fields) -> np.ndarray:
    arr = _to_numpy(fields)
    if arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] == 1:
        arr = arr[0, 0]
    elif arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] not in (20, 21):
        raise ValueError("fields must have shape [L, 20] or [L, 21] (optionally batch-1)")
    return np.ascontiguousarray(arr[:, :_NUM_AA], dtype=np.float64)


def _prepare_couplings(couplings, length: int) -> np.ndarray:
    arr = _to_numpy(couplings)
    if arr.ndim in (4, 5) and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[0] != length or arr.shape[1] != length:
            raise ValueError("couplings site axes must match fields length")
        n_sq = arr.shape[2]
        alphabet = int(round(math.sqrt(n_sq)))
        if alphabet not in (20, 21) or alphabet * alphabet != n_sq:
            raise ValueError("Flattened couplings last axis must be 400 or 441")
        arr = arr.reshape(length, length, alphabet, alphabet)
    elif arr.ndim == 4:
        if (
            arr.shape[0] != length
            or arr.shape[1] != length
            or arr.shape[2] != arr.shape[3]
            or arr.shape[2] not in (20, 21)
        ):
            raise ValueError("couplings must have shape [L, L, 20, 20] or [L, L, 21, 21]")
    else:
        raise ValueError("couplings must be 3D or 4D (optionally batch-1)")

    cropped = arr[:, :, :_NUM_AA, :_NUM_AA]
    sym = 0.5 * (cropped + np.transpose(cropped, (1, 0, 3, 2)))
    diag_idx = np.arange(length)
    sym[diag_idx, diag_idx, :, :] = 0.0
    return np.ascontiguousarray(sym, dtype=np.float64)


def _encode_sequence(sequence: str, length: int) -> list[int]:
    if not isinstance(sequence, str) or len(sequence) != length:
        raise ValueError(f"sequence must be a string of length {length}")
    try:
        return [_AA_TO_INDEX[aa] for aa in sequence]
    except KeyError as exc:
        raise ValueError(
            "sequence must contain only standard uppercase amino acids (ARNDCQEGHILKMFPSTWYV)"
        ) from exc


def _decode_sequence(indices: list[int]) -> str:
    return "".join(AMINO_ACIDS[idx] for idx in indices)


def _sequence_energy(indices: list[int], fields: np.ndarray, couplings: np.ndarray) -> float:
    length = len(indices)
    single = -sum(float(fields[i, indices[i]]) for i in range(length))
    pair = 0.0
    for i in range(length):
        ai = indices[i]
        for j in range(i + 1, length):
            pair -= float(couplings[i, j, ai, indices[j]])
    return single + pair


def _delta_energy(
    indices: list[int],
    pos: int,
    new_aa: int,
    fields: np.ndarray,
    couplings: np.ndarray,
) -> float:
    old_aa = indices[pos]
    if new_aa == old_aa:
        return 0.0
    delta = -(float(fields[pos, new_aa]) - float(fields[pos, old_aa]))
    row = couplings[pos]
    for j, aj in enumerate(indices):
        if j != pos:
            delta -= float(row[j, new_aa, aj]) - float(row[j, old_aa, aj])
    return delta


def potts_energy(sequence: str, fields, couplings) -> dict[str, float]:
    """Compute exact single-site, pairwise and total Potts MRF energy for one peptide."""
    h = _prepare_fields(fields)
    length = h.shape[0]
    e = _prepare_couplings(couplings, length)
    indices = _encode_sequence(sequence, length)
    single = -sum(float(h[i, indices[i]]) for i in range(length))
    pair = -sum(
        float(e[i, j, indices[i], indices[j]]) for i in range(length) for j in range(i + 1, length)
    )
    return {"single": single, "pair": pair, "total": single + pair}


def _softmax_rows(logits: np.ndarray, temperature: float) -> tuple[np.ndarray, np.ndarray]:
    scaled = logits / temperature
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - log_z
    probs = np.exp(log_probs)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    return probs, log_probs


def _sample_categorical(probs_row: np.ndarray, rng: random.Random) -> int:
    u = rng.random()
    cumulative = 0.0
    for idx in range(_NUM_AA - 1):
        cumulative += float(probs_row[idx])
        if u <= cumulative:
            return idx
    return _NUM_AA - 1


def _validate_fixed_positions(
    fixed_positions: Mapping[int, str] | None, length: int
) -> dict[int, int]:
    if fixed_positions is None:
        return {}
    locked: dict[int, int] = {}
    for pos, aa in fixed_positions.items():
        if type(pos) is not int or not (0 <= pos < length):
            raise ValueError(f"fixed position index out of range [0, {length - 1}]: {pos!r}")
        if not isinstance(aa, str) or aa not in _AA_TO_INDEX:
            raise ValueError(f"fixed residue at position {pos} must be a standard amino acid")
        locked[pos] = _AA_TO_INDEX[aa]
    return locked


def _run_remc_trajectory(
    init_sequences: list[list[int]],
    fields: np.ndarray,
    couplings: np.ndarray,
    proposal_probs: list[np.ndarray | None],
    proposal_log_probs: list[np.ndarray | None],
    temperatures: tuple[float, ...],
    mutable_positions: list[int],
    n_steps: int,
    exchange_interval: int,
    early_stop_patience: int,
    rng: random.Random,
    *,
    wu: float = 0.0,
    eval_physical: Callable[[str], tuple[float, float]] | None = None,
) -> tuple[list[int], float, float, float, float]:
    n_replicas = len(temperatures)
    betas = [1.0 / temp for temp in temperatures]
    seqs = [list(seq) for seq in init_sequences]
    nn_energies = [_sequence_energy(seq, fields, couplings) for seq in seqs]
    phys_terms = [
        eval_physical(_decode_sequence(seq)) if eval_physical is not None else (0.0, 0.0)
        for seq in seqs
    ]
    total_energies = [
        nn_energies[k] + wu * (phys_terms[k][0] + phys_terms[k][1]) for k in range(n_replicas)
    ]

    best_idx = min(range(n_replicas), key=total_energies.__getitem__)
    best_seq = list(seqs[best_idx])
    best_stab, best_bind = phys_terms[best_idx]
    best_total = total_energies[best_idx]
    no_improve = 0

    for step in range(1, n_steps + 1):
        for k in range(n_replicas):
            beta = betas[k]
            probs_k = proposal_probs[k]
            log_probs_k = proposal_log_probs[k]
            seq = seqs[k]
            for _ in range(n_replicas):
                pos = rng.choice(mutable_positions)
                old_aa = seq[pos]
                if probs_k is None:
                    new_aa = rng.randrange(_NUM_AA)
                    log_hastings = 0.0
                else:
                    new_aa = _sample_categorical(probs_k[pos], rng)
                    log_hastings = float(log_probs_k[pos, old_aa] - log_probs_k[pos, new_aa])
                if new_aa == old_aa:
                    continue

                d_nn = _delta_energy(seq, pos, new_aa, fields, couplings)
                cand_nn = nn_energies[k] + d_nn
                if eval_physical is not None:
                    seq[pos] = new_aa
                    cand_stab, cand_bind = eval_physical(_decode_sequence(seq))
                    seq[pos] = old_aa
                    cand_total = cand_nn + wu * (cand_stab + cand_bind)
                else:
                    cand_stab, cand_bind = 0.0, 0.0
                    cand_total = cand_nn

                delta_total = cand_total - total_energies[k]
                log_accept = -beta * delta_total + log_hastings
                if log_accept >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_accept:
                    seq[pos] = new_aa
                    nn_energies[k] = cand_nn
                    phys_terms[k] = (cand_stab, cand_bind)
                    total_energies[k] = cand_total

        if n_replicas > 1 and step % exchange_interval == 0:
            for k in range(n_replicas - 1):
                delta_swap = (betas[k] - betas[k + 1]) * (total_energies[k] - total_energies[k + 1])
                if delta_swap >= 0.0 or math.log(max(rng.random(), 1e-300)) < delta_swap:
                    seqs[k], seqs[k + 1] = seqs[k + 1], seqs[k]
                    nn_energies[k], nn_energies[k + 1] = nn_energies[k + 1], nn_energies[k]
                    phys_terms[k], phys_terms[k + 1] = phys_terms[k + 1], phys_terms[k]
                    total_energies[k], total_energies[k + 1] = (
                        total_energies[k + 1],
                        total_energies[k],
                    )

        step_best = min(range(n_replicas), key=total_energies.__getitem__)
        if total_energies[step_best] < best_total - 1e-12:
            best_seq = list(seqs[step_best])
            best_stab, best_bind = phys_terms[step_best]
            best_total = total_energies[step_best]
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= early_stop_patience:
                break

    exact_nn = _sequence_energy(best_seq, fields, couplings)
    exact_total = exact_nn + wu * (best_stab + best_bind)
    return best_seq, exact_nn, best_stab, best_bind, exact_total


def design_peptides(
    seq_fields,
    seq_couplings,
    *,
    inv_fields=None,
    inv_couplings=None,
    fixed_positions: Mapping[int, str] | None = None,
    physical_energy_fn: Callable[[str], tuple[float, float]] | None = None,
    config: REMCConfig | None = None,
) -> list[dict[str, object]]:
    """Design peptides *de novo* via two-stage energy-guided REMC (Methods, Algorithm 2).

    Stage 1 optimizes the composite neural Potts MRF energy
    ``E_nn(x) = w1 * E^(1)(x) + w2 * E^(2)(x)`` across ``n_greedy`` semi-greedy
    and ``n_random`` random initializations. When ``physical_energy_fn`` is
    provided (returning ``(E_stab, E_bind)`` such as EvoEF2/UniDesign terms),
    Stage 2 refines the top Stage 1 candidates under
    ``E_full(x) = E_nn(x) + wu * (E_stab(x) + E_bind(x))``.
    """
    cfg = REMCConfig() if config is None else config
    h1 = _prepare_fields(seq_fields)
    length = h1.shape[0]
    e1 = _prepare_couplings(seq_couplings, length)

    if inv_fields is not None or inv_couplings is not None:
        if inv_fields is None or inv_couplings is None:
            raise ValueError("Provide both inv_fields and inv_couplings for structure conditioning")
        h2 = _prepare_fields(inv_fields)
        if h2.shape[0] != length:
            raise ValueError("inv_fields length must match seq_fields length")
        e2 = _prepare_couplings(inv_couplings, length)
        fields = cfg.w1 * h1 + cfg.w2 * h2
        couplings = cfg.w1 * e1 + cfg.w2 * e2
    else:
        if cfg.w2 > 0.0:
            raise ValueError("w2 > 0 requires both inv_fields and inv_couplings")
        fields = cfg.w1 * h1
        couplings = cfg.w1 * e1

    locked = _validate_fixed_positions(fixed_positions, length)
    mutable_positions = [pos for pos in range(length) if pos not in locked]

    if not mutable_positions:
        fixed_seq = [locked[pos] for pos in range(length)]
        seq_str = _decode_sequence(fixed_seq)
        nn_e = _sequence_energy(fixed_seq, fields, couplings)
        if physical_energy_fn is not None:
            stab, bind = physical_energy_fn(seq_str)
            stab, bind = float(stab), float(bind)
            full_e = nn_e + cfg.wu * (stab + bind)
        else:
            stab, bind, full_e = 0.0, 0.0, nn_e
        return [
            {
                "sequence": seq_str,
                "energy_nn": nn_e,
                "energy_stab": stab,
                "energy_bind": bind,
                "energy_full": full_e,
            }
        ]

    rng = random.Random(cfg.seed)
    n_replicas = len(cfg.temperatures)
    greedy_argmax = np.argmax(h1, axis=-1).tolist()

    # Energy-guided softmax proposals for lower-temperature replicas; uniform for highest.
    proposal_probs: list[np.ndarray | None] = []
    proposal_log_probs: list[np.ndarray | None] = []
    for k, temp in enumerate(cfg.temperatures):
        if n_replicas > 1 and k == n_replicas - 1:
            proposal_probs.append(None)
            proposal_log_probs.append(None)
        else:
            probs, log_probs = _softmax_rows(h1, temp)
            proposal_probs.append(probs)
            proposal_log_probs.append(log_probs)

    def _init_sequence(semi_greedy: bool) -> list[int]:
        seq = [0] * length
        for pos in range(length):
            if pos in locked:
                seq[pos] = locked[pos]
            elif semi_greedy and rng.random() < cfg.greedy_prob:
                seq[pos] = int(greedy_argmax[pos])
            else:
                seq[pos] = rng.randrange(_NUM_AA)
        return seq

    stage1_best: dict[str, tuple[list[int], float]] = {}
    total_runs = cfg.n_greedy + cfg.n_random
    for run_idx in range(total_runs):
        semi_greedy = run_idx < cfg.n_greedy
        init_seqs = [_init_sequence(semi_greedy) for _ in range(n_replicas)]
        best_seq, nn_e, _, _, _ = _run_remc_trajectory(
            init_seqs,
            fields,
            couplings,
            proposal_probs,
            proposal_log_probs,
            cfg.temperatures,
            mutable_positions,
            cfg.n_steps_stage1,
            cfg.exchange_interval,
            cfg.early_stop_patience,
            rng,
        )
        seq_str = _decode_sequence(best_seq)
        prev = stage1_best.get(seq_str)
        if prev is None or nn_e < prev[1]:
            stage1_best[seq_str] = (best_seq, nn_e)

    ranked_stage1 = sorted(stage1_best.items(), key=lambda item: item[1][1])
    if physical_energy_fn is None:
        return [
            {
                "sequence": seq_str,
                "energy_nn": nn_e,
                "energy_stab": 0.0,
                "energy_bind": 0.0,
                "energy_full": nn_e,
            }
            for seq_str, (_, nn_e) in ranked_stage1[: cfg.top_k]
        ]

    # Stage 2: refine top unique Stage 1 seeds with hybrid neural-physical energy (Eq. 11).
    physical_cache: dict[str, tuple[float, float]] = {}

    def _cached_physical(seq_str: str) -> tuple[float, float]:
        cached = physical_cache.get(seq_str)
        if cached is not None:
            return cached
        stab, bind = physical_energy_fn(seq_str)
        stab, bind = float(stab), float(bind)
        if not (math.isfinite(stab) and math.isfinite(bind)):
            raise ValueError("physical_energy_fn must return finite (E_stab, E_bind) values")
        physical_cache[seq_str] = (stab, bind)
        return stab, bind

    stage2_best: dict[str, dict[str, object]] = {}
    for _, (seed_seq, _) in ranked_stage1[: cfg.top_k]:
        init_seqs = [list(seed_seq) for _ in range(n_replicas)]
        best_seq, nn_e, stab, bind, full_e = _run_remc_trajectory(
            init_seqs,
            fields,
            couplings,
            proposal_probs,
            proposal_log_probs,
            cfg.temperatures,
            mutable_positions,
            cfg.n_steps_stage2,
            cfg.exchange_interval,
            cfg.early_stop_patience,
            rng,
            wu=cfg.wu,
            eval_physical=_cached_physical,
        )
        seq_str = _decode_sequence(best_seq)
        prev = stage2_best.get(seq_str)
        if prev is None or full_e < float(prev["energy_full"]):
            stage2_best[seq_str] = {
                "sequence": seq_str,
                "energy_nn": nn_e,
                "energy_stab": stab,
                "energy_bind": bind,
                "energy_full": full_e,
            }

    return sorted(stage2_best.values(), key=lambda item: float(item["energy_full"]))[: cfg.top_k]
