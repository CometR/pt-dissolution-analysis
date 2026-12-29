"""
Weighted-ensemble (WE) weights, walker identity and weighted statistics.

Weights
-------
Each trajectory ``i`` is a WE walker whose weight changes between iterations. The weights are
read from ``traj_<concatnum>_<i>_trace.txt``:

    # column  0: iteration (0 => initial state)
    # column  1: seg_id (or initial state ID)
    # column  2: weight

Iteration 0 is the shared initial state and has weight 0.

``..._iter{N}_ROLLINGavg.pdb`` is the walker at WE iteration ``N`` and has weight ``w[N]``.
A dissolution event is an atom that is present at iteration N and absent at N+1. It has the
weight ``w[N+1]`` of the iteration in which the atom is missing.

Averages
--------
Averages are normalized within each group:

    <x>_G = sum_i w_i x_i / sum_i w_i.

Standard errors use Kish's effective sample size:

    SEM = sqrt(weighted variance / n_eff),   n_eff = (sum_i w_i)^2 / sum_i w_i^2.
"""
import csv
import math
import os

import numpy as np

import config


# ---------------------------------------------------------------------------
# Trace files
# ---------------------------------------------------------------------------
def load_traces():
    """
    Read the trace files.

    Returns ``(weights, walker_ids)``, both ``{traj_idx: {iteration: value}}``. Raises an error if
    the retained trajectories differ from ``config.TRAJ_IDS``.

    Trajectories with the same walker (segment) id at an iteration are the same walker and have
    the same structure and weight. They are counted once in the averages, because the number of
    copies differs between walkers and iterations.
    """
    weights, walker_ids = {}, {}
    for i in range(config.N_TRACES):
        weights[i], walker_ids[i] = {}, {}
        path = os.path.join(config.TRACE_DIR, f"traj_{config.CONCATNUM}_{i}_trace.txt")
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    walker_ids[i][int(parts[0])] = int(parts[1])
                    weights[i][int(parts[0])] = float(parts[2])

    retained = [i for i in weights
                if weight_of(weights, i, config.N_FRAMES) >= config.MIN_FINAL_WEIGHT]
    if retained != config.TRAJ_IDS:
        raise ValueError(f"TRAJ_IDS {config.TRAJ_IDS} != trajectories above the weight cutoff {retained}")
    return weights, walker_ids


def weight_of(weights, traj_idx, iteration):
    """Weight of trajectory ``traj_idx`` at ``iteration``; 0.0 if it is not in the trace files."""
    return weights.get(traj_idx, {}).get(iteration, 0.0)


# ---------------------------------------------------------------------------
# Walker identity
# ---------------------------------------------------------------------------
def walker_of(walker_ids, traj_idx, iteration):
    """Walker id of trajectory ``traj_idx`` at ``iteration``; the trajectory itself if it is not in the trace."""
    walker = walker_ids.get(traj_idx, {}).get(iteration)
    return ("traj", traj_idx) if walker is None else walker


def unique_walker_indices(walker_ids, traj_indices, iteration):
    """One trajectory index per distinct walker at ``iteration``."""
    first = {}
    for i in traj_indices:
        first.setdefault(walker_of(walker_ids, i, iteration), i)
    return list(first.values())


def label_pure_from(walker_ids):
    """
    First iteration at which the walker of each trajectory belongs to one cluster only.

    The clusters are assigned from the whole trajectory, so before the lineages separate, a C1 and
    a C2 trajectory can be the same walker (trajectories 1, 3, 6, 9 and trajectory 8 up to
    iteration 120). Events in that period belong to both clusters.
    """
    pure = {}
    for i in config.TRAJ_IDS:
        last_mixed = 0
        for it in range(1, config.N_FRAMES + 1):
            walker = walker_of(walker_ids, i, it)
            clusters = {config.cluster_of(j) for j in config.TRAJ_IDS
                        if walker_of(walker_ids, j, it) == walker}
            if len(clusters) > 1:
                last_mixed = it
        pure[i] = last_mixed + 1
    return pure


# ---------------------------------------------------------------------------
# Weighted statistics
# ---------------------------------------------------------------------------
def kish_n_eff(weights):
    """Kish's effective sample size ``(sum w)^2 / sum w^2``."""
    w = np.asarray(weights, dtype=float)
    return float(np.sum(w) ** 2 / np.sum(w ** 2))


def weighted_mean_and_sem(values, weights):
    """Weighted mean and standard error, based on Kish's effective sample size."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    mean = np.sum(w * v) / np.sum(w)
    var = np.sum(w * (v - mean) ** 2) / np.sum(w)
    return float(mean), math.sqrt(var / kish_n_eff(w))


def weighted_nanmean_and_sem(traces, weights):
    """
    Weighted mean and standard error at each time point of ``traces`` (n_events x n_time).

    NaN values are ignored. Returns ``(mean, sem)``, both of length ``n_time``.
    """
    traces = np.asarray(traces, dtype=float)
    valid = np.isfinite(traces)
    clean = np.where(valid, traces, 0.0)
    w = valid * np.asarray(weights, dtype=float)[:, np.newaxis]   # weights with data at each time point

    w_sum = np.sum(w, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.sum(clean * w, axis=0) / w_sum
        var = np.sum(w * np.where(valid, clean - mean, 0.0) ** 2, axis=0) / w_sum
        n_eff = w_sum ** 2 / np.sum(w ** 2, axis=0)
        return mean, np.sqrt(var / n_eff)


# ---------------------------------------------------------------------------
# C1 relaxation time
# ---------------------------------------------------------------------------

def c1_relaxation_frames():
    """C1 relaxation time from the decay fit of crystallinity_response.py, rounded up to a whole frame."""
    path = os.path.join(config.OUTPUT_DIR, "decay_fit_summary.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run crystallinity_response.py first.")
    with open(path, newline="", encoding="utf-8") as f:
        tau_ps = float(next(csv.DictReader(f))["Tau_ps"])
    return math.ceil(tau_ps / (config.DT_NS * 1000))
