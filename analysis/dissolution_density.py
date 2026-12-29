"""
Number of dissolution events in a rolling window, WE-weighted mean and SEM of each cluster.

The window is one C1 relaxation time. Run crystallinity_response.py first.
"""
import numpy as np
import pandas as pd

import config
import dissolution_events as de
import we_trace_weights as wt


def rolling_counts(trajectories, walker_ids, window):
    """
    Iterations with a dissolution event in a centered window, ``{traj_idx: array of n_frames}``.

    An event that appears in several trajectories because they are the same walker is counted once,
    in the first of them.
    """
    timeline = {i: np.zeros(config.N_FRAMES) for i in trajectories}
    seen = set()
    for traj_idx, iteration, atom_id in de.lost_atoms(trajectories):
        key = (wt.walker_of(walker_ids, traj_idx, iteration), iteration, atom_id)
        if key not in seen:
            seen.add(key)
            timeline[traj_idx][iteration - 1] = 1
    return {i: np.convolve(t, np.ones(window), mode="same") for i, t in timeline.items()}


if __name__ == "__main__":
    weights, walker_ids = wt.load_traces()
    window = wt.c1_relaxation_frames()
    trajectories = {i: de.read_trajectory(i) for i in config.TRAJ_IDS}
    counts = rolling_counts(trajectories, walker_ids, window)

    columns = {"Time_ns": np.arange(config.N_FRAMES) * config.DT_NS}
    for cluster in ("C1", "C2"):
        members = [i for i in config.TRAJ_IDS if config.cluster_of(i) == cluster]
        mean, sem, n_walkers = [], [], []
        for k in range(config.N_FRAMES):
            distinct = wt.unique_walker_indices(walker_ids, members, k + 1)
            m, s = wt.weighted_mean_and_sem([counts[i][k] for i in distinct],
                                            [weights[i][k + 1] for i in distinct])
            mean.append(m)
            sem.append(s if len(distinct) > 1 else np.nan)   # not defined for a single walker
            n_walkers.append(len(distinct))
        columns[f"{cluster}_weighted_mean"] = mean
        columns[f"{cluster}_weighted_SEM"] = sem
        columns[f"{cluster}_n_walkers"] = n_walkers
    de.write_csv(pd.DataFrame(columns), "dissolution_density")
