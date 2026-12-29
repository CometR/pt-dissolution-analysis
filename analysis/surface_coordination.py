"""
Fraction of low-CN atoms among the surface atoms, WE-weighted.

For each cluster C, the atom counts are weighted by the probability w_i(t) of each walker:

    f_C(t) = sum_i w_i(t) n_low,i(t) / sum_i w_i(t) n_surf,i(t)
"""
import numpy as np
import pandas as pd

import config
import dissolution_events as de
import we_trace_weights as wt

SURFACE_CN_MAX = 11   # surface atoms: CN <= 11
LOW_CN_MAX = 4        # low-CN atoms: CN <= 4


if __name__ == "__main__":
    weights, walker_ids = wt.load_traces()
    rows = []
    for iteration in range(1, config.N_FRAMES + 1):
        low, surface = {"C1": 0.0, "C2": 0.0}, {"C1": 0.0, "C2": 0.0}
        # Each walker is counted once. A walker shared by both clusters is counted in the cluster of
        # its first trajectory.
        for traj_idx in wt.unique_walker_indices(walker_ids, config.TRAJ_IDS, iteration):
            cn = np.array([c for c, _ in de.read_coordination(traj_idx, iteration).values()])
            cluster = config.cluster_of(traj_idx)
            weight = weights[traj_idx][iteration]
            low[cluster] += weight * np.sum(cn <= LOW_CN_MAX)
            surface[cluster] += weight * np.sum(cn <= SURFACE_CN_MAX)
        row = {"Time_ns": iteration * config.DT_NS}
        for cluster in ("C1", "C2"):
            row[f"{cluster}_fraction"] = low[cluster] / surface[cluster] if surface[cluster] else np.nan
            row[f"{cluster}_weighted_low_CN_count"] = low[cluster]
            row[f"{cluster}_weighted_surface_count"] = surface[cluster]
        rows.append(row)
    de.write_csv(pd.DataFrame(rows), "low_CN_fraction")
