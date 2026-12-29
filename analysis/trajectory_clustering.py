"""
Crystallinity, dissolution and clustering of the trajectories.

1. PELT change-point detection on the crystallinity of each trajectory gives the segment with the
   largest crystallinity drop (rupture).
2. Agglomerative clustering with K = 2 on the drop and the slope of this segment. The PELT penalty is
   the one with the highest silhouette score.
3. Trajectories that contain the same rupture because they were the same walker get the same cluster.
"""
import numpy as np
import pandas as pd
import ruptures as rpt
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config
import dissolution_events as de
import we_trace_weights as wt

N_CLUSTERS = 2
MIN_SEGMENT = 2                          # shortest PELT segment, in frames
KAPPA_GRID = np.linspace(2.0, 8.0, 25)   # PELT penalty = kappa * ln(number of frames)

TRAJ = config.TRAJ_IDS
N_FRAMES = config.N_FRAMES


def crystalline_and_dissolved_fraction(trajectories):
    """Crystalline and dissolved atoms divided by the initial number of atoms (n_traj x n_frames)."""
    n_atoms = np.array([[len(atoms) for atoms in frames] for frames in trajectories.values()])
    n_cryst = np.array([[sum(a[3] for a in atoms.values()) for atoms in frames]
                        for frames in trajectories.values()])
    # The atoms of the excluded events are not counted as dissolved.
    for traj_idx, iteration, _ in de.lost_atoms(trajectories, excluded=True):
        n_atoms[TRAJ.index(traj_idx), iteration - 1:] += 1
    n_dissolved = np.maximum(config.TOTAL_PARTICLES - n_atoms, 0)
    return n_cryst / config.TOTAL_PARTICLES, n_dissolved / config.TOTAL_PARTICLES


def rupture(crystallinity, penalty):
    """PELT segment with the largest crystallinity drop, as ``(drop, slope per ns, start, end)``."""
    ends = rpt.Pelt("rbf", min_size=MIN_SEGMENT, jump=1).fit(crystallinity).predict(pen=penalty)
    segments = list(zip([0] + ends[:-1], ends))
    drops = [crystallinity[s] - crystallinity[e - 1] for s, e in segments]
    n = int(np.argmax(drops))
    start, end = segments[n]
    return drops[n], drops[n] / ((end - start) * config.DT_NS), start, end


def cluster(drop, slope):
    """Standardized features and their Ward cluster labels."""
    features = StandardScaler().fit_transform(np.column_stack([drop, slope]))
    return features, AgglomerativeClustering(n_clusters=N_CLUSTERS, linkage="ward").fit_predict(features)


def best_penalty(crystallinity):
    """PELT penalty with the highest silhouette score."""
    scores = []
    for kappa in KAPPA_GRID:
        drop, slope, _, _ = zip(*[rupture(c, kappa * np.log(N_FRAMES)) for c in crystallinity])
        scores.append(silhouette_score(*cluster(drop, slope)))
    n = int(np.argmax(scores))
    return KAPPA_GRID[n] * np.log(N_FRAMES)


def shared_iterations(walker_ids, i, j):
    """Number of leading trace entries (from iteration 0) in which two trajectories are the same walker."""
    n = 0
    while n <= N_FRAMES and walker_ids[i][n] == walker_ids[j][n]:
        n += 1
    return n


def lineage_groups(walker_ids, ends):
    """
    Groups of trajectories that contain the same rupture.

    Two trajectories are linked when the rupture segment of one ends within the iterations in which
    both are the same walker.
    """
    groups = [{i} for i in range(len(TRAJ))]
    for i in range(len(TRAJ)):
        for j in range(i + 1, len(TRAJ)):
            if shared_iterations(walker_ids, TRAJ[i], TRAJ[j]) >= min(ends[i], ends[j]):
                linked = [g for g in groups if i in g or j in g]
                groups = [g for g in groups if g not in linked] + [set().union(*linked)]
    return groups


def assign_clusters(drop, slope, ends, walker_ids):
    """Cluster labels (1 or 2) after the lineage constraint; cluster 2 has the larger mean drop."""
    labels = cluster(drop, slope)[1]
    for group in lineage_groups(walker_ids, ends):
        members = sorted(group)
        counts = np.bincount(labels[members], minlength=N_CLUSTERS)
        if counts[0] == counts[1]:   # tie: label of the trajectory with the largest drop
            labels[members] = labels[max(members, key=lambda m: drop[m])]
        else:
            labels[members] = np.argmax(counts)
    if drop[labels == 0].mean() > drop[labels == 1].mean():
        labels = 1 - labels
    return labels + 1


if __name__ == "__main__":
    weights, walker_ids = wt.load_traces()
    trajectories = {i: de.read_trajectory(i) for i in TRAJ}
    crystallinity, dissolved = crystalline_and_dissolved_fraction(trajectories)
    time_ns = np.arange(N_FRAMES) * config.DT_NS

    # Clustering
    penalty = best_penalty(crystallinity)
    drop, slope, starts, ends = map(np.array, zip(*[rupture(c, penalty) for c in crystallinity]))
    labels = assign_clusters(drop, slope, ends, walker_ids)
    cluster_2 = [i for i, label in zip(TRAJ, labels) if label == 2]
    stage_boundary = starts[labels == 2].min() - 1   # stage 2 starts with the first rupture in cluster 2
    if cluster_2 != config.CLUSTER_2 or stage_boundary != config.STAGE_BOUNDARY:
        print("WARNING: CLUSTER_2 or STAGE_BOUNDARY in config.py differs from this result.")

    names = [f"Trajectory {i} (C{label})" for i, label in zip(TRAJ, labels)]
    for name, values in (("crystallinity", crystallinity), ("dissolved_fraction", dissolved)):
        de.write_csv(pd.DataFrame({"Time_ns": time_ns, **dict(zip(names, values))}), name)
    de.write_csv(pd.DataFrame({
        "Trajectory": TRAJ, "Group": [f"C{label}" for label in labels],
        "Delta_crystallinity_rupture": drop, "Slope_per_ns": slope,
        "WE_weight_final_iteration": [weights[i][N_FRAMES] for i in TRAJ],
    }), "clustering_features")
