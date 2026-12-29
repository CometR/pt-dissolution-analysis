"""
Coordination of the dissolving atom and its neighbors, WE-weighted.

The coordination number (CN) of the atom before it detaches, and the mean CN of its neighbors,
calculated as 12 GCN / CN. Time 0 is the last iteration in which the atom is present.
"""
import numpy as np

import config
import dissolution_events as de
import we_trace_weights as wt

FRAMES_BEFORE = 25


def coordination_traces(ev):
    """CN of the atom and mean CN of its neighbors in the iterations before the event."""
    cn = np.full(FRAMES_BEFORE + 1, np.nan)
    neighbor_cn = np.full(FRAMES_BEFORE + 1, np.nan)
    for n in range(FRAMES_BEFORE + 1):
        iteration = ev.iteration - 1 - FRAMES_BEFORE + n
        if iteration < 1:
            continue
        atom = de.read_coordination(ev.traj, iteration).get(ev.atom_id)
        if atom is not None:
            cn[n], gcn = atom
            neighbor_cn[n] = gcn * 12.0 / cn[n] if cn[n] > 0 else 0.0
    return cn, neighbor_cn


if __name__ == "__main__":
    weights, walker_ids = wt.load_traces()
    trajectories = {i: de.read_trajectory(i) for i in config.TRAJ_IDS}

    events, cn_traces, neighbor_traces = [], [], []
    for ev in de.dissolution_events(trajectories, weights, walker_ids):
        if ev.shared:
            continue
        cn, neighbor_cn = coordination_traces(ev)
        if np.isfinite(cn[-1]):
            events.append(ev)
            cn_traces.append(cn)
            neighbor_traces.append(neighbor_cn)

    time_ns = np.arange(-FRAMES_BEFORE, 1) * config.DT_NS
    groups = ["C1", "C2-S2"]
    de.write_event_average(events, cn_traces, time_ns, -0.17, 0.0, groups, "atom_CN")
    de.write_event_average(events, neighbor_traces, time_ns, -0.25, 0.0, groups, "neighbor_CN")
