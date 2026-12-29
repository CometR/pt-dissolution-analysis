"""
Crystalline fraction of the atoms around the dissolution site, WE-weighted.

The atoms are counted in shells of 0-1 nm and 1-2 nm around the last position of the dissolving
atom, after each frame is aligned to the frame before the event. The value of that frame is
subtracted for each event before averaging.
"""
import numpy as np

import config
import dissolution_events as de
import we_trace_weights as wt

FRAMES_BEFORE, FRAMES_AFTER = 25, 17
SHELLS = {"inner": (0.0, 10.0), "outer": (10.0, 20.0)}   # Angstrom


def align(reference, frame):
    """Coordinates of ``frame`` after rigid alignment to ``reference`` on their common atoms (Kabsch)."""
    common = [a for a in reference if a in frame]
    P = np.array([reference[a][:3] for a in common])
    Q = np.array([frame[a][:3] for a in common])
    U, _, Vt = np.linalg.svd((Q - Q.mean(axis=0)).T @ (P - P.mean(axis=0)))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    coords = np.array([atom[:3] for atom in frame.values()])
    return (coords - Q.mean(axis=0)) @ R.T + P.mean(axis=0)


def shell_traces(frames, ev):
    """Change in the crystalline fraction of each shell around one event."""
    offsets = np.arange(-FRAMES_BEFORE, FRAMES_AFTER + 1)
    reference = frames[ev.iteration - 2]
    site = np.array(reference[ev.atom_id][:3])
    traces = {shell: np.full(len(offsets), np.nan) for shell in SHELLS}
    for n, offset in enumerate(offsets):
        k = ev.iteration - 1 + offset
        if not 0 <= k < len(frames):
            continue
        distance = np.linalg.norm(align(reference, frames[k]) - site, axis=1)
        crystalline = np.array([atom[3] for atom in frames[k].values()])
        others = np.array([a != ev.atom_id for a in frames[k]])
        for shell, (r_min, r_max) in SHELLS.items():
            sel = others & (distance > r_min) & (distance <= r_max)
            if sel.any():
                traces[shell][n] = crystalline[sel].mean()
    for trace in traces.values():
        baseline = trace[FRAMES_BEFORE - 1]
        if np.isfinite(baseline):
            trace -= baseline
    return traces


if __name__ == "__main__":
    weights, walker_ids = wt.load_traces()
    trajectories = {i: de.read_trajectory(i) for i in config.TRAJ_IDS}
    events = [ev for ev in de.dissolution_events(trajectories, weights, walker_ids) if not ev.shared]
    traces = [shell_traces(trajectories[ev.traj], ev) for ev in events]

    time_ns = np.arange(-FRAMES_BEFORE, FRAMES_AFTER + 1) * config.DT_NS
    groups = ["C1", "C2-S2"]
    inner, outer = [t["inner"] for t in traces], [t["outer"] for t in traces]
    de.write_event_average(events, inner, time_ns, -0.25, 0.0, groups, "local_crystallinity_before_inner")
    de.write_event_average(events, inner, time_ns, 0.0, 0.17, groups, "local_crystallinity_after_inner")
    de.write_event_average(events, outer, time_ns, 0.0, 0.17, groups, "local_crystallinity_after_outer")
