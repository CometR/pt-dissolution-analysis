"""
Radial strain around the dissolution site, WE-weighted.

The radial strain is calculated from the displacement of the atoms relative to a fitted fcc lattice.
It is averaged over the atoms that were within 0-1 nm and 1-2 nm of the dissolving atom in the frame
before the event. The cross-covariance of the two shells is taken at the lag with the largest
absolute cross-correlation.

The strain calculation is slow.
"""
import numpy as np
import pandas as pd

import config
import dissolution_events as de
import we_trace_weights as wt

FRAMES = 30                # frames before and after the event
LATTICE_CONSTANT = 3.9231  # Pt, Angstrom
KERNEL_WIDTH = 2.0         # Gaussian weight of the neighbors, Angstrom
SHELLS = {"inner": (0.0, 10.0), "outer": (10.0, 20.0)}   # Angstrom


def fit_lattice(model):
    """Ideal fcc lattice positions of the atoms (N x 3)."""
    middle = (model.max(axis=0) + model.min(axis=0)) / 2
    origin = model[np.argmin(np.linalg.norm(model - middle, axis=1))]
    centered = model - origin
    U = np.linalg.svd(centered.T @ centered)[0]
    half = LATTICE_CONSTANT / 2
    return np.round(centered @ U / half) * half @ U.T + origin


def radial_strain(model):
    """Radial component of the local strain tensor of each atom; 0 for atoms with fewer than four neighbors."""
    displacement = model - fit_lattice(model)
    center = model.mean(axis=0)
    strain = np.zeros(len(model))
    for i, position in enumerate(model):
        dist_sq = np.sum((model - position) ** 2, axis=1)
        near = dist_sq <= (3 * KERNEL_WIDTH) ** 2
        near[i] = False
        if near.sum() < 4:
            continue
        w = np.exp(-0.5 * dist_sq[near] / KERNEL_WIDTH ** 2)[:, np.newaxis]
        dr = model[near] - position
        du = displacement[near] - displacement[i]
        try:
            gradient = np.linalg.solve(dr.T @ (w * dr), dr.T @ (w * du)).T
        except np.linalg.LinAlgError:
            continue
        radius = np.linalg.norm(position - center)
        if radius > 0:
            n = (position - center) / radius
            strain[i] = n @ (0.5 * (gradient + gradient.T)) @ n
    return strain


def shell_traces(frames, ev, strain_of):
    """Shell-averaged radial strain around one event."""
    reference = frames[ev.iteration - 2]
    site = np.array(reference[ev.atom_id][:3])
    distance = {a: np.linalg.norm(np.array(atom[:3]) - site) for a, atom in reference.items()}
    traces = {}
    for shell, (r_min, r_max) in SHELLS.items():
        members = [a for a, d in distance.items() if r_min < d <= r_max]
        traces[shell] = np.full(2 * FRAMES + 1, np.nan)
        for n in range(2 * FRAMES + 1):
            iteration = ev.iteration - FRAMES + n
            if 1 <= iteration <= config.N_FRAMES:
                strain = strain_of(ev.traj, iteration)
                values = [strain[a] for a in members if a in strain]
                if values:
                    traces[shell][n] = np.mean(values)
    return traces


def max_cross_covariance(inner, outer):
    """Cross-correlation of the two mean curves from the frame before the event on."""
    s1, s2 = (pd.Series(s).interpolate().fillna(0).to_numpy()[FRAMES - 1:] for s in (inner, outer))
    corr = np.correlate((s2 - s2.mean()) / s2.std(), (s1 - s1.mean()) / s1.std(), mode="full") / len(s1)
    n = int(np.argmax(np.abs(corr)))
    return {"Max_cross_correlation": corr[n],
            "Lag_ps": round((n - len(s1) + 1) * config.DT_NS * 1000),
            "Max_cross_covariance": corr[n] * s1.std() * s2.std()}


if __name__ == "__main__":
    weights, walker_ids = wt.load_traces()
    trajectories = {i: de.read_trajectory(i) for i in config.TRAJ_IDS}
    events = [ev for ev in de.dissolution_events(trajectories, weights, walker_ids) if not ev.shared]

    calculated = {}

    def strain_of(traj_idx, iteration):
        """Radial strain of each atom, ``{atom_id: strain}``; calculated once per frame."""
        if (traj_idx, iteration) not in calculated:
            atoms = trajectories[traj_idx][iteration - 1]
            model = np.array([atom[:3] for atom in atoms.values()])
            calculated[traj_idx, iteration] = dict(zip(atoms, radial_strain(model)))
        return calculated[traj_idx, iteration]

    time_ns = np.arange(-FRAMES, FRAMES + 1) * config.DT_NS
    rows = []
    for group in ("C1", "C2-S2"):
        members = [ev for ev in events if ev.group == group]
        traces = [shell_traces(trajectories[ev.traj], ev, strain_of) for ev in members]
        curves = {}
        for shell in SHELLS:
            values = [t[shell] for t in traces]
            de.write_event_average(members, values, time_ns, 0.0, 0.17, [group], f"radial_strain_{group}_{shell}")
            curves[shell], _ = wt.weighted_nanmean_and_sem(values, [ev.weight for ev in members])
        rows.append({"Group": group, **max_cross_covariance(curves["inner"], curves["outer"])})
    de.write_csv(pd.DataFrame(rows), "radial_strain_cross_covariance")
