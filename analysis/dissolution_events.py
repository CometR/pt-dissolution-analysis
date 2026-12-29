"""Reading of the per-iteration PDB files, detection of the dissolution events, and csv output of event averages."""
import os
from collections import namedtuple

import numpy as np
import pandas as pd

import config
import we_trace_weights as wt

CRYSTALLINE_CODES = (1, 2, 3)   # fcc, hcp, bcc

# iteration: WE iteration in which the atom is missing.
# group: C1, C2-S1 or C2-S2.  shared: the walker still belongs to both C1 and C2.
Event = namedtuple("Event", "traj iteration atom_id group weight shared")


def rolling_avg_path(traj_idx, iteration):
    """Particle atoms with coordinates and structure code."""
    name = f"concat_{config.CONCATNUM}_{traj_idx}"
    return os.path.join(config.PRODUCT_DIR, "RollingAvg_CN_GCN", "RollingAvg_Result", name,
                        f"{name}_iter{iteration}_ROLLINGavg.pdb")


def coordination_path(traj_idx, iteration):
    """The same atoms with CN and GCN."""
    name = f"concat_{config.CONCATNUM}_{traj_idx}"
    return os.path.join(config.PRODUCT_DIR, "RollingAvg_CN_GCN", name,
                        f"{name}_iter{iteration}_ROLLINGavg_particle.pdb")


def read_trajectory(traj_idx):
    """
    Read all iterations of a trajectory.

    Returns a list in which element ``k`` is iteration ``k + 1``, as
    ``{atom_id: (x, y, z, is_crystalline)}``.
    """
    frames = []
    for iteration in range(1, config.N_FRAMES + 1):
        atoms = {}
        with open(rolling_avg_path(traj_idx, iteration)) as f:
            for line in f:
                if line.startswith("ATOM"):
                    code = int(round(float(line[60:66])))
                    atoms[int(line[6:11])] = (float(line[30:38]), float(line[38:46]), float(line[46:54]),
                                              code in CRYSTALLINE_CODES)
        frames.append(atoms)
    return frames


def read_coordination(traj_idx, iteration):
    """Read ``{atom_id: (CN, GCN)}`` of one iteration."""
    data = {}
    with open(coordination_path(traj_idx, iteration)) as f:
        for line in f:
            if line.startswith("ATOM"):
                parts = line.split()
                data[int(parts[1])] = (float(parts[9]), float(parts[10]))
    return data


def lost_atoms(trajectories, excluded=False):
    """
    Yield ``(traj_idx, iteration, atom_id)`` for every atom that is absent after being present one iteration before.

    ``trajectories`` is ``{traj_idx: frames}`` in the order of ``config.TRAJ_IDS``. The events are
    numbered in this order from 1. Those in ``config.EXCLUDED_EVENTS`` are left out; with
    ``excluded=True`` only those are given.
    """
    number = 0
    for traj_idx, frames in trajectories.items():
        for k in range(1, len(frames)):
            for atom_id in set(frames[k - 1]) - set(frames[k]):
                number += 1
                if (number in config.EXCLUDED_EVENTS) == excluded:
                    yield traj_idx, k + 1, atom_id


def dissolution_events(trajectories, weights, walker_ids):
    """
    List of the dissolution events as ``Event``.

    An event that appears in several trajectories because they are the same walker is counted once
    in each cluster. Events with ``shared=True`` appear in both clusters and are left out of the averages.
    """
    pure_from = wt.label_pure_from(walker_ids)
    seen, events = set(), []
    for traj_idx, iteration, atom_id in lost_atoms(trajectories):
        cluster = config.cluster_of(traj_idx)
        key = (cluster, wt.walker_of(walker_ids, traj_idx, iteration), iteration, atom_id)
        if key in seen:
            continue
        seen.add(key)
        group = cluster
        if cluster == "C2":
            group = "C2-S1" if iteration <= config.STAGE_BOUNDARY else "C2-S2"
        events.append(Event(traj_idx, iteration, atom_id, group,
                            wt.weight_of(weights, traj_idx, iteration),
                            iteration < pure_from[traj_idx]))
    return events


def write_csv(df, name):
    df.to_csv(os.path.join(config.OUTPUT_DIR, name + ".csv"), index=False, float_format="%.8g", encoding="utf-8")


def write_event_average(events, traces, time_ns, t_min, t_max, groups, name):
    """
    Write the weighted mean and SEM of each group, the traces of the individual events and the event table.

    ``traces[i]`` belongs to ``events[i]``. Only ``t_min <= time_ns <= t_max`` is written.
    """
    sel = (time_ns >= t_min - 1e-9) & (time_ns <= t_max + 1e-9)
    mean, individual, table = {"Time_ns": time_ns[sel]}, {"Time_ns": time_ns[sel]}, []
    for group in groups:
        members = [(ev, trace[sel]) for ev, trace in zip(events, traces) if ev.group == group]
        mean[f"{group}_weighted_mean"], mean[f"{group}_weighted_SEM"] = wt.weighted_nanmean_and_sem(
            [trace for _, trace in members], [ev.weight for ev, _ in members])
        for n, (ev, trace) in enumerate(members, start=1):
            label = f"{group}_event{n:02d}"
            individual[label] = trace
            table.append({"Event": label, "Group": group, "Trajectory": ev.traj,
                          "WE_iteration": ev.iteration, "Atom_ID": ev.atom_id, "WE_weight": ev.weight})
    write_csv(pd.DataFrame(mean), f"{name}_weighted_mean")
    write_csv(pd.DataFrame(individual), f"{name}_individual_events")
    write_csv(pd.DataFrame(table), f"{name}_event_table")
