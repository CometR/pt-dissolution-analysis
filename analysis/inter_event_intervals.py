"""
Intervals between successive dissolution events of a trajectory.

Each interval has the WE weight of the event at its end. Intervals that start before the lineages
of C1 and C2 have separated are left out.
"""
import pandas as pd

import config
import dissolution_events as de
import we_trace_weights as wt


if __name__ == "__main__":
    weights, walker_ids = wt.load_traces()
    trajectories = {i: de.read_trajectory(i) for i in config.TRAJ_IDS}
    events = de.dissolution_events(trajectories, weights, walker_ids)

    rows = []
    for traj_idx in config.TRAJ_IDS:
        own = [ev for ev in events if ev.traj == traj_idx]
        for first, second in zip(own, own[1:]):
            if second.iteration > first.iteration and not first.shared:
                rows.append({
                    "Group": second.group, "Trajectory": traj_idx,
                    "Start_iteration": first.iteration, "End_iteration": second.iteration,
                    "Interval_ps": round((second.iteration - first.iteration) * config.DT_NS * 1000),
                    "WE_weight": second.weight,
                })
    df = pd.DataFrame(rows)
    df = df[df["Group"].isin(["C1", "C2-S2"])].sort_values("Group", kind="stable")
    de.write_csv(df, "inter_event_intervals")
