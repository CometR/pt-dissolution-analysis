"""
Crystallinity response to a dissolution event, WE-weighted.

The crystallinity at the event is subtracted for each event before averaging. The C1 mean is fitted
with an exponential decay, which gives the relaxation time tau used in dissolution_density.py.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

import config
import dissolution_events as de
import we_trace_weights as wt

FRAMES_BEFORE = 20
# Fit window of the C1 relaxation, in frames (fixed): 0 to 0.37 ns.
FRAMES_AFTER = 37
# Events with fewer frames than this before them are left out.
BASELINE_LEN = 10


def decay(t, plateau, drop, tau):
    return plateau + drop * np.exp(-t / tau)


def fit_c1_decay(time_ns, mean):
    """Fit the C1 mean from the event to the end of the window and write the relaxation time."""
    sel = time_ns >= 0
    t, y = time_ns[sel], mean[sel]
    popt, pcov = curve_fit(decay, t, y, p0=[y[-1], y[0] - y[-1], 0.1], maxfev=5000)
    perr = np.sqrt(np.diag(pcov))
    r2 = 1.0 - np.sum((y - decay(t, *popt)) ** 2) / np.sum((y - np.mean(y)) ** 2)
    pd.DataFrame([{
        "Group": "C1", "Plateau": popt[0], "Drop": popt[1],
        "Tau_ps": popt[2] * 1000, "Tau_err_ps": perr[2] * 1000, "R2": r2,
        "Fit_start_ns": t[0], "Fit_end_ns": t[-1],
    }]).to_csv(f"{config.OUTPUT_DIR}/decay_fit_summary.csv", index=False)


if __name__ == "__main__":
    weights, walker_ids = wt.load_traces()
    trajectories = {i: de.read_trajectory(i) for i in config.TRAJ_IDS}
    crystallinity = {i: np.array([sum(a[3] for a in atoms.values()) for atoms in frames]) / config.TOTAL_PARTICLES
                     for i, frames in trajectories.items()}

    events = [ev for ev in de.dissolution_events(trajectories, weights, walker_ids)
              if not ev.shared and ev.iteration > BASELINE_LEN]
    offsets = np.arange(-FRAMES_BEFORE, FRAMES_AFTER + 1)
    traces = []
    for ev in events:
        values = crystallinity[ev.traj]
        k = ev.iteration - 1 + offsets
        inside = (k >= 0) & (k < config.N_FRAMES)
        trace = np.full(len(offsets), np.nan)
        trace[inside] = values[k[inside]]
        traces.append(trace - values[ev.iteration - 1])

    time_ns = offsets * config.DT_NS
    de.write_event_average(events, traces, time_ns, -0.20, 0.37, ["C1", "C2-S2"], "crystallinity_response")

    c1 = [n for n, ev in enumerate(events) if ev.group == "C1"]
    mean, _ = wt.weighted_nanmean_and_sem([traces[n] for n in c1], [events[n].weight for n in c1])
    fit_c1_decay(time_ns, mean)
