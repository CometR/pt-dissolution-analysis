"""Input and output locations, and the settings of this dataset, shared by the analysis scripts.

Set the environment variable PT_DISSOLUTION_DATA to the folder that holds the
per-iteration input files. Default: ``<repository>/input``.
"""
import os

ANALYSIS_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.environ.get("PT_DISSOLUTION_DATA", os.path.join(ANALYSIS_DIR, "..", "input"))

OUTPUT_DIR = os.path.join(ANALYSIS_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PRODUCT_DIR = os.path.join(INPUT_DIR, "Product", "240326_WE_pos_290_unwrap")   # per-iteration PDB files
TRACE_DIR = os.path.join(INPUT_DIR, "Data", "240326_WE_pos_290_unwrap")        # WE trace files

CONCATNUM = 290
N_TRACES = 32           # trace files
N_FRAMES = 290          # WE iterations
DT_NS = 0.01            # 10 ps per iteration
TOTAL_PARTICLES = 102   # Pt atoms at the start

# Trajectories with a WE weight below this value at the final iteration are left out (see Methods).
# The retained and excluded trajectories differ by more than 30 orders of magnitude, so the
# selection does not depend on the exact cutoff.
MIN_FINAL_WEIGHT = 1e-3
TRAJ_IDS = list(range(16))   # retained trajectories; checked against the trace files at load time

# Results of trajectory_clustering.py used by the other scripts.
CLUSTER_2 = [1, 3, 6, 9]     # all other retained trajectories are C1
STAGE_BOUNDARY = 200         # last iteration of stage 1 (S1)

# Global event numbers left out of the analysis; the numbering is specific to this dataset. These are not
# detachments from the particle: the atoms had already detached and were temporarily counted as part of the
# particle. Each case was checked individually.
EXCLUDED_EVENTS = [130, 132, 153, 154, 155, 156]


def cluster_of(traj_idx):
    return "C2" if traj_idx in CLUSTER_2 else "C1"
