"""Central configuration and small utilities for the project."""
import os
import random
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Paths (override ROOT with the environment variable S1F11_ROOT if needed)
# ----------------------------------------------------------------------------
ROOT = Path(os.environ.get("S1F11_ROOT", r"D:\sen1floods11\v1.1"))
RUNS = ROOT / "runs_v2"

DIRS = {
    "weak_img": ROOT / "data" / "flood_events" / "WeaklyLabeled" / "S1Weak",
    "weak_lbl": ROOT / "data" / "flood_events" / "WeaklyLabeled" / "S2IndexLabelWeak",
    "hand_img": ROOT / "data" / "flood_events" / "HandLabeled" / "S1Hand",
    "hand_lbl": ROOT / "data" / "flood_events" / "HandLabeled" / "LabelHand",
}

# split name -> (csv file name, image dir key, label dir key, expected rows, group)
SPLITS = {
    "weak_train": ("weak_train_S2IndexLabelWeak.csv", "weak_img", "weak_lbl", 4066, "weak"),
    "hand_train": ("flood_train_data.csv", "hand_img", "hand_lbl", 252, "hand"),
    "hand_valid": ("flood_valid_data.csv", "hand_img", "hand_lbl", 89, "hand"),
    "hand_test": ("flood_test_data.csv", "hand_img", "hand_lbl", 90, "hand"),
    "bolivia": ("flood_bolivia_data.csv", "hand_img", "hand_lbl", 15, "hand"),
}

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
SEED = 42
IGNORE_INDEX = 255          # label value used for "ignore" after loading
BANDS = ("VV", "VH")
CHIP_SIZE = 512
TRAIN_CROP = 256            # random crop size for training batches (eval uses full chips)


def out_dir(smoke: bool) -> Path:
    """Output folder. Smoke-test outputs never mix with real outputs."""
    d = RUNS / ("smoke" if smoke else "main")
    d.mkdir(parents=True, exist_ok=True)
    return d


def set_seed(seed: int = SEED) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)