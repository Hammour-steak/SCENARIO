"""Default paths and video size shared by the scripts."""

import os
from pathlib import Path

VIDEO_WIDTH = 832
VIDEO_HEIGHT = 480
VIDEO_FRAMES = 97

WAN_REPO = Path(os.environ.get("SCENARIO_WAN_REPO", "external/Wan2.2"))
WAN_CHECKPOINT = Path(os.environ.get("SCENARIO_WAN_CHECKPOINT", "checkpoints/Wan2.2-TI2V-5B"))

TRAINING_COLLECTION = Path("cache/training_collection.json")
ENVIRONMENT_CACHE = Path("cache/environment/manifest.json")
TRAINING_OUTPUT = Path("outputs/training/scenario")
