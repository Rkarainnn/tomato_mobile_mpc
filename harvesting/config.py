from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class HarvestConfig:

    results_dir: Path = Path(
        "results/general_harvest"
    )

    scan_views: int = 13

    # Geometry
    hard_margin: float = 0.020
    self_margin: float = 0.003
    local_radius: float = 0.150
    fine_voxel: float = 0.005
    geometry_padding: float = 0.008
    payload_padding: float = 0.003

    # Soft obstacles
    max_leaf_overlap: float = 0.030
    max_leaf_force: float = 0.8

    # Approach
    target_gap: float = 0.002
    position_tolerance: float = 0.003
    direction_tolerance_deg: float = 5.0

    # RRT-Connect
    rrt_step: float = 0.20
    rrt_iterations: int = 3000
    rrt_time_limit: float = 180.0
    random_seed: int = 42

    # Extraction
    extraction_step_deg: float = 0.5
    extraction_substeps: int = 32
    extraction_max_steps: int = 240

    # NMPC
    dt: float = 0.1
    horizon: int = 5
    velocity_limit: float = 0.35
    acceleration_limit: float = 0.70
    stop_velocity: float = 0.01

    # Validation
    validation_step_deg: float = 0.25

    # Basket V2
    basket_width: float = 0.25
    basket_length: float = 0.25
    basket_height: float = 0.12
    basket_wall: float = 0.005

    # Release
    release_step: float = 0.001
    release_bottom_gap: float = 0.001

    @property
    def extraction_step(self):
        return np.deg2rad(
            self.extraction_step_deg
        )

    @property
    def validation_step(self):
        return np.deg2rad(
            self.validation_step_deg
        )


CONFIG = HarvestConfig()
