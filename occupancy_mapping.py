
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import minimum_filter
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT = Path("results/active_scan_v2")

NUM_SCANS = 13
VOXEL_SIZE = 0.010

MAP_MIN = np.array([
    -0.85, -0.70, 0.0
])

MAP_MAX = np.array([
    1.15, 0.70, 1.25
])

DEPTH_MARGIN = 0.005

MIN_FREE_VIEWS = 2

CHUNK_SIZE = 150000

# Occupancy states

UNKNOWN = 0
FREE = 1
SOFT = 2
TOMATO = 3
UNCLASSIFIED = 4
RIGID = 5
GROUND = 6

STATE_NAMES = {
    UNKNOWN: "Unknown",
    FREE: "Free",
    SOFT: "Soft",
    TOMATO: "Tomato",
    UNCLASSIFIED: "Unclassified",
    RIGID: "Rigid",
    GROUND: "Ground / Planter"
}

STATE_COLORS = [
    "#d8dce1",
    "#8dbde2",
    "#559b48",
    "#d43d32",
    "#c6a34b",
    "#626e79",
    "#80674d"
]

SEMANTIC_TO_STATE = {
    0: UNCLASSIFIED,
    1: TOMATO,
    2: SOFT,
    3: RIGID,
    4: GROUND
}


# =====================================================
# 2. FIND SOURCE EXPERIMENT
# =====================================================

def find_latest_scan(num_scans):

    folders = [
        folder
        for folder in ROOT.glob("scan_*")
        if all(
            (folder / f"S{i}" / "scan.npz").is_file()
            for i in range(num_scans)
        )
    ]

    if not folders:

        raise FileNotFoundError(
            "No complete RGB-D experiment found."
        )

    return max(
        folders,
        key=lambda p: p.name
    )


# =====================================================
# 3. OCCUPANCY GRID
# =====================================================

class OccupancyGrid:

    def __init__(
        self,
        lower,
        upper,
        resolution
    ):

        self.lower = np.asarray(
            lower,
            dtype=float
        )

        self.resolution = resolution

        self.shape = tuple(
            np.ceil(
                (upper - lower)
                / resolution
                - 1e-9
            ).astype(int)
        )

        self.upper = (
            self.lower
            + np.asarray(self.shape)
            * resolution
        )

        self.total = int(
            np.prod(self.shape)
        )

        self.states = np.zeros(
            self.shape,
            dtype=np.uint8
        )

        self.free_votes = np.zeros(
            self.shape,
            dtype=np.uint8
        )

    def world_to_index(self, points):

        return np.floor(
            (points - self.lower)
            / self.resolution
        ).astype(np.int64)

    def valid_indices(self, indices):

        return (
            np.all(indices >= 0, axis=1)
            & np.all(
                indices < np.asarray(self.shape),
                axis=1
            )
        )

    def flat_to_world(self, flat):

        indices = np.column_stack(
            np.unravel_index(
                flat,
                self.shape
            )
        )

        return (
            self.lower
            + (indices + 0.5)
            * self.resolution
        )

    def mark_occupied(
        self,
        points,
        labels
    ):

        valid = np.isfinite(
            points
        ).all(axis=1)

        points = points[valid]
        labels = labels[valid]

        for semantic, state in (
            SEMANTIC_TO_STATE.items()
        ):

            pts = points[
                labels == semantic
            ]

            if len(pts) == 0:
                continue

            indices = (
                self.world_to_index(pts)
            )

            indices = indices[
                self.valid_indices(indices)
            ]

            if len(indices) == 0:
                continue

            # Occupied evidence has priority
            # over free-space evidence.

            np.maximum.at(
                self.states,
                tuple(indices.T),
                state
            )

    def finalize(self, min_free_views):

        free_mask = (
            (self.states == UNKNOWN)
            & (
                self.free_votes
                >= min_free_views
            )
        )

        self.states[free_mask] = FREE

    def query(self, points):

        points = np.atleast_2d(
            np.asarray(points, dtype=float)
        )

        result = np.full(
            len(points),
            UNKNOWN,
            dtype=np.uint8
        )

        finite = np.isfinite(
            points
        ).all(axis=1)

        valid_rows = np.flatnonzero(
            finite
        )

        indices = self.world_to_index(
            points[finite]
        )

        valid = self.valid_indices(
            indices
        )

        result[
            valid_rows[valid]
        ] = self.states[
            tuple(indices[valid].T)
        ]

        return result


# =====================================================
# 4. LOAD RGB-D OBSERVATION
# =====================================================

def load_observation(path):

    required = [
        "points",
        "labels",
        "depth_m",
        "depth_buffer",
        "semantic_image",
        "camera_position",
        "view_matrix",
        "projection_matrix"
    ]

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        missing = [
            key
            for key in required
            if key not in data
        ]

        if missing:

            raise KeyError(
                f"{path}: missing {missing}"
            )

        frame = {
            key: np.asarray(data[key])
            for key in required
        }

    frame["points"] = (
        frame["points"].reshape(-1, 3)
    )

    frame["labels"] = (
        frame["labels"].reshape(-1)
    )

    frame["view_matrix"] = (
        frame["view_matrix"].reshape(4, 4)
    )

    frame["projection_matrix"] = (
        frame["projection_matrix"].reshape(4, 4)
    )

    depth = frame["depth_m"]

    if depth.ndim != 2:

        raise ValueError(
            "Expected a 2D depth image."
        )

    for key in [
        "depth_buffer",
        "semantic_image"
    ]:

        if frame[key].shape != depth.shape:

            raise ValueError(
                f"Image shape mismatch: {key}"
            )

    return frame


# =====================================================
# 5. CONSERVATIVE DEPTH IMAGE
# =====================================================

def build_depth_pyramid(frame):

    depth = frame[
        "depth_m"
    ].astype(np.float32)

    depth_buffer = frame[
        "depth_buffer"
    ]

    semantic = frame[
        "semantic_image"
    ]

    valid = (
        np.isfinite(depth)
        & (depth > 0)
        & (depth_buffer >= 0)
        & (depth_buffer < 0.999999)
        & (semantic != 255)
        & (semantic != 5)
    )

    # Invalid depth, robot and background
    # do not provide free-space evidence.

    conservative_depth = np.where(
        valid,
        depth,
        0.0
    )

    # Minimum depth over a pixel neighborhood.
    # This helps prevent a voxel from being
    # marked free when its projected footprint
    # overlaps a closer observed obstacle.

    pyramid = {}

    for radius in [
        1, 2, 4, 8, 16, 32, 64
    ]:

        pyramid[radius] = minimum_filter(
            conservative_depth,

            size=2 * radius + 1,

            mode="constant",

            cval=0.0
        )

    return pyramid


# =====================================================
# 6. FREE-SPACE DEPTH PROJECTION
# =====================================================

def integrate_free_space(
    grid,
    frame,
    min_free_views
):

    depth = frame["depth_m"]

    height, width = depth.shape

    V = frame["view_matrix"]
    P = frame["projection_matrix"]

    pyramid = build_depth_pyramid(
        frame
    )

    # OpenGL camera coordinates:
    # positive viewing depth = -camera_z

    fx = abs(P[0, 0]) * width / 2.0
    fy = abs(P[1, 1]) * height / 2.0

    # Bounding sphere radius of one voxel.

    radius = (
        np.sqrt(3)
        * grid.resolution
        / 2.0
    )

    states = grid.states.ravel()

    votes = grid.free_votes.ravel()

    new_votes = 0

    for start in range(
        0,
        grid.total,
        CHUNK_SIZE
    ):

        stop = min(
            start + CHUNK_SIZE,
            grid.total
        )

        flat = np.arange(
            start,
            stop,
            dtype=np.int64
        )

        active = (
            (states[flat] == UNKNOWN)
            & (votes[flat] < min_free_views)
        )

        flat = flat[active]

        if len(flat) == 0:
            continue

        world = grid.flat_to_world(
            flat
        )

        camera = (
            world @ V[:3, :3].T
            + V[:3, 3]
        )

        depth_z = -camera[:, 2]

        valid = depth_z > (
            radius + 0.05
        )

        camera = camera[valid]
        depth_z = depth_z[valid]
        flat = flat[valid]

        if len(flat) == 0:
            continue

        homogeneous = np.column_stack([
            camera,
            np.ones(len(camera))
        ])

        clip = homogeneous @ P.T

        ndc = (
            clip[:, :3]
            / clip[:, 3, None]
        )

        u = (
            (ndc[:, 0] + 1.0)
            * width / 2.0
            - 0.5
        )

        v = (
            (1.0 - ndc[:, 1])
            * height / 2.0
            - 0.5
        )

        # Conservative projected footprint
        # based on the voxel bounding sphere.

        footprint_x = (
            fx * radius
            * (
                1.0
                + np.abs(camera[:, 0])
                / depth_z
            )
            / (depth_z - radius)
        )

        footprint_y = (
            fy * radius
            * (
                1.0
                + np.abs(camera[:, 1])
                / depth_z
            )
            / (depth_z - radius)
        )

        footprint = np.ceil(
            np.maximum(
                footprint_x,
                footprint_y
            ) + 1.0
        ).astype(int)

        inside = (
            (u >= footprint)
            & (
                u < width - footprint
            )
            & (v >= footprint)
            & (
                v < height - footprint
            )
            & (ndc[:, 2] >= -1.0)
            & (ndc[:, 2] <= 1.0)
        )

        flat = flat[inside]

        if len(flat) == 0:
            continue

        u = np.rint(
            u[inside]
        ).astype(int)

        v = np.rint(
            v[inside]
        ).astype(int)

        footprint = footprint[inside]

        depth_z = depth_z[inside]

        # Far side of the voxel must still
        # lie before the closest observed
        # surface in its pixel neighborhood.

        far_depth = (
            depth_z
            + radius
            + DEPTH_MARGIN
        )

        previous_radius = 0

        for pixel_radius, minimum_depth in (
            pyramid.items()
        ):

            group = (
                (footprint > previous_radius)
                & (footprint <= pixel_radius)
            )

            previous_radius = pixel_radius

            if not np.any(group):
                continue

            measured = minimum_depth[
                v[group],
                u[group]
            ]

            free = (
                measured > far_depth[group]
            )

            accepted = flat[group][free]

            votes[accepted] += 1

            new_votes += len(accepted)

    return new_votes


# =====================================================
# 7. STATISTICS
# =====================================================

def calculate_metrics(grid):

    metrics = {}

    for state, name in (
        STATE_NAMES.items()
    ):

        count = int(
            np.count_nonzero(
                grid.states == state
            )
        )

        metrics[name] = {
            "voxels": count,

            "percentage": (
                count
                / grid.total
                * 100.0
            ),

            "volume_m3": (
                count
                * grid.resolution**3
            )
        }

    return metrics


# =====================================================
# 8. VISUALIZATION
# =====================================================

def state_legend():

    return [
        Patch(
            facecolor=STATE_COLORS[state],
            label=name
        )
        for state, name in STATE_NAMES.items()
    ]


def plot_slices(
    grid,
    output
):

    cmap = ListedColormap(
        STATE_COLORS
    )

    norm = BoundaryNorm(
        np.arange(-0.5, 7.5, 1),
        cmap.N
    )

    fig, axes = plt.subplots(
        2, 3,

        figsize=(17, 10),

        layout="constrained"
    )

    # Horizontal X-Y slices

    heights = [
        0.46,
        0.72,
        0.95
    ]

    for ax, z in zip(
        axes[0],
        heights
    ):

        iz = int(
            np.floor(
                (z-grid.lower[2])
                / grid.resolution
            )
        )

        ax.imshow(
            grid.states[:, :, iz].T,

            origin="lower",

            interpolation="nearest",

            cmap=cmap,
            norm=norm,

            extent=[
                grid.lower[0],
                grid.upper[0],
                grid.lower[1],
                grid.upper[1]
            ]
        )

        ax.set_title(
            f"X-Y slice | Z = {z:.2f} m"
        )

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")

        ax.set_aspect("equal")

    # Vertical X-Z slices

    y_positions = [
        -0.20,
        0.0,
        0.20
    ]

    for ax, y in zip(
        axes[1],
        y_positions
    ):

        iy = int(
            np.floor(
                (y-grid.lower[1])
                / grid.resolution
            )
        )

        ax.imshow(
            grid.states[:, iy, :].T,

            origin="lower",

            interpolation="nearest",

            cmap=cmap,
            norm=norm,

            extent=[
                grid.lower[0],
                grid.upper[0],
                grid.lower[2],
                grid.upper[2]
            ]
        )

        ax.set_title(
            f"X-Z slice | Y = {y:.2f} m"
        )

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")

        ax.set_aspect("equal")

    fig.legend(
        handles=state_legend(),

        loc="outside lower center",

        ncol=7,

        fontsize=9
    )

    fig.suptitle(
        "NTU LCL | Semantic Occupancy Slices",

        fontsize=17
    )

    fig.savefig(
        output / "occupancy_slices.png",

        dpi=200
    )

    return fig


# =====================================================
# 9. THREE-DIMENSIONAL OCCUPANCY MAP
# =====================================================

def plot_3d(
    grid,
    output
):

    fig = plt.figure(
        figsize=(17, 8),

        layout="constrained"
    )

    rng = np.random.default_rng(21)

    flat_states = grid.states.ravel()

    for subplot in [1, 2]:

        ax = fig.add_subplot(
            1, 2,
            subplot,

            projection="3d"
        )

        if subplot == 1:

            shown_states = [
                SOFT,
                TOMATO,
                UNCLASSIFIED,
                RIGID,
                GROUND
            ]

            title = (
                "A. Occupied Semantic Voxels"
            )

        else:

            shown_states = [
                FREE,
                SOFT,
                TOMATO,
                UNCLASSIFIED,
                RIGID
            ]

            title = (
                "B. Observed Free and Occupied Space"
            )

        for state in shown_states:

            indices = np.flatnonzero(
                flat_states == state
            )

            if len(indices) == 0:
                continue

            limit = (
                12000
                if state == FREE
                else 25000
            )

            if len(indices) > limit:

                indices = rng.choice(
                    indices,
                    limit,
                    replace=False
                )

            pts = grid.flat_to_world(
                indices
            )

            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],

                c=STATE_COLORS[state],

                marker="s",

                s=2,

                alpha=(
                    0.08
                    if state == FREE
                    else 0.70
                ),

                depthshade=False,

                label=STATE_NAMES[state]
            )

        ax.set_title(title)

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

        ax.set_xlim(
            grid.lower[0],
            grid.upper[0]
        )

        ax.set_ylim(
            grid.lower[1],
            grid.upper[1]
        )

        ax.set_zlim(
            grid.lower[2],
            grid.upper[2]
        )

        ax.set_box_aspect(
            grid.upper - grid.lower
        )

        ax.view_init(
            elev=18,
            azim=145
        )

        ax.legend(
            fontsize=8
        )

    fig.suptitle(
        "NTU LCL | 3D Semantic Occupancy Map",

        fontsize=17
    )

    fig.savefig(
        output / "occupancy_3d.png",

        dpi=200
    )

    return fig


# =====================================================
# 10. OCCUPANCY STATISTICS FIGURE
# =====================================================

def plot_statistics(
    metrics,
    output
):

    names = list(
        metrics.keys()
    )

    percentages = [
        metrics[name]["percentage"]
        for name in names
    ]

    counts = [
        metrics[name]["voxels"]
        for name in names
    ]

    fig, axes = plt.subplots(
        1, 2,

        figsize=(15, 6),

        layout="constrained"
    )

    bars = axes[0].barh(
        names,
        counts,

        color=STATE_COLORS
    )

    axes[0].bar_label(
        bars,

        fmt="%.0f",

        padding=3,

        fontsize=8
    )

    axes[0].set_title(
        "Voxel Count"
    )

    axes[0].set_xlabel(
        "Number of voxels"
    )

    bars = axes[1].barh(
        names,
        percentages,

        color=STATE_COLORS
    )

    axes[1].bar_label(
        bars,

        fmt="%.2f%%",

        padding=3,

        fontsize=8
    )

    axes[1].set_xlim(0, 112)

    axes[1].set_title(
        "Occupancy Distribution"
    )

    axes[1].set_xlabel(
        "Percentage of complete map (%)"
    )

    for ax in axes:

        ax.grid(
            axis="x",
            alpha=0.25
        )

        ax.set_axisbelow(True)

    fig.suptitle(
        "NTU LCL | Occupancy Map Statistics"
    )

    fig.savefig(
        output / "occupancy_statistics.png",

        dpi=200
    )

    return fig


# =====================================================
# 11. EXPORT MAP
# =====================================================

def save_results(
    grid,
    source,
    output,
    metrics,
    num_scans,
    min_free_views
):

    np.savez_compressed(
        output / "occupancy_map.npz",

        states=grid.states,

        free_votes=grid.free_votes,

        origin=grid.lower,

        upper=grid.upper,

        resolution=grid.resolution,

        coordinate_frame="robot_base"
    )

    result = {

        "coordinate_frame": "robot_base",

        "source_scan": str(
            source.resolve()
        ),

        "num_scans": num_scans,

        "resolution_m": grid.resolution,

        "map_min_m": grid.lower.tolist(),

        "map_max_m": grid.upper.tolist(),

        "shape": [int(v) for v in grid.shape],

        "total_voxels": grid.total,

        "depth_margin_m": DEPTH_MARGIN,

        "minimum_free_views": min_free_views,

        "state_codes": {
            str(k): v
            for k, v in STATE_NAMES.items()
        },

        "occupied_priority": True,

        "outside_map_state": "Unknown",

        "semantic_source":
            "PyBullet ideal object ID masks",

        "geometry_models_required": True,

        "motion_safety_validated": False,

        "metrics": metrics
    }

    with open(
        output / "occupancy_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=4
        )


# =====================================================
# 12. LOAD EXISTING OCCUPANCY MAP
# =====================================================

def load_saved_grid(path):

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        grid = OccupancyGrid(

            lower=data["origin"],

            upper=data["upper"],

            resolution=float(
                data["resolution"].item()
            )
        )

        grid.states = data["states"]

        grid.free_votes = data[
            "free_votes"
        ]

        grid.shape = grid.states.shape

        grid.total = grid.states.size

    return grid


# =====================================================
# 13. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        default=None
    )

    parser.add_argument(
        "--scans",
        type=int,
        default=NUM_SCANS
    )

    parser.add_argument(
        "--voxel",
        type=float,
        default=VOXEL_SIZE
    )

    parser.add_argument(
        "--min-free-views",
        type=int,
        default=MIN_FREE_VIEWS
    )

    parser.add_argument(
        "--plot",
        action="store_true"
    )

    args = parser.parse_args()

    if args.voxel < 0.005:

        parser.error(
            "Use at least 5 mm "
            "for this dense grid implementation."
        )

    if args.voxel > 0.05:

        parser.error(
            "Use voxel sizes no larger than 50 mm."
        )

    if not 1 <= args.scans <= 255:

        parser.error(
            "Invalid number of scans."
        )

    if not (
        1 <= args.min_free_views
        <= args.scans
    ):

        parser.error(
            "Invalid minimum free views."
        )

    if not args.plot:

        plt.switch_backend("Agg")

    source = (
        Path(args.source)
        if args.source
        else find_latest_scan(args.scans)
    )

    voxel_mm = args.voxel * 1000

    output = source / (
        f"occupancy_{args.scans}_views"
        f"_{voxel_mm:g}mm"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    grid = OccupancyGrid(
        MAP_MIN,
        MAP_MAX,
        args.voxel
    )

    start_time = perf_counter()

    print("\n===== OCCUPANCY GRID =====")

    print("Source:", source.resolve())
    print("Resolution (mm):", voxel_mm)
    print("Grid shape:", grid.shape)
    print("Total voxels:", grid.total)

    # -------------------------------------------------
    # Stage 1:
    # Integrate all occupied observations first.
    # -------------------------------------------------

    print("\n===== OCCUPIED INTEGRATION =====")

    for i in range(args.scans):

        path = (
            source / f"S{i}" / "scan.npz"
        )

        frame = load_observation(
            path
        )

        grid.mark_occupied(
            frame["points"],
            frame["labels"]
        )

        occupied = np.count_nonzero(
            grid.states >= SOFT
        )

        print(
            f"S{i:02d} | "
            f"Occupied voxels: {occupied:,}",

            flush=True
        )

    # -------------------------------------------------
    # Stage 2:
    # Integrate free-space evidence.
    # -------------------------------------------------

    print("\n===== FREE-SPACE INTEGRATION =====")

    for i in range(args.scans):

        path = (
            source / f"S{i}" / "scan.npz"
        )

        frame = load_observation(
            path
        )

        t0 = perf_counter()

        new_votes = integrate_free_space(
            grid,
            frame,
            args.min_free_views
        )

        confirmed = np.count_nonzero(
            (grid.states == UNKNOWN)
            & (
                grid.free_votes
                >= args.min_free_views
            )
        )

        print(
            f"S{i:02d} | "
            f"New free votes: {new_votes:,} | "
            f"Confirmed free: {confirmed:,} | "
            f"Time: {perf_counter()-t0:.2f} s",

            flush=True
        )

    grid.finalize(
        args.min_free_views
    )

    # -------------------------------------------------
    # Stage 3:
    # Export and visualize.
    # -------------------------------------------------

    metrics = calculate_metrics(
        grid
    )

    save_results(
        grid,
        source,
        output,
        metrics,
        args.scans,
        args.min_free_views
    )

    print("\n===== FINAL RESULTS =====")

    for name, data in metrics.items():

        print(
            f"{name:18s}: "
            f"{data['voxels']:10,d} | "
            f"{data['percentage']:7.3f}%"
        )

    print(
        "\nMapping time:",
        round(
            perf_counter() - start_time,
            3
        ),
        "s"
    )

    print(
        "Results:",
        output.resolve()
    )

    print(
        "\nUnknown does NOT mean free."
    )

    print(
        "Keep existing capsule and "
        "ellipsoid collision models."
    )

    print(
        "Motion safety is not yet validated."
    )

    figures = [

        plot_slices(
            grid,
            output
        ),

        plot_3d(
            grid,
            output
        ),

        plot_statistics(
            metrics,
            output
        )
    ]

    if args.plot:

        plt.show()

    for fig in figures:

        plt.close(fig)


if __name__ == "__main__":

    main()
