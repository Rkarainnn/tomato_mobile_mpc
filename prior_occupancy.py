
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import distance_transform_edt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT = Path("results/active_scan_v2")

NUM_SCANS = 13

PRIOR_MIN = np.array([
    -0.85, -0.70, 0.0
])

PRIOR_MAX = np.array([
    0.40, 0.70, 1.20
])

# Conservative margins

BOUNDARY_MARGIN = 0.010
OBSTACLE_MARGIN = 0.020
GROUND_MARGIN = 0.020

# Original occupancy states

UNKNOWN = 0
FREE = 1
SOFT = 2
TOMATO = 3
UNCLASSIFIED = 4
RIGID = 5
GROUND = 6

# New state:
# Candidate prior free space, not verified free.

PRIOR_CANDIDATE = 7

STATE_NAMES = {
    UNKNOWN: "Unknown",
    FREE: "Observed Free",
    SOFT: "Soft",
    TOMATO: "Tomato",
    UNCLASSIFIED: "Unclassified",
    RIGID: "Rigid",
    GROUND: "Ground / Planter",
    PRIOR_CANDIDATE: "Prior Candidate"
}

STATE_COLORS = [
    "#d8dce1",
    "#8dbde2",
    "#559b48",
    "#d43d32",
    "#c6a34b",
    "#626e79",
    "#80674d",
    "#426fa8"
]


# =====================================================
# 2. FIND LATEST OCCUPANCY MAP
# =====================================================

def find_latest_map():

    folders = [
        path
        for path in ROOT.glob("scan_*")
        if (
            path
            / "occupancy_13_views_10mm"
            / "occupancy_map.npz"
        ).is_file()
    ]

    if not folders:

        raise FileNotFoundError(
            "No 13-view occupancy map found."
        )

    folder = max(
        folders,
        key=lambda p: p.name
    )

    return (
        folder
        / "occupancy_13_views_10mm"
        / "occupancy_map.npz"
    )


# =====================================================
# 3. LOAD ORIGINAL MAP
# =====================================================

def load_map(path):

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        states = np.asarray(
            data["states"],
            dtype=np.uint8
        ).copy()

        origin = np.asarray(
            data["origin"],
            dtype=float
        )

        upper = np.asarray(
            data["upper"],
            dtype=float
        )

        resolution = float(
            data["resolution"].item()
        )

        free_votes = np.asarray(
            data["free_votes"]
        ).copy()

        frame = str(
            data["coordinate_frame"].item()
        )

    if frame != "robot_base":

        raise ValueError(
            "Coordinate frame mismatch."
        )

    if states.ndim != 3:

        raise ValueError(
            "Expected a 3D occupancy grid."
        )

    if np.any(states > GROUND):

        raise ValueError(
            "Invalid original occupancy states."
        )

    expected_upper = (
        origin
        + np.asarray(states.shape)
        * resolution
    )

    if not np.allclose(
        upper,
        expected_upper
    ):

        raise ValueError(
            "Occupancy map bounds mismatch."
        )

    if free_votes.shape != states.shape:

        raise ValueError(
            "Free-vote grid shape mismatch."
        )

    return (
        states,
        origin,
        upper,
        resolution,
        free_votes
    )


# =====================================================
# 4. GENERATE PRIOR WORKSPACE MASK
# =====================================================

def create_prior_mask(
    shape,
    origin,
    resolution
):

    half = resolution / 2.0

    lower = (
        PRIOR_MIN
        + BOUNDARY_MARGIN
    )

    upper = (
        PRIOR_MAX
        - BOUNDARY_MARGIN
    )

    lower[2] = max(
        lower[2],
        GROUND_MARGIN
    )

    axes = [

        origin[i]
        + (
            np.arange(shape[i])
            + 0.5
        ) * resolution

        for i in range(3)
    ]

    x, y, z = axes

    mask_x = (
        (x - half >= lower[0] - 1e-9)
        & (x + half <= upper[0] + 1e-9)
    )

    mask_y = (
        (y - half >= lower[1] - 1e-9)
        & (y + half <= upper[1] + 1e-9)
    )

    mask_z = (
        (z - half >= lower[2] - 1e-9)
        & (z + half <= upper[2] + 1e-9)
    )

    mask = (
        mask_x[:, None, None]
        & mask_y[None, :, None]
        & mask_z[None, None, :]
    )

    return mask


# =====================================================
# 5. INTEGRATE PRIOR CANDIDATE SPACE
# =====================================================

def integrate_prior(
    states,
    origin,
    resolution
):

    prior_mask = create_prior_mask(
        states.shape,
        origin,
        resolution
    )

    occupied = (
        states >= SOFT
    )

    conflicts = (
        prior_mask
        & occupied
    )

    conflict_count = int(
        np.count_nonzero(conflicts)
    )

    # Conservative distance to occupied voxels.
    # Distance transform measures center distance.

    if np.any(occupied):

        obstacle_distance = (
            distance_transform_edt(
                ~occupied,
                sampling=resolution
            )
        )

    else:

        obstacle_distance = np.full(
            states.shape,
            np.inf
        )

    voxel_radius = (
        np.sqrt(3)
        * resolution
        / 2.0
    )

    required_distance = (
        OBSTACLE_MARGIN
        + 2.0 * voxel_radius
    )

    near_obstacles = (
        obstacle_distance
        <= required_distance
    )

    # Never overwrite occupied cells.
    # Only unknown cells can become candidates.

    candidate_mask = (
        prior_mask
        & (states == UNKNOWN)
        & (~near_obstacles)
    )

    integrated = states.copy()

    integrated[candidate_mask] = (
        PRIOR_CANDIDATE
    )

    # Safety invariant

    if not np.array_equal(
        integrated[occupied],
        states[occupied]
    ):

        raise RuntimeError(
            "Occupied voxel was overwritten."
        )

    print("\n===== PRIOR WORKSPACE =====")

    print(
        "Prior minimum:",
        PRIOR_MIN
    )

    print(
        "Prior maximum:",
        PRIOR_MAX
    )

    print(
        "Prior workspace voxels:",
        np.count_nonzero(prior_mask)
    )

    print(
        "Observed occupied conflicts:",
        conflict_count
    )

    print(
        "Candidate prior voxels:",
        np.count_nonzero(candidate_mask)
    )

    if conflict_count > 0:

        print(
            "\nWARNING: Observed obstacles "
            "exist inside the prior workspace."
        )

    else:

        print(
            "\nNo observed occupied conflict."
        )

        print(
            "This does not prove that "
            "unobserved space is obstacle-free."
        )

    return (
        integrated,
        prior_mask,
        candidate_mask,
        conflicts,
        near_obstacles
    )


# =====================================================
# 6. CALCULATE STATISTICS
# =====================================================

def calculate_metrics(
    states,
    resolution
):

    total = states.size

    metrics = {}

    for state, name in STATE_NAMES.items():

        count = int(
            np.count_nonzero(
                states == state
            )
        )

        metrics[name] = {

            "voxels": count,

            "percentage": (
                count / total * 100.0
            ),

            "volume_m3": (
                count * resolution**3
            )
        }

    return metrics


def print_comparison(
    before,
    after
):

    print("\n===== BEFORE / AFTER =====")

    print(
        f"{'State':22s}"
        f"{'Before':>12s}"
        f"{'After':>12s}"
    )

    for name in before:

        b = before[name]["percentage"]
        a = after[name]["percentage"]

        print(
            f"{name:22s}"
            f"{b:11.2f}%"
            f"{a:11.2f}%"
        )


# =====================================================
# 7. PLOT UTILITIES
# =====================================================

def get_colormap():

    cmap = ListedColormap(
        STATE_COLORS
    )

    norm = BoundaryNorm(
        np.arange(-0.5, 8.5, 1),
        cmap.N
    )

    return cmap, norm


def get_legend():

    return [

        Patch(
            facecolor=STATE_COLORS[state],
            label=name
        )

        for state, name
        in STATE_NAMES.items()
    ]


def slice_index(
    value,
    origin,
    resolution,
    size
):

    index = int(
        np.floor(
            (value-origin)
            / resolution
            + 1e-9
        )
    )

    return int(
        np.clip(index, 0, size-1)
    )


# =====================================================
# 8. BEFORE / AFTER SLICES
# =====================================================

def plot_comparison(
    original,
    integrated,
    origin,
    upper,
    resolution,
    output
):

    cmap, norm = get_colormap()

    fig, axes = plt.subplots(
        2, 3,

        figsize=(18, 10)
    )

    heights = [
        0.46,
        0.72,
        0.95
    ]

    maps = [
        original,
        integrated
    ]

    row_names = [
        "Original",
        "With Prior Candidates"
    ]

    for row in range(2):

        for col, z in enumerate(heights):

            ax = axes[row, col]

            iz = slice_index(
                z,
                origin[2],
                resolution,
                original.shape[2]
            )

            image = maps[row][
                :, :, iz
            ].T

            ax.imshow(
                image,

                origin="lower",

                cmap=cmap,

                norm=norm,

                interpolation="nearest",

                extent=[
                    origin[0],
                    upper[0],
                    origin[1],
                    upper[1]
                ]
            )

            ax.axvline(
                PRIOR_MAX[0],

                color="#234d83",

                linestyle="--",

                linewidth=1.2
            )

            ax.set_title(
                f"{row_names[row]} "
                f"| Z = {z:.2f} m"
            )

            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")

            ax.set_aspect("equal")

    fig.suptitle(
        "NTU LCL | Prior-aware Occupancy Mapping",

        fontsize=17
    )

    fig.legend(
        handles=get_legend(),

        loc="lower center",

        ncol=4,

        fontsize=9
    )

    fig.tight_layout(
        rect=[0, 0.09, 1, 0.94]
    )

    fig.savefig(
        output / "prior_comparison.png",

        dpi=220,

        bbox_inches="tight"
    )

    return fig


# =====================================================
# 9. VERTICAL SLICES
# =====================================================

def plot_vertical(
    integrated,
    origin,
    upper,
    resolution,
    output
):

    cmap, norm = get_colormap()

    fig, axes = plt.subplots(
        1, 3,

        figsize=(17, 6)
    )

    for ax, y in zip(
        axes,
        [-0.20, 0.0, 0.20]
    ):

        iy = slice_index(
            y,
            origin[1],
            resolution,
            integrated.shape[1]
        )

        ax.imshow(
            integrated[:, iy, :].T,

            origin="lower",

            cmap=cmap,

            norm=norm,

            interpolation="nearest",

            extent=[
                origin[0],
                upper[0],
                origin[2],
                upper[2]
            ]
        )

        ax.axvline(
            PRIOR_MAX[0],

            color="#234d83",

            linestyle="--",

            linewidth=1.2
        )

        ax.set_title(
            f"X-Z slice | Y = {y:.2f} m"
        )

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")

        ax.set_aspect("equal")

    fig.suptitle(
        "NTU LCL | Prior Workspace and Unknown Space",

        fontsize=16
    )

    fig.legend(
        handles=get_legend(),

        loc="lower center",

        ncol=4,

        fontsize=9
    )

    fig.tight_layout(
        rect=[0, 0.13, 1, 0.92]
    )

    fig.savefig(
        output / "prior_vertical_slices.png",

        dpi=220,

        bbox_inches="tight"
    )

    return fig


# =====================================================
# 10. THREE-DIMENSIONAL VISUALIZATION
# =====================================================

def draw_prior_boundary(ax):

    a = PRIOR_MIN
    b = PRIOR_MAX

    vertices = np.array([
        [a[0], a[1], a[2]],
        [b[0], a[1], a[2]],
        [b[0], b[1], a[2]],
        [a[0], b[1], a[2]],
        [a[0], a[1], b[2]],
        [b[0], a[1], b[2]],
        [b[0], b[1], b[2]],
        [a[0], b[1], b[2]]
    ])

    edges = [
        (0,1), (1,2),
        (2,3), (3,0),

        (4,5), (5,6),
        (6,7), (7,4),

        (0,4), (1,5),
        (2,6), (3,7)
    ]

    for i, j in edges:

        pts = vertices[[i, j]]

        ax.plot(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],

            color="#426fa8",

            linestyle="--",

            linewidth=1.2
        )


def plot_3d(
    original,
    integrated,
    origin,
    upper,
    resolution,
    output
):

    fig = plt.figure(
        figsize=(17, 8)
    )

    rng = np.random.default_rng(21)

    for n, states in enumerate(
        [original, integrated]
    ):

        ax = fig.add_subplot(
            1, 2,
            n+1,

            projection="3d"
        )

        for state in [
            PRIOR_CANDIDATE,
            FREE,
            SOFT,
            TOMATO,
            UNCLASSIFIED,
            RIGID,
            GROUND
        ]:

            indices = np.flatnonzero(
                states.ravel() == state
            )

            if len(indices) == 0:

                continue

            limit = (
                12000
                if state in [
                    FREE,
                    PRIOR_CANDIDATE
                ]
                else 25000
            )

            if len(indices) > limit:

                indices = rng.choice(
                    indices,
                    limit,
                    replace=False
                )

            ijk = np.column_stack(
                np.unravel_index(
                    indices,
                    states.shape
                )
            )

            points = (
                origin
                + (ijk+0.5)
                * resolution
            )

            alpha = (

                0.025
                if state == PRIOR_CANDIDATE

                else 0.07
                if state == FREE

                else 0.75
            )

            ax.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],

                color=STATE_COLORS[state],

                marker="s",

                s=2,

                alpha=alpha,

                depthshade=False
            )

        draw_prior_boundary(ax)

        ax.set_xlim(
            origin[0],
            upper[0]
        )

        ax.set_ylim(
            origin[1],
            upper[1]
        )

        ax.set_zlim(
            origin[2],
            upper[2]
        )

        ax.set_box_aspect(
            upper-origin
        )

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

        ax.view_init(
            elev=18,
            azim=145
        )

        ax.set_title(

            "A. Original Occupancy"

            if n == 0

            else "B. With Prior Candidates"
        )

    fig.suptitle(
        "NTU LCL | Prior-aware 3D Environment",

        fontsize=17
    )

    fig.legend(
        handles=get_legend(),

        loc="lower center",

        ncol=4,

        fontsize=9
    )

    fig.tight_layout(
        rect=[0, 0.10, 1, 0.94]
    )

    fig.savefig(
        output / "prior_occupancy_3d.png",

        dpi=220,

        bbox_inches="tight"
    )

    return fig


# =====================================================
# 11. STATISTICS FIGURE
# =====================================================

def plot_statistics(
    before,
    after,
    output
):

    names = list(
        before.keys()
    )

    b = [
        before[name]["percentage"]
        for name in names
    ]

    a = [
        after[name]["percentage"]
        for name in names
    ]

    y = np.arange(
        len(names)
    )

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    bars1 = ax.barh(
        y-0.18,
        b,
        height=0.32,
        color="#aab0b7",
        label="Original"
    )

    bars2 = ax.barh(
        y+0.18,
        a,
        height=0.32,
        color="#426fa8",
        label="With Prior Candidates"
    )

    ax.bar_label(
        bars1,

        fmt="%.2f%%",

        padding=3,

        fontsize=9
    )

    ax.bar_label(
        bars2,

        fmt="%.2f%%",

        padding=3,

        fontsize=9
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        names
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 110)

    ax.set_xlabel(
        "Percentage of complete map (%)"
    )

    ax.set_title(
        "NTU LCL | Occupancy Distribution "
        "Before and After Prior Integration"
    )

    ax.legend()

    ax.grid(
        axis="x",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        output / "prior_statistics.png",

        dpi=220,

        bbox_inches="tight"
    )

    return fig


# =====================================================
# 12. SAVE INTEGRATED DATA
# =====================================================

def save_results(
    output,
    source,
    original,
    integrated,
    origin,
    upper,
    resolution,
    free_votes,
    prior_mask,
    candidate_mask,
    conflicts,
    before,
    after
):

    # Only sensor-observed free space is
    # authorized by the occupancy evidence.
    # Prior candidates are not included.

    confirmed_free = (
        original == FREE
    )

    np.savez_compressed(

        output / "prior_occupancy_map.npz",

        states=integrated,

        original_states=original,

        free_votes=free_votes,

        confirmed_free_mask=confirmed_free,

        prior_workspace_mask=prior_mask,

        prior_candidate_mask=candidate_mask,

        observed_conflict_mask=conflicts,

        origin=origin,

        upper=upper,

        resolution=resolution,

        coordinate_frame="robot_base"
    )

    metadata = {

        "coordinate_frame": "robot_base",

        "source_map": str(
            source.resolve()
        ),

        "num_scans": NUM_SCANS,

        "resolution_m": resolution,

        "shape": [
            int(v)
            for v in integrated.shape
        ],

        "prior_min_m":
            PRIOR_MIN.tolist(),

        "prior_max_m":
            PRIOR_MAX.tolist(),

        "boundary_margin_m":
            BOUNDARY_MARGIN,

        "ground_margin_m":
            GROUND_MARGIN,

        "obstacle_margin_m":
            OBSTACLE_MARGIN,

        "prior_workspace_verified": False,

        "prior_is_confirmed_free": False,

        "motion_safety_validated": False,

        "observed_conflicts": int(
            np.count_nonzero(conflicts)
        ),

        "prior_candidate_voxels": int(
            np.count_nonzero(candidate_mask)
        ),

        "occupied_preserved": True,

        "outside_map_state": "Unknown",

        "state_codes": {
            str(k): v
            for k, v
            in STATE_NAMES.items()
        },

        "before": before,

        "after": after
    }

    with open(
        output / "prior_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
            allow_nan=False
        )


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
        "--plot",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.plot:

        plt.switch_backend("Agg")

    source = (

        Path(args.source)

        if args.source

        else find_latest_map()
    )

    output = (
        source.parent.parent
        / "prior_occupancy_13_views_10mm"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        original,
        origin,
        upper,
        resolution,
        free_votes

    ) = load_map(source)

    print(
        "\n===== ORIGINAL MAP ====="
    )

    print(
        "Source:",
        source.resolve()
    )

    print(
        "Resolution:",
        resolution,
        "m"
    )

    print(
        "Shape:",
        original.shape
    )

    print(
        "Total voxels:",
        original.size
    )

    (
        integrated,
        prior_mask,
        candidate_mask,
        conflicts,
        near_obstacles

    ) = integrate_prior(
        original,
        origin,
        resolution
    )

    before = calculate_metrics(
        original,
        resolution
    )

    after = calculate_metrics(
        integrated,
        resolution
    )

    print_comparison(
        before,
        after
    )

    save_results(
        output,
        source,
        original,
        integrated,
        origin,
        upper,
        resolution,
        free_votes,
        prior_mask,
        candidate_mask,
        conflicts,
        before,
        after
    )

    figures = [

        plot_comparison(
            original,
            integrated,
            origin,
            upper,
            resolution,
            output
        ),

        plot_vertical(
            integrated,
            origin,
            upper,
            resolution,
            output
        ),

        plot_3d(
            original,
            integrated,
            origin,
            upper,
            resolution,
            output
        ),

        plot_statistics(
            before,
            after,
            output
        )
    ]

    print(
        "\n===== EXPORT COMPLETE ====="
    )

    print(
        "Results:",
        output.resolve()
    )

    print(
        "Original occupied voxels preserved."
    )

    print(
        "Prior candidates are not yet "
        "verified free space."
    )

    if args.plot:

        plt.show()

    for fig in figures:

        plt.close(fig)


if __name__ == "__main__":

    main()
