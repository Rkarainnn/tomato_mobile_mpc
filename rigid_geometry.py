
import argparse
import json
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree


# =====================================================
# 1. CONFIGURATION
# =====================================================

SCAN_ROOT = Path("results/active_scan_v2")

NUM_SCANS = 13
RIGID_CLASS = 3

RANDOM_SEED = 21

RANSAC_ITERATIONS = 1200
LINE_THRESHOLD = 0.007

MIN_INLIERS = 45
MIN_LENGTH = 0.040

MAX_SEGMENTS = 30
MAX_ROUNDS = 60

MAX_GAP = 0.035
MIN_SAMPLE_DISTANCE = 0.040

VOXEL_SIZE = 0.003

# Conservative geometry inflation.
# This is not the final MPC safety margin.
MODEL_MARGIN = 0.005
MIN_MODEL_RADIUS = 0.004

PLOT_ELEV = 18
PLOT_AZIM = 145


# =====================================================
# 2. LOAD SEMANTIC MAP
# =====================================================

def find_latest_map():

    files = list(
        SCAN_ROOT.glob(
            f"scan_*/tomato_model_{NUM_SCANS}_views/"
            "semantic_map.npz"
        )
    )

    if not files:

        raise FileNotFoundError(
            "No 13-view semantic map found. "
            "Run tomato_detection.py first."
        )

    return max(
        files,
        key=lambda path: path.parent.parent.name
    )


def load_semantic_map(path):

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        points = np.asarray(
            data["points"],
            dtype=float
        )

        labels = np.asarray(
            data["labels"]
        ).reshape(-1)

    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) != len(labels)
    ):

        raise ValueError(
            "Invalid semantic map dimensions."
        )

    valid = np.isfinite(
        points
    ).all(axis=1)

    points = points[valid]
    labels = labels[valid]

    rigid_points = points[
        labels == RIGID_CLASS
    ]

    print("\n===== SEMANTIC MAP =====")

    print("Source:", path.resolve())
    print("Total points:", len(points))
    print("Rigid points:", len(rigid_points))

    if len(rigid_points) < MIN_INLIERS:

        raise RuntimeError(
            "Not enough rigid structure points."
        )

    return points, labels, rigid_points


# =====================================================
# 3. POINT-TO-LINE DISTANCE
# =====================================================

def point_line_distance(
    points,
    origin,
    direction
):

    delta = points - origin

    projection = (
        delta @ direction
    )

    perpendicular = (
        delta
        - projection[:, None] * direction
    )

    distances = np.linalg.norm(
        perpendicular,
        axis=1
    )

    return distances, projection


# =====================================================
# 4. PCA LINE REFINEMENT
# =====================================================

def fit_pca_line(points):

    center = points.mean(axis=0)

    centered = points - center

    _, singular_values, vt = (
        np.linalg.svd(
            centered,
            full_matrices=False
        )
    )

    direction = vt[0]

    direction /= np.linalg.norm(
        direction
    )

    # Consistent direction sign
    dominant = np.argmax(
        np.abs(direction)
    )

    if direction[dominant] < 0:

        direction = -direction

    linearity = (
        1.0
        - singular_values[1]**2
        / max(
            singular_values[0]**2,
            1e-12
        )
    )

    return (
        center,
        direction,
        float(linearity)
    )


# =====================================================
# 5. RANSAC LINE DETECTION
# =====================================================

def ransac_line(points, rng):

    if len(points) < MIN_INLIERS:

        return None

    best_indices = None
    best_score = -np.inf

    # Batch evaluation for faster computation
    batch_size = 32

    for start in range(
        0,
        RANSAC_ITERATIONS,
        batch_size
    ):

        count = min(
            batch_size,
            RANSAC_ITERATIONS - start
        )

        pairs = rng.integers(
            0,
            len(points),
            size=(count, 2)
        )

        origins = points[
            pairs[:, 0]
        ]

        vectors = (
            points[pairs[:, 1]]
            - origins
        )

        lengths = np.linalg.norm(
            vectors,
            axis=1
        )

        valid = (
            lengths >= MIN_SAMPLE_DISTANCE
        )

        if not np.any(valid):

            continue

        origins = origins[valid]
        vectors = vectors[valid]
        lengths = lengths[valid]

        directions = (
            vectors / lengths[:, None]
        )

        # Shape: number of points x candidates x 3
        delta = (
            points[:, None, :]
            - origins[None, :, :]
        )

        projection = np.einsum(
            "nkd,kd->nk",
            delta,
            directions
        )

        distance_squared = (
            np.sum(delta**2, axis=2)
            - projection**2
        )

        distance_squared = np.maximum(
            distance_squared,
            0.0
        )

        inlier_mask = (
            distance_squared
            <= LINE_THRESHOLD**2
        )

        counts = np.sum(
            inlier_mask,
            axis=0
        )

        eligible = np.flatnonzero(
            counts >= MIN_INLIERS
        )

        for j in eligible:

            indices = np.flatnonzero(
                inlier_mask[:, j]
            )

            extent = np.ptp(
                projection[indices, j]
            )

            if extent < MIN_LENGTH:

                continue

            # Prefer more support and
            # lower transverse residual.

            mean_distance = np.sqrt(
                distance_squared[
                    indices, j
                ]
            ).mean()

            score = (
                len(indices)
                - 0.20
                * len(indices)
                * mean_distance
                / LINE_THRESHOLD
            )

            if score > best_score:

                best_score = score
                best_indices = indices

    if best_indices is None:

        return None

    # Refine candidate using PCA
    indices = best_indices

    for _ in range(3):

        origin, direction, _ = (
            fit_pca_line(points[indices])
        )

        distances, _ = (
            point_line_distance(
                points,
                origin,
                direction
            )
        )

        refined = np.flatnonzero(
            distances <= LINE_THRESHOLD
        )

        if len(refined) < MIN_INLIERS:

            break

        indices = refined

    origin, direction, linearity = (
        fit_pca_line(points[indices])
    )

    return {
        "origin": origin,
        "direction": direction,
        "indices": indices,
        "linearity": linearity
    }


# =====================================================
# 6. SPLIT DISCONNECTED LINE REGIONS
# =====================================================

def split_line_regions(points, model):

    indices = model["indices"]

    origin = model["origin"]
    direction = model["direction"]

    _, projection = point_line_distance(
        points[indices],
        origin,
        direction
    )

    order = np.argsort(projection)

    sorted_indices = indices[order]
    sorted_projection = projection[order]

    gaps = np.diff(sorted_projection)

    boundaries = np.flatnonzero(
        gaps > MAX_GAP
    ) + 1

    regions = np.split(
        sorted_indices,
        boundaries
    )

    accepted = []

    for region in regions:

        if len(region) < MIN_INLIERS:

            continue

        _, t = point_line_distance(
            points[region],
            origin,
            direction
        )

        if np.ptp(t) < MIN_LENGTH:

            continue

        accepted.append(region)

    return accepted


# =====================================================
# 7. FINITE SEGMENT DISTANCE
# =====================================================

def point_segment_distance(
    points,
    a,
    b
):

    direction = b - a

    length_squared = np.dot(
        direction,
        direction
    )

    if length_squared < 1e-12:

        return np.linalg.norm(
            points - a,
            axis=1
        )

    t = (
        (points - a) @ direction
    ) / length_squared

    t = np.clip(
        t,
        0.0,
        1.0
    )

    nearest = (
        a + t[:, None] * direction
    )

    return np.linalg.norm(
        points - nearest,
        axis=1
    )


# =====================================================
# 8. BUILD CAPSULE MODEL
# =====================================================

def build_segment(points, name):

    origin, direction, linearity = (
        fit_pca_line(points)
    )

    distances, projection = (
        point_line_distance(
            points,
            origin,
            direction
        )
    )

    t_min = float(
        projection.min()
    )

    t_max = float(
        projection.max()
    )

    endpoint_a = (
        origin + t_min * direction
    )

    endpoint_b = (
        origin + t_max * direction
    )

    length = float(
        np.linalg.norm(
            endpoint_b - endpoint_a
        )
    )

    # Observed radial spread, not
    # physical wire radius estimation.

    radial_p95 = float(
        np.percentile(
            distances,
            95
        )
    )

    radial_max = float(
        np.max(distances)
    )

    # Cover all assigned observed points.
    model_radius = max(
        MIN_MODEL_RADIUS,
        radial_max
        + VOXEL_SIZE * np.sqrt(3) / 2
        + MODEL_MARGIN
    )

    axis_rmse = float(
        np.sqrt(
            np.mean(distances**2)
        )
    )

    # Diagnostic direction label only
    # No direction is imposed on fitting.

    axis = int(
        np.argmax(
            np.abs(direction)
        )
    )

    axis_names = [
        "X-direction",
        "Y-direction",
        "Z-direction"
    ]

    if abs(direction[axis]) >= 0.95:

        orientation = axis_names[axis]

    else:

        orientation = "Oblique"

    quality = "PASS"

    if (
        linearity < 0.90
        or length < MIN_LENGTH
        or axis_rmse > LINE_THRESHOLD
    ):

        quality = "CHECK"

    return {
        "id": name,

        "type": "capsule",

        "endpoint_a": endpoint_a,
        "endpoint_b": endpoint_b,

        "direction": direction,
        "length": length,

        "radial_p95": radial_p95,
        "radial_max": radial_max,

        "collision_radius": model_radius,

        "axis_rmse": axis_rmse,

        "linearity": linearity,
        "orientation": orientation,

        "num_points": len(points),
        "quality": quality,

        "points": points
    }


# =====================================================
# 9. ITERATIVE SEGMENT EXTRACTION
# =====================================================

def extract_segments(rigid_points):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    remaining = rigid_points.copy()

    segments = []
    rejected = []

    total = len(rigid_points)

    print("\n===== RANSAC EXTRACTION =====")

    for iteration in range(MAX_ROUNDS):

        if len(segments) >= MAX_SEGMENTS:

            break

        if len(remaining) < MIN_INLIERS:

            break

        model = ransac_line(
            remaining,
            rng
        )

        if model is None:

            print(
                "No additional supported line."
            )

            break

        regions = split_line_regions(
            remaining,
            model
        )

        remove_mask = np.zeros(
            len(remaining),
            dtype=bool
        )

        accepted_this_round = 0

        for region in regions:

            if len(segments) >= MAX_SEGMENTS:

                break

            name = (
                f"R{len(segments)+1:02d}"
            )

            points = remaining[region]

            segment = build_segment(
                points,
                name
            )

            if segment["quality"] != "PASS":

                continue

            segments.append(segment)

            remove_mask[region] = True

            accepted_this_round += 1

            print(
                f"{name} | "
                f"{segment['orientation']:12s} | "
                f"length="
                f"{segment['length']*1000:7.1f} mm | "
                f"radius="
                f"{segment['collision_radius']*1000:5.1f} mm | "
                f"points="
                f"{segment['num_points']:5d}"
            )

        if accepted_this_round == 0:

            # Preserve rejected points as
            # unresolved rigid obstacles.

            indices = model["indices"]

            rejected.append(
                remaining[indices].copy()
            )

            remove_mask[indices] = True

        remaining = remaining[
            ~remove_mask
        ]

        print(
            f"Round {iteration+1:02d}: "
            f"remaining {len(remaining)} "
            f"/ {total}"
        )

    if rejected:

        remaining = np.concatenate(
            [remaining] + rejected,
            axis=0
        )

    return segments, remaining


# =====================================================
# 10. VERIFY OBSERVED POINT COVERAGE
# =====================================================

def evaluate_capsules(
    rigid_points,
    segments
):

    n = len(rigid_points)

    covered = np.zeros(
        n,
        dtype=bool
    )

    min_outside = np.full(
        n,
        np.inf
    )

    for segment in segments:

        distances = point_segment_distance(
            rigid_points,
            segment["endpoint_a"],
            segment["endpoint_b"]
        )

        outside = np.maximum(
            distances
            - segment["collision_radius"],
            0.0
        )

        covered |= (
            outside <= 1e-9
        )

        min_outside = np.minimum(
            min_outside,
            outside
        )

    coverage = float(
        covered.mean()
    )

    unresolved = rigid_points[
        ~covered
    ]

    metrics = {
        "rigid_points": n,

        "segment_count": len(segments),

        "covered_points": int(
            covered.sum()
        ),

        "uncovered_points": len(
            unresolved
        ),

        "observed_coverage": coverage,

        "outside_rmse_m": (
            float(
                np.sqrt(
                    np.mean(min_outside**2)
                )
            )
            if segments
            else None
        )
    }

    return metrics, unresolved


# =====================================================
# 11. FALLBACK RIGID OCCUPANCY BOXES
# =====================================================

def build_fallback_boxes(points):

    if len(points) == 0:

        return []

    # Preserve unresolved points rather
    # than deleting possible obstacles.

    grid_size = 0.020

    keys = np.floor(
        points / grid_size
    ).astype(np.int64)

    unique, counts = np.unique(
        keys,
        axis=0,
        return_counts=True
    )

    boxes = []

    for i, (key, count) in enumerate(
        zip(unique, counts)
    ):

        center = (
            key.astype(float) + 0.5
        ) * grid_size

        half_extent = (
            grid_size / 2
            + VOXEL_SIZE * np.sqrt(3) / 2
            + MODEL_MARGIN
        )

        boxes.append({
            "id": f"U{i+1:03d}",

            "type": "aabb",

            "center_m": center.tolist(),

            "half_extents_m": [
                float(half_extent)
            ] * 3,

            "num_points": int(count),

            "semantic": (
                "unresolved_rigid"
            )
        })

    return boxes


# =====================================================
# 12. CAPSULE VISUALIZATION
# =====================================================

def cylinder_surface(a, b, radius):

    direction = b - a

    length = np.linalg.norm(
        direction
    )

    direction /= length

    reference = np.array([
        0.0, 0.0, 1.0
    ])

    if abs(
        np.dot(direction, reference)
    ) > 0.9:

        reference = np.array([
            1.0, 0.0, 0.0
        ])

    u = np.cross(
        direction,
        reference
    )

    u /= np.linalg.norm(u)

    v = np.cross(
        direction,
        u
    )

    theta = np.linspace(
        0,
        2 * np.pi,
        24
    )

    t = np.linspace(
        0,
        length,
        12
    )

    tt, angle = np.meshgrid(
        t,
        theta
    )

    surface = (
        a[None, None, :]
        + tt[:, :, None] * direction
        + radius
        * np.cos(angle)[:, :, None] * u
        + radius
        * np.sin(angle)[:, :, None] * v
    )

    return (
        surface[:, :, 0],
        surface[:, :, 1],
        surface[:, :, 2]
    )


def sphere_surface(center, radius):

    theta = np.linspace(
        0,
        2 * np.pi,
        24
    )

    phi = np.linspace(
        0,
        np.pi,
        16
    )

    theta, phi = np.meshgrid(
        theta,
        phi
    )

    x = (
        center[0]
        + radius
        * np.sin(phi)
        * np.cos(theta)
    )

    y = (
        center[1]
        + radius
        * np.sin(phi)
        * np.sin(theta)
    )

    z = (
        center[2]
        + radius * np.cos(phi)
    )

    return x, y, z


def draw_capsule(
    ax,
    segment,
    color
):

    a = segment["endpoint_a"]
    b = segment["endpoint_b"]

    radius = segment[
        "collision_radius"
    ]

    x, y, z = cylinder_surface(
        a,
        b,
        radius
    )

    ax.plot_surface(
        x, y, z,
        color=color,
        alpha=0.65,
        linewidth=0
    )

    for center in [a, b]:

        x, y, z = sphere_surface(
            center,
            radius
        )

        ax.plot_surface(
            x, y, z,
            color=color,
            alpha=0.65,
            linewidth=0
        )

    ax.plot(
        [a[0], b[0]],
        [a[1], b[1]],
        [a[2], b[2]],

        color=color,
        linewidth=2
    )

    center = (a + b) / 2

    ax.text(
        *center,
        segment["id"],
        fontsize=7
    )


# =====================================================
# 13. PLOT HELPERS
# =====================================================

def setup_axis(ax, title):

    ax.set_title(
        title,
        fontsize=11
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.set_xlim(
        0.35,
        1.15
    )

    ax.set_ylim(
        -0.55,
        0.55
    )

    ax.set_zlim(
        0.15,
        1.25
    )

    ax.set_box_aspect([
        0.80,
        1.10,
        1.10
    ])

    ax.view_init(
        elev=PLOT_ELEV,
        azim=PLOT_AZIM
    )


def scatter_points(
    ax,
    points,
    color,
    size=2,
    alpha=0.8,
    maximum=25000
):

    if len(points) == 0:

        return

    if len(points) > maximum:

        rng = np.random.default_rng(
            RANDOM_SEED
        )

        points = points[
            rng.choice(
                len(points),
                maximum,
                replace=False
            )
        ]

    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],

        color=color,
        s=size,
        alpha=alpha
    )


# =====================================================
# 14. RESULT VISUALIZATION
# =====================================================

def plot_results(
    points,
    labels,
    rigid_points,
    segments,
    unresolved,
    metrics,
    output,
    show
):

    fig = plt.figure(
        figsize=(15, 12),
        layout="constrained"
    )

    palette = plt.get_cmap(
        "tab20"
    )

    # A. Semantic environment

    ax1 = fig.add_subplot(
        2, 2, 1,
        projection="3d"
    )

    for class_id, color in [
        (0, "#c3a64a"),
        (1, "#d33c32"),
        (2, "#579b4a"),
        (3, "#858f98")
    ]:

        scatter_points(
            ax1,

            points[
                labels == class_id
            ],

            color,

            size=1.5,

            alpha=(
                0.9
                if class_id == 3
                else 0.18
            )
        )

    setup_axis(
        ax1,
        "A. Semantic Environment"
    )

    # B. Rigid semantic extraction

    ax2 = fig.add_subplot(
        2, 2, 2,
        projection="3d"
    )

    scatter_points(
        ax2,
        rigid_points,
        "#626d76",
        size=3
    )

    setup_axis(
        ax2,
        "B. Extracted Rigid Points"
    )

    # C. RANSAC segmentation

    ax3 = fig.add_subplot(
        2, 2, 3,
        projection="3d"
    )

    for i, segment in enumerate(
        segments
    ):

        color = palette(i % 20)

        scatter_points(
            ax3,
            segment["points"],
            color,
            size=4
        )

        a = segment["endpoint_a"]
        b = segment["endpoint_b"]

        ax3.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            [a[2], b[2]],

            color=color,
            linewidth=2
        )

        ax3.text(
            *((a + b) / 2),
            segment["id"],
            fontsize=8
        )

    scatter_points(
        ax3,
        unresolved,
        "#d62b32",
        size=4
    )

    setup_axis(
        ax3,

        f"C. RANSAC Segments "
        f"({len(segments)})"
    )

    # D. Collision geometry

    ax4 = fig.add_subplot(
        2, 2, 4,
        projection="3d"
    )

    for i, segment in enumerate(
        segments
    ):

        draw_capsule(
            ax4,
            segment,
            palette(i % 20)
        )

    scatter_points(
        ax4,
        unresolved,
        "#d62b32",
        size=4,
        alpha=0.9
    )

    coverage = (
        metrics["observed_coverage"]
        * 100
    )

    setup_axis(
        ax4,

        f"D. Capsule Models | "
        f"Observed Coverage: "
        f"{coverage:.1f}%"
    )

    fig.suptitle(
        "NTU LCL | TM5-900 "
        "Rigid Obstacle Modeling",

        fontsize=17
    )

    fig.savefig(
        output / "rigid_geometry.png",
        dpi=200
    )

    if show:

        plt.show()

    plt.close(fig)


# =====================================================
# 15. EXPORT RESULTS
# =====================================================

def save_results(
    segments,
    unresolved,
    metrics,
    source,
    output
):

    fallback_boxes = (
        build_fallback_boxes(
            unresolved
        )
    )

    models = []

    for segment in segments:

        models.append({
            "id": segment["id"],

            "type": "capsule",

            "endpoint_a_m": (
                segment[
                    "endpoint_a"
                ].tolist()
            ),

            "endpoint_b_m": (
                segment[
                    "endpoint_b"
                ].tolist()
            ),

            "direction": (
                segment[
                    "direction"
                ].tolist()
            ),

            "length_m": (
                segment["length"]
            ),

            "collision_radius_m": (
                segment[
                    "collision_radius"
                ]
            ),

            "observed_radial_p95_m": (
                segment["radial_p95"]
            ),

            "observed_radial_max_m": (
                segment["radial_max"]
            ),

            "axis_rmse_m": (
                segment["axis_rmse"]
            ),

            "linearity": (
                segment["linearity"]
            ),

            "orientation": (
                segment["orientation"]
            ),

            "num_points": (
                segment["num_points"]
            ),

            "quality": (
                segment["quality"]
            )
        })

    result = {
        "coordinate_frame": (
            "robot_base"
        ),

        "source_map": str(
            source.resolve()
        ),

        "model_margin_m": (
            MODEL_MARGIN
        ),

        "model_validated_for_motion": (
            False
        ),

        "metrics": metrics,

        "capsules": models,

        "unresolved_rigid_boxes": (
            fallback_boxes
        )
    }

    with open(
        output / "rigid_models.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    with open(
        output / "rigid_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    fieldnames = [
        "id",
        "orientation",
        "length_mm",
        "collision_radius_mm",
        "axis_rmse_mm",
        "linearity",
        "num_points",
        "quality"
    ]

    with open(
        output / "rigid_segments.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for segment in segments:

            writer.writerow({
                "id": segment["id"],

                "orientation": (
                    segment["orientation"]
                ),

                "length_mm": (
                    segment["length"] * 1000
                ),

                "collision_radius_mm": (
                    segment[
                        "collision_radius"
                    ] * 1000
                ),

                "axis_rmse_mm": (
                    segment["axis_rmse"]
                    * 1000
                ),

                "linearity": (
                    segment["linearity"]
                ),

                "num_points": (
                    segment["num_points"]
                ),

                "quality": (
                    segment["quality"]
                )
            })

    arrays = {
        segment["id"]: segment["points"]
        for segment in segments
    }

    arrays["unresolved"] = unresolved

    np.savez_compressed(
        output / "rigid_segments.npz",
        **arrays
    )

    return len(fallback_boxes)


# =====================================================
# 16. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=str,
        default=None
    )

    parser.add_argument(
        "--plot",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.plot:

        plt.switch_backend(
            "Agg"
        )

    source = (
        Path(args.source)
        if args.source
        else find_latest_map()
    )

    output = (
        source.parent
        / "rigid_geometry"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    points, labels, rigid_points = (
        load_semantic_map(source)
    )

    segments, remaining = (
        extract_segments(
            rigid_points
        )
    )

    metrics, unresolved = (
        evaluate_capsules(
            rigid_points,
            segments
        )
    )

    fallback_count = save_results(
        segments,
        unresolved,
        metrics,
        source,
        output
    )

    print("\n===== FINAL RESULTS =====")

    print(
        "Extracted segments:",
        len(segments)
    )

    print(
        "Original rigid points:",
        len(rigid_points)
    )

    print(
        "Unassigned extraction points:",
        len(remaining)
    )

    print(
        "Covered points:",
        metrics["covered_points"]
    )

    print(
        "Uncovered points:",
        metrics["uncovered_points"]
    )

    print(
        "Observed point coverage: "
        f"{metrics['observed_coverage']*100:.2f}%"
    )

    print(
        "Fallback occupancy boxes:",
        fallback_count
    )

    if metrics["outside_rmse_m"] is not None:

        print(
            "Outside capsule RMSE (mm):",
            round(
                metrics[
                    "outside_rmse_m"
                ] * 1000,
                3
            )
        )

    print(
        "\nResults:",
        output.resolve()
    )

    plot_results(
        points,
        labels,
        rigid_points,
        segments,
        unresolved,
        metrics,
        output,
        args.plot
    )


if __name__ == "__main__":

    main()
