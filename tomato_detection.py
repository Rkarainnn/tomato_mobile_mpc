
import argparse
import json
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from scipy.optimize import least_squares


# =====================================================
# 1. CONFIGURATION
# =====================================================

SCAN_ROOT = Path("results/active_scan_v2")

NUM_SCANS = 13
VOXEL_SIZE = 0.003

TOMATO_CLASS = 1

DBSCAN_EPS = 0.012
DBSCAN_MIN_SAMPLES = 8

MIN_CLUSTER_POINTS = 50

ROI_MIN = np.array([
    0.40, -0.55, 0.22
])

ROI_MAX = np.array([
    1.15, 0.55, 1.25
])

# Broad size assumptions for the simulated tomatoes.
# These are fitting priors, not measured dimensions.
MIN_RADIUS = 0.015
MAX_RADIUS = 0.075

FIT_PRIOR_WEIGHT = 0.05


# =====================================================
# 2. FIND SCAN DIRECTORY
# =====================================================

def find_latest_scan(num_scans):

    required = [
        f"S{i}/scan.npz"
        for i in range(num_scans)
    ]

    folders = [
        folder
        for folder in SCAN_ROOT.glob("scan_*")
        if folder.is_dir()
        and all(
            (folder / name).is_file()
            for name in required
        )
    ]

    if not folders:

        raise FileNotFoundError(
            f"No experiment containing "
            f"{num_scans} scans was found."
        )

    return max(
        folders,
        key=lambda folder: folder.name
    )


# =====================================================
# 3. VOXEL FUSION
# =====================================================

def fuse_voxels(points, labels):

    if len(points) == 0:

        return points, labels

    voxels = np.floor(
        points / VOXEL_SIZE
    ).astype(np.int64)

    keys = np.column_stack([
        voxels,
        labels
    ])

    unique, inverse = np.unique(
        keys,
        axis=0,
        return_inverse=True
    )

    sums = np.zeros(
        (len(unique), 3),
        dtype=float
    )

    np.add.at(
        sums,
        inverse,
        points
    )

    counts = np.bincount(
        inverse
    )

    fused_points = (
        sums / counts[:, None]
    )

    fused_labels = (
        unique[:, 3].astype(np.uint8)
    )

    return (
        fused_points,
        fused_labels
    )


# =====================================================
# 4. LOAD FIRST N OBSERVATIONS
# =====================================================

def load_scan_points(folder, num_scans):

    all_points = []
    all_labels = []
    camera_positions = []

    print("\n===== LOAD SCAN DATA =====")

    for i in range(num_scans):

        path = folder / f"S{i}" / "scan.npz"

        if not path.is_file():

            raise FileNotFoundError(path)

        with np.load(
            path,
            allow_pickle=False
        ) as data:

            points = data["points"]
            labels = data["labels"]

            camera_positions.append(
                data["camera_position"]
            )

        valid = (
            np.isfinite(points).all(axis=1)
            & np.all(
                points >= ROI_MIN,
                axis=1
            )
            & np.all(
                points <= ROI_MAX,
                axis=1
            )
            & (labels != 4)
            & (labels != 5)
        )

        points = points[valid]
        labels = labels[valid]

        all_points.append(points)
        all_labels.append(labels)

        print(
            f"S{i:02d}: "
            f"{len(points):7d} ROI points"
        )

    points = np.concatenate(
        all_points,
        axis=0
    )

    labels = np.concatenate(
        all_labels,
        axis=0
    )

    print(
        "\nBefore fusion:",
        len(points)
    )

    points, labels = fuse_voxels(
        points,
        labels
    )

    print(
        "After fusion:",
        len(points)
    )

    return (
        points,
        labels,
        np.asarray(camera_positions)
    )


# =====================================================
# 5. EXTRACT TOMATO SEMANTIC POINTS
# =====================================================

def extract_tomatoes(points, labels):

    tomato_points = points[
        labels == TOMATO_CLASS
    ]

    print(
        "\n===== TOMATO EXTRACTION ====="
    )

    print(
        "Tomato semantic points:",
        len(tomato_points)
    )

    if len(tomato_points) < MIN_CLUSTER_POINTS:

        raise RuntimeError(
            "Not enough tomato points."
        )

    return tomato_points


# =====================================================
# 6. DBSCAN INSTANCE SEGMENTATION
# =====================================================

def cluster_tomatoes(
    tomato_points,
    eps,
    min_samples
):

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )

    cluster_labels = model.fit_predict(
        tomato_points
    )

    clusters = []

    print(
        "\n===== DBSCAN CLUSTERING ====="
    )

    for label in np.unique(
        cluster_labels
    ):

        if label == -1:

            continue

        points = tomato_points[
            cluster_labels == label
        ]

        if len(points) < MIN_CLUSTER_POINTS:

            print(
                f"Cluster {label}: "
                "discarded, too small"
            )

            continue

        clusters.append({
            "original_label": int(label),
            "points": points
        })

        print(
            f"Cluster {label}: "
            f"{len(points)} points"
        )

    # Sort using observed point positions.
    # No ground-truth fruit IDs are used.
    clusters.sort(
        key=lambda item: (
            -item["points"][:, 2].mean(),
            item["points"][:, 1].mean()
        )
    )

    for i, cluster in enumerate(clusters):

        cluster["name"] = f"T{i+1}"

    noise_count = int(
        np.sum(cluster_labels == -1)
    )

    print(
        "Accepted fruit clusters:",
        len(clusters)
    )

    print(
        "DBSCAN noise points:",
        noise_count
    )

    return clusters, cluster_labels


# =====================================================
# 7. SPHERE INITIALIZATION
# =====================================================

def initial_sphere(points):

    origin = points.mean(axis=0)

    local = points - origin

    A = np.column_stack([
        2.0 * local,
        np.ones(len(local))
    ])

    b = np.sum(
        local**2,
        axis=1
    )

    solution, _, _, _ = (
        np.linalg.lstsq(
            A,
            b,
            rcond=None
        )
    )

    center_local = solution[:3]

    radius_squared = (
        solution[3]
        + np.dot(
            center_local,
            center_local
        )
    )

    center = origin + center_local

    radius = np.sqrt(
        max(radius_squared, 1e-8)
    )

    radius = np.clip(
        radius,
        MIN_RADIUS,
        MAX_RADIUS
    )

    return center, radius


# =====================================================
# 8. ELLIPSOID RESIDUAL
# =====================================================

def ellipsoid_residual(params, points):

    center = params[:3]
    radii = params[3:]

    delta = points - center

    normalized = (
        delta / radii
    )

    implicit = (
        np.sum(
            normalized**2,
            axis=1
        ) - 1.0
    )

    # First-order approximation of
    # signed point-to-surface distance.
    gradient = (
        2.0 * delta / radii**2
    )

    gradient_norm = np.linalg.norm(
        gradient,
        axis=1
    )

    gradient_norm = np.maximum(
        gradient_norm,
        1e-8
    )

    return (
        implicit / gradient_norm
    )


def fitting_residual(params, points):

    residual = ellipsoid_residual(
        params,
        points
    )

    a, b, c = params[3:]

    horizontal_radius = (
        (a + b) / 2.0
    )

    # Weak shape priors:
    # horizontal axes approximately similar,
    # vertical axis slightly flattened.
    #
    # The data still determines the fit.

    weight = np.sqrt(
        FIT_PRIOR_WEIGHT * len(points)
    )

    prior = weight * np.array([
        a - b,
        c - 0.90 * horizontal_radius
    ])

    return np.concatenate([
        residual,
        prior
    ])


# =====================================================
# 9. ELLIPSOID FITTING
# =====================================================

def fit_ellipsoid(points):

    points = np.asarray(
        points,
        dtype=float
    )

    center0, radius0 = (
        initial_sphere(points)
    )

    radii0 = np.array([
        radius0,
        radius0,
        0.90 * radius0
    ])

    # Bound the center using the observed
    # cluster and broad fruit-size assumptions.

    lower_center = (
        points.min(axis=0)
        - MAX_RADIUS
    )

    upper_center = (
        points.max(axis=0)
        + MAX_RADIUS
    )

    lower = np.r_[
        lower_center,
        [MIN_RADIUS] * 3
    ]

    upper = np.r_[
        upper_center,
        [MAX_RADIUS] * 3
    ]

    x0 = np.r_[
        center0,
        radii0
    ]

    x0 = np.clip(
        x0,
        lower + 1e-8,
        upper - 1e-8
    )

    solution = least_squares(
        fitting_residual,
        x0,
        args=(points,),
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=0.003,
        max_nfev=500,
        x_scale="jac"
    )

    center = solution.x[:3]
    radii = solution.x[3:]

    residual = ellipsoid_residual(
        solution.x,
        points
    )

    rmse = np.sqrt(
        np.mean(residual**2)
    )

    mae = np.mean(
        np.abs(residual)
    )

    max_error = np.max(
        np.abs(residual)
    )

    # Data-only Jacobian conditioning.
    # Shape priors are excluded from this check.

    J = []

    for i in range(6):

        step = 1e-6

        plus = solution.x.copy()
        minus = solution.x.copy()

        plus[i] += step
        minus[i] -= step

        derivative = (
            ellipsoid_residual(plus, points)
            - ellipsoid_residual(minus, points)
        ) / (2 * step)

        J.append(derivative)

    J = np.column_stack(J)

    singular_values = np.linalg.svd(
        J,
        compute_uv=False
    )

    condition = (
        singular_values[0]
        / max(singular_values[-1], 1e-12)
    )

    # Observed extent relative to fitted diameter.
    # This is a diagnostic, not surface coverage.
    extent = np.ptp(
        points,
        axis=0
    )

    extent_ratio = (
        extent / (2.0 * radii)
    )

    # Flag unreliable or bound-limited fits.
    at_bound = bool(
        np.any(
            radii <= MIN_RADIUS + 0.0005
        )
        or np.any(
            radii >= MAX_RADIUS - 0.0005
        )
    )

    quality = "PASS"

    if (
        not solution.success
        or rmse > 0.005
        or condition > 1000
        or at_bound
        or np.min(extent_ratio) < 0.30
    ):

        quality = "CHECK"

    return {
        "center": center,
        "radii": radii,

        "diameters": 2.0 * radii,

        "rmse_m": float(rmse),
        "mae_m": float(mae),

        "max_error_m": float(
            max_error
        ),

        "condition_number": float(
            condition
        ),

        "observed_extent_ratio": (
            extent_ratio
        ),

        "at_size_bound": at_bound,

        "optimizer_success": bool(
            solution.success
        ),

        "quality": quality
    }


# =====================================================
# 10. MODEL ALL TOMATO INSTANCES
# =====================================================

def model_tomatoes(clusters):

    models = []

    for cluster in clusters:

        points = cluster["points"]

        fit = fit_ellipsoid(points)

        center = fit["center"]
        radii = fit["radii"]

        # Provisional approach point.
        # Robot is on the negative-X side.
        #
        # This is NOT a validated motion target.

        approach = (
            center
            + np.array([
                -radii[0] - 0.045,
                0.0,
                0.0
            ])
        )

        model = {
            "name": cluster["name"],

            "points": points,
            "num_points": len(points),

            "center": center,
            "radii": radii,

            "diameters": (
                fit["diameters"]
            ),

            "approach": approach,

            "rmse_m": fit["rmse_m"],
            "mae_m": fit["mae_m"],

            "max_error_m": (
                fit["max_error_m"]
            ),

            "condition_number": (
                fit["condition_number"]
            ),

            "observed_extent_ratio": (
                fit["observed_extent_ratio"]
            ),

            "at_size_bound": (
                fit["at_size_bound"]
            ),

            "optimizer_success": (
                fit["optimizer_success"]
            ),

            "quality": fit["quality"]
        }

        models.append(model)

        print(
            "\n" + "=" * 45
        )

        print(
            "Fruit:",
            model["name"]
        )

        print(
            "Points:",
            model["num_points"]
        )

        print(
            "Center XYZ (m):",
            np.round(center, 5)
        )

        print(
            "Semi-axes (mm):",
            np.round(radii * 1000, 2)
        )

        print(
            "Diameters (mm):",
            np.round(
                fit["diameters"] * 1000,
                2
            )
        )

        print(
            "Surface RMSE (mm):",
            round(
                fit["rmse_m"] * 1000,
                3
            )
        )

        print(
            "Condition number:",
            round(
                fit["condition_number"],
                2
            )
        )

        print(
            "Observed extent ratio:",
            np.round(
                fit["observed_extent_ratio"],
                2
            )
        )

        print(
            "Approach point:",
            np.round(approach, 5)
        )

        print(
            "Fitting diagnostic:",
            fit["quality"]
        )

    return models


# =====================================================
# 11. ELLIPSOID FOR VISUALIZATION
# =====================================================

def ellipsoid_surface(center, radii):

    u = np.linspace(
        0,
        2 * np.pi,
        40
    )

    v = np.linspace(
        0,
        np.pi,
        25
    )

    uu, vv = np.meshgrid(
        u, v
    )

    x = (
        center[0]
        + radii[0]
        * np.cos(uu)
        * np.sin(vv)
    )

    y = (
        center[1]
        + radii[1]
        * np.sin(uu)
        * np.sin(vv)
    )

    z = (
        center[2]
        + radii[2]
        * np.cos(vv)
    )

    return x, y, z


# =====================================================
# 12. PLOT UTILITIES
# =====================================================

def setup_axis(ax, title):

    ax.set_title(
        title,
        fontsize=11
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.set_xlim(0.25, 1.15)
    ax.set_ylim(-0.55, 0.55)
    ax.set_zlim(0.20, 1.25)

    ax.set_box_aspect([
        0.90,
        1.10,
        1.05
    ])

    # View the plants from the robot side.
    ax.view_init(
        elev=15,
        azim=180
    )


def limit_points(points, maximum):

    if len(points) <= maximum:

        return points

    rng = np.random.default_rng(21)

    indices = rng.choice(
        len(points),
        maximum,
        replace=False
    )

    return points[indices]


# =====================================================
# 13. RESULT VISUALIZATION
# =====================================================

def plot_results(
    points,
    labels,
    tomato_points,
    models,
    output,
    num_scans,
    show
):

    fig = plt.figure(
        figsize=(15, 11),
        layout="constrained"
    )

    palette = plt.get_cmap("tab10")

    # -------------------------------------------------
    # A. Semantic environment
    # -------------------------------------------------

    ax1 = fig.add_subplot(
        2, 2, 1,
        projection="3d"
    )

    classes = [
        (0, "#c6a34b", "Unclassified"),
        (1, "#d74335", "Tomato"),
        (2, "#57974c", "Leaf"),
        (3, "#89939c", "Rigid")
    ]

    for class_id, color, name in classes:

        pts = points[
            labels == class_id
        ]

        pts = limit_points(
            pts,
            18000
        )

        if len(pts) == 0:

            continue

        ax1.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],

            s=1.3,

            color=color,

            alpha=(
                0.95
                if class_id == 1
                else 0.30
            ),

            label=name
        )

    setup_axis(
        ax1,
        "A. Semantic Environment"
    )

    ax1.legend(
        fontsize=7
    )

    # -------------------------------------------------
    # B. Raw tomato points
    # -------------------------------------------------

    ax2 = fig.add_subplot(
        2, 2, 2,
        projection="3d"
    )

    ax2.scatter(
        tomato_points[:, 0],
        tomato_points[:, 1],
        tomato_points[:, 2],

        color="firebrick",
        s=4,
        alpha=0.85
    )

    setup_axis(
        ax2,
        "B. Tomato Semantic Points"
    )

    # -------------------------------------------------
    # C. Individual fruit clusters
    # -------------------------------------------------

    ax3 = fig.add_subplot(
        2, 2, 3,
        projection="3d"
    )

    for i, model in enumerate(models):

        pts = model["points"]
        center = model["center"]

        color = palette(i % 10)

        ax3.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],

            color=color,
            s=4,
            alpha=0.85,

            label=model["name"]
        )

        ax3.text(
            center[0],
            center[1],
            center[2] + 0.06,

            model["name"],

            fontsize=10
        )

    setup_axis(
        ax3,
        "C. DBSCAN Fruit Instances"
    )

    if models:

        ax3.legend(
            fontsize=8
        )

    # -------------------------------------------------
    # D. Ellipsoid fitting
    # -------------------------------------------------

    ax4 = fig.add_subplot(
        2, 2, 4,
        projection="3d"
    )

    for i, model in enumerate(models):

        center = model["center"]
        radii = model["radii"]
        approach = model["approach"]

        pts = model["points"]

        color = palette(i % 10)

        ax4.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],

            s=3,
            color=color,
            alpha=0.6
        )

        x, y, z = ellipsoid_surface(
            center,
            radii
        )

        ax4.plot_surface(
            x, y, z,

            color=color,
            alpha=0.20,

            linewidth=0
        )

        # Estimated fruit center
        ax4.scatter(
            *center,

            color="black",
            marker="x",
            s=40
        )

        # Unvalidated approach point
        ax4.scatter(
            *approach,

            color="blue",
            marker="^",
            s=25
        )

        ax4.plot(
            [approach[0], center[0]],
            [approach[1], center[1]],
            [approach[2], center[2]],

            "--",

            color=color,
            linewidth=1.3
        )

        ax4.text(
            center[0],
            center[1],
            center[2] + 0.07,

            model["name"]
            + " | "
            + model["quality"],

            fontsize=8
        )

    setup_axis(
        ax4,
        "D. Fitted Ellipsoids"
    )

    fig.suptitle(
        "NTU LCL | TM5-900 Tomato Modeling"
        f" | {num_scans} Views",

        fontsize=16
    )

    fig.savefig(
        output / "tomato_detection.png",
        dpi=200
    )

    if show:

        plt.show()

    else:

        plt.close(fig)


# =====================================================
# 14. SAVE INDIVIDUAL FRUIT POINT CLOUDS
# =====================================================

def save_ply(path, points, color):

    colors = np.tile(
        color,
        (len(points), 1)
    )

    data = np.column_stack([
        points,
        colors
    ])

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "ply\n"
            "format ascii 1.0\n"
        )

        file.write(
            f"element vertex {len(points)}\n"
        )

        file.write(
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )

        np.savetxt(
            file,
            data,
            fmt=[
                "%.6f",
                "%.6f",
                "%.6f",
                "%d",
                "%d",
                "%d"
            ]
        )


# =====================================================
# 15. EXPORT GEOMETRIC MODELS
# =====================================================

def save_models(
    models,
    output,
    source_folder,
    num_scans
):

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    palette = plt.get_cmap("tab10")

    json_models = []
    rows = []

    for i, model in enumerate(models):

        center = model["center"]
        radii = model["radii"]
        approach = model["approach"]

        color = (
            np.asarray(
                palette(i % 10)[:3]
            ) * 255
        ).astype(np.uint8)

        save_ply(
            output / (
                model["name"] + ".ply"
            ),

            model["points"],
            color
        )

        json_models.append({
            "id": model["name"],

            "type": "ellipsoid",

            "center_m": center.tolist(),

            "semi_axes_m": (
                radii.tolist()
            ),

            "diameters_m": (
                model["diameters"].tolist()
            ),

            "orientation_rpy_rad": [
                0.0, 0.0, 0.0
            ],

            "approach_point_m": (
                approach.tolist()
            ),

            "approach_validated": False,

            "num_points": (
                model["num_points"]
            ),

            "fit_rmse_m": (
                model["rmse_m"]
            ),

            "fit_mae_m": (
                model["mae_m"]
            ),

            "condition_number": (
                model["condition_number"]
            ),

            "observed_extent_ratio": (
                model[
                    "observed_extent_ratio"
                ].tolist()
            ),

            "at_size_bound": (
                model["at_size_bound"]
            ),

            "optimizer_success": (
                model["optimizer_success"]
            ),

            "quality": model["quality"]
        })

        rows.append({
            "id": model["name"],

            "x_m": center[0],
            "y_m": center[1],
            "z_m": center[2],

            "radius_x_mm": radii[0] * 1000,
            "radius_y_mm": radii[1] * 1000,
            "radius_z_mm": radii[2] * 1000,

            "points": model["num_points"],

            "rmse_mm": (
                model["rmse_m"] * 1000
            ),

            "condition_number": (
                model["condition_number"]
            ),

            "quality": model["quality"]
        })

    environment_data = {
        "coordinate_frame": "robot_base",

        "source_scan": str(
            source_folder.resolve()
        ),

        "num_scans": num_scans,

        "semantic_source": (
            "PyBullet ideal object ID masks"
        ),

        "voxel_size_m": VOXEL_SIZE,

        "model_assumptions": {
            "axis_aligned": True,

            "min_radius_m": MIN_RADIUS,

            "max_radius_m": MAX_RADIUS,

            "shape_prior_weight": (
                FIT_PRIOR_WEIGHT
            )
        },

        "fruit_count": len(models),

        "tomatoes": json_models
    }

    with open(
        output / "tomato_models.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            environment_data,
            file,
            indent=4
        )

    if rows:

        with open(
            output / "tomato_models.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(
                    rows[0].keys()
                )
            )

            writer.writeheader()
            writer.writerows(rows)


# =====================================================
# 16. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scans",
        type=int,
        default=NUM_SCANS
    )

    parser.add_argument(
        "--source",
        type=str,
        default=None
    )

    parser.add_argument(
        "--eps",
        type=float,
        default=DBSCAN_EPS
    )

    parser.add_argument(
        "--min-samples",
        type=int,
        default=DBSCAN_MIN_SAMPLES
    )

    parser.add_argument(
        "--plot",
        action="store_true"
    )

    args = parser.parse_args()

    if args.scans < 1:

        parser.error(
            "--scans must be positive"
        )

    if args.eps <= 0:

        parser.error(
            "--eps must be positive"
        )

    if args.min_samples < 1:

        parser.error(
            "--min-samples must be positive"
        )

    if not args.plot:

        plt.switch_backend("Agg")

    source = (
        Path(args.source)
        if args.source is not None
        else find_latest_scan(args.scans)
    )

    output = (
        source
        / f"tomato_model_{args.scans}_views"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "\nSource:",
        source.resolve()
    )

    print(
        "Number of scans:",
        args.scans
    )

    # Load observations
    points, labels, camera_positions = (
        load_scan_points(
            source,
            args.scans
        )
    )

    # Export the 13-view fused map.
    # Rigid and soft modeling will use it later.

    np.savez_compressed(
        output / "semantic_map.npz",

        points=points,
        labels=labels,

        camera_positions=(
            camera_positions
        ),

        voxel_size=VOXEL_SIZE,

        coordinate_frame="robot_base"
    )

    # Tomato semantic extraction
    tomato_points = extract_tomatoes(
        points,
        labels
    )

    # Instance segmentation
    clusters, cluster_labels = (
        cluster_tomatoes(
            tomato_points,
            args.eps,
            args.min_samples
        )
    )

    np.savez_compressed(
        output / "tomato_clusters.npz",

        points=tomato_points,

        cluster_labels=(
            cluster_labels
        )
    )

    # Geometric fitting
    models = model_tomatoes(
        clusters
    )

    # Save models
    save_models(
        models,
        output,
        source,
        args.scans
    )

    print(
        "\n===== FINAL RESULT ====="
    )

    print(
        "Detected fruit instances:",
        len(models)
    )

    print(
        "Passing fit diagnostics:",
        sum(
            model["quality"] == "PASS"
            for model in models
        )
    )

    if models:

        print(
            "Mean fitting RMSE (mm):",
            round(
                np.mean([
                    model["rmse_m"]
                    for model in models
                ]) * 1000,
                3
            )
        )

    print(
        "\nResults:",
        output.resolve()
    )

    # Visualize
    plot_results(
        points,
        labels,
        tomato_points,
        models,
        output,
        args.scans,
        args.plot
    )


if __name__ == "__main__":

    main()
