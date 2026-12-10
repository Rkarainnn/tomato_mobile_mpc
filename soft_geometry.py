
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


# =====================================================
# 1. CONFIGURATION
# =====================================================

SCAN_ROOT = Path("results/active_scan_v2")

NUM_SCANS = 13

LEAF_CLASS = 2
TOMATO_CLASS = 1
RIGID_CLASS = 3

FINE_VOXEL_SIZE = 0.003
REGION_SIZE = 0.060

MIN_PCA_POINTS = 20

MIN_PLANARITY = 0.30

K_MIN = 5.0
K_MAX = 40.0

# Reference observed voxel occupancy.
# This is an assumed modeling parameter.
DENSITY_REFERENCE = 0.10

# Hypothetical deformation for visualization.
REFERENCE_DEFORMATION = 0.030

# Illustrative force threshold.
# NOT a measured plant safety limit.
FORCE_THRESHOLD = 1.0

MODEL_MARGIN = 0.005

RANDOM_SEED = 21

PLOT_ELEV = 18
PLOT_AZIM = 145

ROI_MIN = np.array([
    0.40,
    -0.55,
    0.22
])

ROI_MAX = np.array([
    1.15,
    0.55,
    1.25
])


# =====================================================
# 2. FIND LATEST SEMANTIC MAP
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
            "No semantic_map.npz found. "
            "Run tomato_detection.py first."
        )

    return max(
        files,
        key=lambda p: p.parent.parent.name
    )


# =====================================================
# 3. LOAD SEMANTIC MAP
# =====================================================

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

        if "voxel_size" in data:

            voxel_size = float(
                np.asarray(
                    data["voxel_size"]
                ).item()
            )

            if not np.isclose(
                voxel_size,
                FINE_VOXEL_SIZE
            ):

                raise ValueError(
                    "Unexpected semantic voxel size: "
                    f"{voxel_size}"
                )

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

    leaf_points = points[
        labels == LEAF_CLASS
    ]

    tomato_points = points[
        labels == TOMATO_CLASS
    ]

    rigid_points = points[
        labels == RIGID_CLASS
    ]

    print("\n===== SEMANTIC MAP =====")

    print("Source:", path.resolve())

    print("Total points:", len(points))
    print("Leaf points:", len(leaf_points))
    print("Tomato points:", len(tomato_points))
    print("Rigid points:", len(rigid_points))

    if len(leaf_points) == 0:

        raise RuntimeError(
            "No leaf semantic points found."
        )

    return (
        points,
        labels,
        leaf_points,
        tomato_points,
        rigid_points
    )


# =====================================================
# 4. LOCAL VOXEL PARTITION
# =====================================================

def partition_leaf_points(points):

    fine_per_region = int(
        round(
            REGION_SIZE / FINE_VOXEL_SIZE
        )
    )

    if not np.isclose(
        fine_per_region * FINE_VOXEL_SIZE,
        REGION_SIZE
    ):

        raise ValueError(
            "REGION_SIZE must be an integer "
            "multiple of FINE_VOXEL_SIZE."
        )

    # Fine voxel indices.
    fine_keys = np.floor(
        points / FINE_VOXEL_SIZE
    ).astype(np.int64)

    # Remove duplicated fine voxels.
    _, unique_indices = np.unique(
        fine_keys,
        axis=0,
        return_index=True
    )

    points = points[unique_indices]
    fine_keys = fine_keys[unique_indices]

    # Align coarse cells with fine voxel grid.
    keys = np.floor_divide(
        fine_keys,
        fine_per_region
    )

    unique_keys, inverse = np.unique(
        keys,
        axis=0,
        return_inverse=True
    )

    order = np.argsort(
        inverse,
        kind="stable"
    )

    counts = np.bincount(
        inverse,
        minlength=len(unique_keys)
    )

    boundaries = np.cumsum(
        counts
    )[:-1]

    groups = np.split(
        order,
        boundaries
    )

    regions = []

    for key, indices in zip(
        unique_keys,
        groups
    ):

        if len(indices) == 0:

            continue

        local_points = points[indices]

        cell_min = (
            key.astype(float)
            * REGION_SIZE
        )

        cell_max = (
            cell_min + REGION_SIZE
        )

        regions.append({
            "grid_key": key,

            "points": local_points,

            "cell_min": cell_min,
            "cell_max": cell_max,

            "cell_center": (
                (cell_min + cell_max) / 2.0
            )
        })

    print("\n===== LOCAL PARTITION =====")

    print(
        "Fine leaf voxels:",
        len(points)
    )

    print(
        "Region size (mm):",
        REGION_SIZE * 1000
    )

    print(
        "Occupied local regions:",
        len(regions)
    )

    return regions


# =====================================================
# 5. PCA LOCAL SURFACE ANALYSIS
# =====================================================

def analyze_pca(points):

    center = points.mean(axis=0)

    if len(points) < MIN_PCA_POINTS:

        return {
            "center": center,

            "eigenvalues": np.zeros(3),

            "axes": np.eye(3),

            "normal": np.zeros(3),

            "planarity": 0.0,

            "linearity": 0.0,

            "scattering": 0.0,

            "normal_valid": False
        }

    centered = points - center

    covariance = (
        centered.T @ centered
        / len(points)
    )

    eigenvalues, eigenvectors = (
        np.linalg.eigh(covariance)
    )

    order = np.argsort(
        eigenvalues
    )[::-1]

    eigenvalues = np.maximum(
        eigenvalues[order],
        0.0
    )

    axes = eigenvectors[:, order]

    # Maintain a right-handed basis.
    if np.linalg.det(axes) < 0:

        axes[:, 2] *= -1

    l1, l2, l3 = eigenvalues

    denominator = max(
        l1,
        1e-12
    )

    linearity = (
        (l1 - l2) / denominator
    )

    planarity = (
        (l2 - l3) / denominator
    )

    scattering = (
        l3 / denominator
    )

    normal_valid = bool(
        l1 > 1e-12
        and planarity >= MIN_PLANARITY
    )

    normal = (
        axes[:, 2].copy()
        if normal_valid
        else np.zeros(3)
    )

    return {
        "center": center,

        "eigenvalues": eigenvalues,

        "axes": axes,

        "normal": normal,

        "planarity": float(planarity),

        "linearity": float(linearity),

        "scattering": float(scattering),

        "normal_valid": normal_valid
    }


# =====================================================
# 6. OBSERVED LEAF DENSITY
# =====================================================

def estimate_density(num_points):

    fine_per_region = int(
        round(
            REGION_SIZE / FINE_VOXEL_SIZE
        )
    )

    capacity = fine_per_region**3

    occupancy = np.clip(
        num_points / capacity,
        0.0,
        1.0
    )

    density_score = np.clip(
        occupancy / DENSITY_REFERENCE,
        0.0,
        1.0
    )

    return (
        float(occupancy),
        float(density_score)
    )


# =====================================================
# 7. EQUIVALENT STIFFNESS MODEL
# =====================================================

def estimate_stiffness(density_score):

    stiffness = (
        K_MIN
        + (K_MAX - K_MIN)
        * density_score
    )

    return float(stiffness)


# =====================================================
# 8. SPRING FORCE MODEL
# =====================================================

def estimate_force(
    stiffness,
    deformation
):

    deformation = max(
        0.0,
        deformation
    )

    return float(
        stiffness * deformation
    )


def estimate_spring_energy(
    stiffness,
    deformation
):

    deformation = max(
        0.0,
        deformation
    )

    return float(
        0.5
        * stiffness
        * deformation**2
    )


# =====================================================
# 9. BUILD OBSERVED REGION GEOMETRY
# =====================================================

def build_region_geometry(points):

    # AABB enclosing the observed leaf points.
    # This is an observed support region,
    # not a solid physical leaf.

    inflation = (
        FINE_VOXEL_SIZE
        * np.sqrt(3) / 2.0
        + MODEL_MARGIN
    )

    lower = (
        points.min(axis=0)
        - inflation
    )

    upper = (
        points.max(axis=0)
        + inflation
    )

    center = (
        lower + upper
    ) / 2.0

    half_extents = (
        upper - lower
    ) / 2.0

    # Bounding sphere for broad-phase filtering.
    radius = float(
        np.linalg.norm(
            half_extents
        )
    )

    return {
        "center": center,

        "lower": lower,
        "upper": upper,

        "half_extents": half_extents,

        "bounding_radius": radius
    }


# =====================================================
# 10. BUILD SOFT REGION MODELS
# =====================================================

def build_soft_models(regions):

    models = []

    print("\n===== SOFT REGION MODELING =====")

    for i, region in enumerate(regions):

        points = region["points"]

        pca = analyze_pca(
            points
        )

        geometry = build_region_geometry(
            points
        )

        occupancy, density_score = (
            estimate_density(
                len(points)
            )
        )

        stiffness = estimate_stiffness(
            density_score
        )

        force = estimate_force(
            stiffness,
            REFERENCE_DEFORMATION
        )

        energy = estimate_spring_energy(
            stiffness,
            REFERENCE_DEFORMATION
        )

        # Hypothetical force scenario only.
        # It must not be interpreted as a
        # validated traversal decision.

        if force > FORCE_THRESHOLD:

            force_class = "ABOVE_THRESHOLD"

        else:

            force_class = "BELOW_THRESHOLD"

        quality = (
            "PLANAR"
            if pca["normal_valid"]
            else "NORMAL_UNCERTAIN"
        )

        model = {
            "id": f"L{i+1:04d}",

            "grid_key": region["grid_key"],

            "num_points": len(points),

            "cell_center": (
                region["cell_center"]
            ),

            "center": geometry["center"],

            "point_centroid": (
                pca["center"]
            ),

            "lower": geometry["lower"],
            "upper": geometry["upper"],

            "half_extents": (
                geometry["half_extents"]
            ),

            "bounding_radius": (
                geometry["bounding_radius"]
            ),

            "normal": pca["normal"],

            "normal_valid": (
                pca["normal_valid"]
            ),

            "axes": pca["axes"],

            "eigenvalues": (
                pca["eigenvalues"]
            ),

            "planarity": pca["planarity"],

            "linearity": pca["linearity"],

            "scattering": (
                pca["scattering"]
            ),

            "observed_occupancy": occupancy,

            "density_score": density_score,

            "stiffness": stiffness,

            "reference_force": force,

            "reference_energy": energy,

            "force_class": force_class,

            "quality": quality,

            "points": points
        }

        models.append(model)

    return models


# =====================================================
# 11. SUMMARY STATISTICS
# =====================================================

def calculate_statistics(models):

    occupancy = np.array([
        m["observed_occupancy"]
        for m in models
    ])

    stiffness = np.array([
        m["stiffness"]
        for m in models
    ])

    forces = np.array([
        m["reference_force"]
        for m in models
    ])

    planarity = np.array([
        m["planarity"]
        for m in models
    ])

    num_points = np.array([
        m["num_points"]
        for m in models
    ])

    valid_normals = sum(
        m["normal_valid"]
        for m in models
    )

    below_threshold = int(
        np.sum(
            forces <= FORCE_THRESHOLD
        )
    )

    above_threshold = int(
        np.sum(
            forces > FORCE_THRESHOLD
        )
    )

    metrics = {
        "region_count": len(models),

        "represented_leaf_voxels": int(
            num_points.sum()
        ),

        "valid_normal_count": int(
            valid_normals
        ),

        "uncertain_normal_count": int(
            len(models) - valid_normals
        ),

        "sparse_region_count": int(
            np.sum(
                num_points < MIN_PCA_POINTS
            )
        ),

        "mean_observed_occupancy": float(
            occupancy.mean()
        ),

        "max_observed_occupancy": float(
            occupancy.max()
        ),

        "mean_planarity": float(
            planarity.mean()
        ),

        "mean_stiffness_N_per_m": float(
            stiffness.mean()
        ),

        "min_stiffness_N_per_m": float(
            stiffness.min()
        ),

        "max_stiffness_N_per_m": float(
            stiffness.max()
        ),

        "mean_reference_force_N": float(
            forces.mean()
        ),

        "max_reference_force_N": float(
            forces.max()
        ),

        "below_reference_threshold_count": (
            below_threshold
        ),

        "above_reference_threshold_count": (
            above_threshold
        )
    }

    return metrics


# =====================================================
# 12. EXPORT ENVIRONMENT MODEL
# =====================================================

def save_models(
    models,
    metrics,
    source,
    output
):

    json_models = []
    csv_rows = []

    for model in models:

        center = model["center"]
        extents = model["half_extents"]
        normal = model["normal"]

        json_models.append({

            "id": model["id"],

            "type": "soft_region",

            "geometry": "aabb",

            "grid_key": (
                model["grid_key"].tolist()
            ),

            "center_m": center.tolist(),

            "point_centroid_m": (
                model["point_centroid"].tolist()
            ),

            "half_extents_m": (
                extents.tolist()
            ),

            "lower_m": (
                model["lower"].tolist()
            ),

            "upper_m": (
                model["upper"].tolist()
            ),

            "bounding_radius_m": (
                model["bounding_radius"]
            ),

            "normal": (
                normal.tolist()
                if model["normal_valid"]
                else None
            ),

            "normal_valid": bool(
                model["normal_valid"]
            ),

            "pca_axes": (
                model["axes"].tolist()
            ),

            "pca_eigenvalues_m2": (
                model["eigenvalues"].tolist()
            ),

            "planarity": (
                model["planarity"]
            ),

            "linearity": (
                model["linearity"]
            ),

            "scattering": (
                model["scattering"]
            ),

            "observed_occupancy": (
                model["observed_occupancy"]
            ),

            "density_score": (
                model["density_score"]
            ),

            "stiffness_N_per_m": (
                model["stiffness"]
            ),

            "reference_deformation_m": (
                REFERENCE_DEFORMATION
            ),

            "reference_force_N": (
                model["reference_force"]
            ),

            "reference_energy_J": (
                model["reference_energy"]
            ),

            "num_points": (
                model["num_points"]
            ),

            "force_class": (
                model["force_class"]
            ),

            "quality": model["quality"],

            "traversability_validated": False
        })

        csv_rows.append({

            "id": model["id"],

            "x_m": center[0],
            "y_m": center[1],
            "z_m": center[2],

            "half_x_m": extents[0],
            "half_y_m": extents[1],
            "half_z_m": extents[2],

            "nx": (
                normal[0]
                if model["normal_valid"]
                else ""
            ),

            "ny": (
                normal[1]
                if model["normal_valid"]
                else ""
            ),

            "nz": (
                normal[2]
                if model["normal_valid"]
                else ""
            ),

            "num_points": (
                model["num_points"]
            ),

            "occupancy": (
                model["observed_occupancy"]
            ),

            "density_score": (
                model["density_score"]
            ),

            "planarity": (
                model["planarity"]
            ),

            "normal_valid": (
                model["normal_valid"]
            ),

            "stiffness_N_per_m": (
                model["stiffness"]
            ),

            "reference_force_N": (
                model["reference_force"]
            ),

            "reference_energy_J": (
                model["reference_energy"]
            ),

            "force_class": (
                model["force_class"]
            ),

            "quality": model["quality"]
        })

    result = {

        "coordinate_frame": "robot_base",

        "source_map": str(
            source.resolve()
        ),

        "region_size_m": REGION_SIZE,

        "fine_voxel_size_m": (
            FINE_VOXEL_SIZE
        ),

        "model_margin_m": MODEL_MARGIN,

        "stiffness_model": {
            "type": "assumed_linear_spring",

            "k_min_N_per_m": K_MIN,

            "k_max_N_per_m": K_MAX,

            "density_reference": (
                DENSITY_REFERENCE
            ),

            "physically_calibrated": False
        },

        "reference_deformation_m": (
            REFERENCE_DEFORMATION
        ),

        "illustrative_force_threshold_N": (
            FORCE_THRESHOLD
        ),

        "force_threshold_validated": False,

        "metrics": metrics,

        "soft_regions": json_models
    }

    with open(
        output / "soft_models.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            allow_nan=False
        )

    with open(
        output / "soft_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    with open(
        output / "soft_regions.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                csv_rows[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(csv_rows)

    np.savez_compressed(
        output / "soft_regions.npz",

        centers=np.array([
            m["center"]
            for m in models
        ]),

        half_extents=np.array([
            m["half_extents"]
            for m in models
        ]),

        normals=np.array([
            m["normal"]
            for m in models
        ]),

        normal_valid=np.array([
            m["normal_valid"]
            for m in models
        ]),

        occupancy=np.array([
            m["observed_occupancy"]
            for m in models
        ]),

        density_scores=np.array([
            m["density_score"]
            for m in models
        ]),

        stiffness=np.array([
            m["stiffness"]
            for m in models
        ]),

        reference_forces=np.array([
            m["reference_force"]
            for m in models
        ]),

        planarity=np.array([
            m["planarity"]
            for m in models
        ]),

        grid_keys=np.array([
            m["grid_key"]
            for m in models
        ])
    )


# =====================================================
# 13. VISUALIZATION HELPERS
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
        ROI_MIN[0],
        ROI_MAX[0]
    )

    ax.set_ylim(
        ROI_MIN[1],
        ROI_MAX[1]
    )

    ax.set_zlim(
        ROI_MIN[2],
        ROI_MAX[2]
    )

    ax.set_box_aspect(
        ROI_MAX - ROI_MIN
    )

    ax.view_init(
        elev=PLOT_ELEV,
        azim=PLOT_AZIM
    )


def sample_points(
    points,
    maximum=25000
):

    if len(points) <= maximum:

        return points

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    indices = rng.choice(
        len(points),
        maximum,
        replace=False
    )

    return points[indices]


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

    points = sample_points(
        points,
        maximum
    )

    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],

        c=color,
        s=size,
        alpha=alpha
    )


def draw_background(
    ax,
    tomato_points,
    rigid_points
):

    scatter_points(
        ax,
        tomato_points,
        "#ca3535",
        size=3,
        alpha=0.75,
        maximum=5000
    )

    scatter_points(
        ax,
        rigid_points,
        "#6b737b",
        size=2,
        alpha=0.45,
        maximum=10000
    )


# =====================================================
# 14. MAIN RESULT FIGURE
# =====================================================

def plot_geometry(
    leaf_points,
    tomato_points,
    rigid_points,
    models,
    output
):

    centers = np.array([
        m["center"]
        for m in models
    ])

    density = np.array([
        m["density_score"]
        for m in models
    ])

    stiffness = np.array([
        m["stiffness"]
        for m in models
    ])

    forces = np.array([
        m["reference_force"]
        for m in models
    ])

    fig = plt.figure(
        figsize=(16, 12),
        layout="constrained"
    )

    # -------------------------------------------------
    # A. Original leaf point cloud
    # -------------------------------------------------

    ax1 = fig.add_subplot(
        2, 2, 1,
        projection="3d"
    )

    scatter_points(
        ax1,
        leaf_points,
        "#569a48",
        size=1.5,
        alpha=0.65,
        maximum=45000
    )

    draw_background(
        ax1,
        tomato_points,
        rigid_points
    )

    setup_axis(
        ax1,
        "A. Leaf Semantic Point Cloud"
    )

    # -------------------------------------------------
    # B. Local leaf density map
    # -------------------------------------------------

    ax2 = fig.add_subplot(
        2, 2, 2,
        projection="3d"
    )

    density_plot = ax2.scatter(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],

        c=density,
        cmap="YlGn",

        vmin=0.0,
        vmax=1.0,

        marker="s",
        s=26,

        alpha=0.9,
        depthshade=False
    )

    fig.colorbar(
        density_plot,
        ax=ax2,

        shrink=0.60,
        pad=0.06,

        label="Observed density score"
    )

    draw_background(
        ax2,
        tomato_points,
        rigid_points
    )

    setup_axis(
        ax2,
        f"B. Local Soft Regions ({len(models)})"
    )

    # -------------------------------------------------
    # C. PCA surface normals
    # -------------------------------------------------

    ax3 = fig.add_subplot(
        2, 2, 3,
        projection="3d"
    )

    scatter_points(
        ax3,
        leaf_points,
        "#73a95c",
        size=1.0,
        alpha=0.10,
        maximum=20000
    )

    valid_models = [
        model
        for model in models
        if model["normal_valid"]
    ]

    uncertain_models = [
        model
        for model in models
        if not model["normal_valid"]
    ]

    if uncertain_models:

        uncertain_centers = np.array([
            model["center"]
            for model in uncertain_models
        ])

        ax3.scatter(
            uncertain_centers[:, 0],
            uncertain_centers[:, 1],
            uncertain_centers[:, 2],

            c="#a3a3a3",

            s=7,
            alpha=0.40,

            label="Uncertain normal"
        )

    if valid_models:

        # Limit arrow count for readability.
        step = max(
            1,
            int(
                np.ceil(
                    len(valid_models) / 350
                )
            )
        )

        selected = valid_models[::step]

        normal_centers = np.array([
            m["point_centroid"]
            for m in selected
        ])

        normals = np.array([
            m["normal"]
            for m in selected
        ])

        ax3.quiver(
            normal_centers[:, 0],
            normal_centers[:, 1],
            normal_centers[:, 2],

            normals[:, 0],
            normals[:, 1],
            normals[:, 2],

            length=0.035,
            normalize=True,
            pivot="middle",

            color="#2268ad",
            linewidth=0.8,

            label="PCA normal"
        )

    setup_axis(
        ax3,

        "C. Local PCA Normals "
        f"({len(valid_models)} valid)"
    )

    handles, names = (
        ax3.get_legend_handles_labels()
    )

    if handles:

        ax3.legend(
            fontsize=7
        )

    # -------------------------------------------------
    # D. Predicted contact force scenario
    # -------------------------------------------------

    ax4 = fig.add_subplot(
        2, 2, 4,
        projection="3d"
    )

    max_force = max(
        K_MAX * REFERENCE_DEFORMATION,
        FORCE_THRESHOLD,
        1e-6
    )

    force_plot = ax4.scatter(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],

        c=forces,
        cmap="RdYlGn_r",

        vmin=0.0,
        vmax=max_force,

        marker="s",
        s=32,

        alpha=0.9,
        depthshade=False
    )

    fig.colorbar(
        force_plot,
        ax=ax4,

        shrink=0.60,
        pad=0.06,

        label="Hypothetical force (N)"
    )

    draw_background(
        ax4,
        tomato_points,
        rigid_points
    )

    setup_axis(
        ax4,

        "D. Reference Force Map "
        f"({REFERENCE_DEFORMATION*1000:.0f} mm)"
    )

    fig.suptitle(

        "NTU LCL | TM5-900 "
        "Soft Obstacle Modeling",

        fontsize=17
    )

    fig.savefig(
        output / "soft_geometry.png",
        dpi=200
    )

    return fig


# =====================================================
# 15. FORCE AND DENSITY STATISTICS FIGURE
# =====================================================

def plot_statistics(
    models,
    output
):

    occupancy = np.array([
        m["observed_occupancy"]
        for m in models
    ])

    stiffness = np.array([
        m["stiffness"]
        for m in models
    ])

    forces = np.array([
        m["reference_force"]
        for m in models
    ])

    fig, axes = plt.subplots(
        2, 2,

        figsize=(13, 9),

        layout="constrained"
    )

    # A. Observed voxel occupancy

    axes[0, 0].hist(
        occupancy * 100,

        bins=30,

        color="#639c4c",

        edgecolor="white"
    )

    axes[0, 0].set_title(
        "A. Observed Leaf Occupancy"
    )

    axes[0, 0].set_xlabel(
        "Observed occupancy (%)"
    )

    axes[0, 0].set_ylabel(
        "Region count"
    )

    # B. Assumed stiffness distribution

    axes[0, 1].hist(
        stiffness,

        bins=30,

        color="#498ac1",

        edgecolor="white"
    )

    axes[0, 1].set_title(
        "B. Assumed Stiffness Distribution"
    )

    axes[0, 1].set_xlabel(
        "Equivalent stiffness (N/m)"
    )

    axes[0, 1].set_ylabel(
        "Region count"
    )

    # C. Force distribution

    axes[1, 0].hist(
        forces,

        bins=30,

        color="#d89b47",

        edgecolor="white"
    )

    axes[1, 0].axvline(
        FORCE_THRESHOLD,

        color="firebrick",

        linestyle="--",

        label="Illustrative threshold"
    )

    axes[1, 0].set_title(
        "C. Reference Force Distribution"
    )

    axes[1, 0].set_xlabel(
        "Hypothetical force (N)"
    )

    axes[1, 0].set_ylabel(
        "Region count"
    )

    axes[1, 0].legend()

    # D. Hooke's law force curves

    deformation = np.linspace(
        0.0,
        0.060,
        100
    )

    k_values = [

        K_MIN,

        float(
            np.median(stiffness)
        ),

        K_MAX
    ]

    colors = [
        "#4e9a50",
        "#d09b43",
        "#c8443b"
    ]

    names = [
        "Low stiffness",
        "Median stiffness",
        "High stiffness"
    ]

    for k, color, name in zip(
        k_values,
        colors,
        names
    ):

        axes[1, 1].plot(
            deformation * 1000,
            k * deformation,

            color=color,

            linewidth=2,

            label=f"{name}: {k:.1f} N/m"
        )

    axes[1, 1].axhline(
        FORCE_THRESHOLD,

        color="black",

        linestyle="--",

        label="Illustrative threshold"
    )

    axes[1, 1].axvline(
        REFERENCE_DEFORMATION * 1000,

        color="gray",

        linestyle=":"
    )

    axes[1, 1].set_title(
        "D. Assumed Force-Deformation Curves"
    )

    axes[1, 1].set_xlabel(
        "Deformation (mm)"
    )

    axes[1, 1].set_ylabel(
        "Force (N)"
    )

    axes[1, 1].legend(
        fontsize=8
    )

    for ax in axes.flat:

        ax.grid(
            True,
            alpha=0.25
        )

    fig.suptitle(

        "NTU LCL | Soft Region "
        "Mechanical Model Analysis",

        fontsize=16
    )

    fig.savefig(
        output / "soft_force_analysis.png",
        dpi=200
    )

    return fig


# =====================================================
# 16. PRINT FINAL RESULTS
# =====================================================

def print_results(metrics, output):

    print("\n===== FINAL RESULTS =====")

    print(
        "Soft regions:",
        metrics["region_count"]
    )

    print(
        "Represented leaf voxels:",
        metrics["represented_leaf_voxels"]
    )

    print(
        "Valid PCA normals:",
        metrics["valid_normal_count"]
    )

    print(
        "Uncertain PCA normals:",
        metrics["uncertain_normal_count"]
    )

    print(
        "Sparse regions:",
        metrics["sparse_region_count"]
    )

    print(
        "Mean observed occupancy:",
        f"{metrics['mean_observed_occupancy']*100:.3f}%"
    )

    print(
        "Mean planarity:",
        round(
            metrics["mean_planarity"],
            4
        )
    )

    print(
        "Mean assumed stiffness (N/m):",
        round(
            metrics["mean_stiffness_N_per_m"],
            3
        )
    )

    print(
        "Maximum assumed stiffness (N/m):",
        round(
            metrics["max_stiffness_N_per_m"],
            3
        )
    )

    print(
        "Reference deformation (mm):",
        REFERENCE_DEFORMATION * 1000
    )

    print(
        "Mean hypothetical force (N):",
        round(
            metrics["mean_reference_force_N"],
            4
        )
    )

    print(
        "Maximum hypothetical force (N):",
        round(
            metrics["max_reference_force_N"],
            4
        )
    )

    print(
        "Regions below reference threshold:",
        metrics["below_reference_threshold_count"]
    )

    print(
        "Regions above reference threshold:",
        metrics["above_reference_threshold_count"]
    )

    print(
        "\nWARNING: Stiffness and force "
        "thresholds are assumed parameters."
    )

    print(
        "No physical traversability "
        "validation has been performed."
    )

    print(
        "\nResults:",
        output.resolve()
    )


# =====================================================
# 17. MAIN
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

        plt.switch_backend("Agg")

    source = (
        Path(args.source)
        if args.source
        else find_latest_map()
    )

    output = (
        source.parent
        / "soft_geometry"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        points,
        labels,
        leaf_points,
        tomato_points,
        rigid_points

    ) = load_semantic_map(source)

    # Local voxel partition

    regions = partition_leaf_points(
        leaf_points
    )

    # Local geometry and spring models

    models = build_soft_models(
        regions
    )

    if not models:

        raise RuntimeError(
            "No soft regions were generated."
        )

    # Summary statistics

    metrics = calculate_statistics(
        models
    )

    # Export MPC environment parameters

    save_models(
        models,
        metrics,
        source,
        output
    )

    print_results(
        metrics,
        output
    )

    # Generate geometry visualization

    fig1 = plot_geometry(
        leaf_points,
        tomato_points,
        rigid_points,
        models,
        output
    )

    # Generate mechanical model visualization

    fig2 = plot_statistics(
        models,
        output
    )

    if args.plot:

        plt.show()

    plt.close(fig1)
    plt.close(fig2)


if __name__ == "__main__":

    main()
