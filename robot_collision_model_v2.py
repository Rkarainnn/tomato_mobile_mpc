
import argparse
import json
import csv
import xml.etree.ElementTree as ET
from pathlib import Path
from itertools import combinations

import numpy as np
import pybullet as p
import trimesh
import matplotlib.pyplot as plt

import robot_collision_model as v1
import robot_environment as re


# =====================================================
# 1. CONFIGURATION
# =====================================================

URDF = v1.URDF_PATH

OUTPUT = Path(
    "results/robot_collision_model_v2"
)

GEOMETRY_MARGIN = 0.002
SELF_MARGIN = 0.003

PARTITION_OPTIONS = [1, 2, 4, 8]

COMPLEXITY_PENALTY = 0.025

RANDOM_SEED = 21

HOME = np.array([
    0, -45, 90, 0, 45, 0
], dtype=float)

ZERO = np.zeros(6)

TEST = np.array([
    25, -55, 75, 20, 50, 15
], dtype=float)


# =====================================================
# 2. LOAD TRIANGLE MESH
# =====================================================

def load_triangles(collision, urdf):

    geometry = collision.find("geometry")
    mesh_element = geometry.find("mesh")

    extra_margin = 0.0

    if mesh_element is not None:

        path = v1.resolve_mesh(
            mesh_element.get("filename"),
            urdf
        )

        mesh = trimesh.load(
            str(path),
            force="mesh",
            process=False
        )

        scale = v1.parse_vector(
            mesh_element.get("scale"),
            [1, 1, 1]
        )

        vertices = (
            np.asarray(mesh.vertices)
            * scale
        )

    elif geometry.find("box") is not None:

        element = geometry.find("box")

        size = v1.parse_vector(
            element.get("size"),
            [0, 0, 0]
        )

        mesh = trimesh.creation.box(
            extents=size
        )

        vertices = np.asarray(
            mesh.vertices
        )

    elif geometry.find("cylinder") is not None:

        element = geometry.find("cylinder")

        radius = float(
            element.get("radius")
        )

        length = float(
            element.get("length")
        )

        # Circumscribed polygon contains
        # the original circular cylinder.

        mesh = trimesh.creation.cylinder(
            radius=radius / np.cos(np.pi/64),
            height=length,
            sections=64
        )

        vertices = np.asarray(
            mesh.vertices
        )

    elif geometry.find("sphere") is not None:

        element = geometry.find("sphere")

        radius = float(
            element.get("radius")
        )

        T = v1.origin_transform(
            collision.find("origin")
        )

        return None, {
            "center": T[:3, 3],
            "radius": radius
        }

    else:

        raise ValueError(
            "Unsupported collision geometry."
        )

    T = v1.origin_transform(
        collision.find("origin")
    )

    vertices = v1.transform_points(
        vertices,
        T
    )

    faces = np.asarray(
        mesh.faces,
        dtype=int
    )

    triangles = vertices[faces]

    if len(triangles) == 0:

        raise ValueError(
            "Empty collision mesh."
        )

    if not np.isfinite(triangles).all():

        raise ValueError(
            "Invalid mesh vertices."
        )

    return triangles, None


# =====================================================
# 3. CAPSULE GEOMETRY
# =====================================================

def point_segment_distances(points, a, b):

    points = np.asarray(points)

    direction = b-a

    length2 = direction @ direction

    if length2 < 1e-15:

        return np.linalg.norm(
            points-a,
            axis=1
        )

    t = np.clip(

        (points-a) @ direction
        / length2,

        0.0,
        1.0
    )

    closest = (
        a+t[:, None]*direction
    )

    return np.linalg.norm(
        points-closest,
        axis=1
    )


def capsule_volume(a, b, radius):

    length = np.linalg.norm(b-a)

    return float(

        np.pi*radius**2*length

        + 4.0*np.pi*radius**3/3.0
    )


def principal_axis(points):

    center = points.mean(axis=0)

    X = points-center

    values, vectors = np.linalg.eigh(
        X.T @ X
    )

    axis = vectors[
        :, np.argmax(values)
    ]

    return center, axis


# =====================================================
# 4. OPTIMIZED CAPSULE FITTING
# =====================================================

def fit_capsule(points):

    points = np.unique(
        np.asarray(points),
        axis=0
    )

    center, axis = principal_axis(
        points
    )

    X = points-center

    projection = X @ axis

    radial_vector = (
        X-projection[:, None]*axis
    )

    radial2 = np.sum(
        radial_vector**2,
        axis=1
    )

    low = float(projection.min())
    high = float(projection.max())

    span = high-low

    best = None

    # Search shortened centerline endpoints.
    # Radius is recomputed for every candidate
    # to preserve full vertex coverage.

    fractions = np.linspace(
        0.0, 0.5, 9
    )

    for left in fractions:

        for right in fractions:

            s0 = low+left*span
            s1 = high-right*span

            if s1 < s0:
                continue

            axial_error = np.maximum(

                np.maximum(
                    s0-projection,
                    projection-s1
                ),

                0.0
            )

            distance = np.sqrt(

                radial2+axial_error**2
            )

            radius = float(

                distance.max()
                + GEOMETRY_MARGIN
            )

            a = center+s0*axis
            b = center+s1*axis

            volume = capsule_volume(
                a, b, radius
            )

            if (
                best is None
                or volume < best["volume_m3"]
            ):

                best = {

                    "a": a,

                    "b": b,

                    "radius": radius,

                    "volume_m3": volume
                }

    distances = point_segment_distances(

        points,

        best["a"],

        best["b"]
    )

    best["outside_vertices"] = int(

        np.count_nonzero(

            distances
            > best["radius"]+1e-9
        )
    )

    best["minimum_clearance_m"] = float(

        best["radius"]
        - distances.max()
    )

    return best


# =====================================================
# 5. ADAPTIVE TRIANGLE PARTITION
# =====================================================

def partition_triangles(
    triangles,
    count
):

    groups = [
        np.arange(len(triangles))
    ]

    centroids = triangles.mean(axis=1)

    while len(groups) < count:

        candidates = [

            i for i, group in enumerate(groups)

            if len(group) >= 2
        ]

        if not candidates:
            break

        # Split the group with the largest
        # approximate spatial extent.

        index = max(

            candidates,

            key=lambda i: (

                np.linalg.norm(

                    np.ptp(
                        centroids[groups[i]],
                        axis=0
                    )
                )

                * len(groups[i])**0.25
            )
        )

        group = groups.pop(index)

        pts = centroids[group]

        center, axis = principal_axis(
            pts
        )

        order = np.argsort(

            (pts-center) @ axis
        )

        ordered = group[order]

        middle = len(ordered)//2

        groups.append(
            ordered[:middle]
        )

        groups.append(
            ordered[middle:]
        )

    return groups


def fit_partition(
    triangles,
    count
):

    groups = partition_triangles(
        triangles,
        count
    )

    models = []

    for group in groups:

        # All three vertices of every
        # assigned triangle remain together.

        points = triangles[group].reshape(
            -1, 3
        )

        model = fit_capsule(points)

        model["triangle_indices"] = group

        model["triangle_count"] = int(
            len(group)
        )

        models.append(model)

    return models


# =====================================================
# 6. TRIANGLE COVERAGE VALIDATION
# =====================================================

def verify_coverage(
    triangles,
    models
):

    covered = np.zeros(
        len(triangles),
        dtype=bool
    )

    for model in models:

        indices = model[
            "triangle_indices"
        ]

        points = triangles[
            indices
        ].reshape(-1, 3)

        distances = point_segment_distances(

            points,

            model["a"],

            model["b"]
        ).reshape(-1, 3)

        inside = np.all(

            distances
            <= model["radius"]+1e-9,

            axis=1
        )

        covered[indices] |= inside

    outside = int(

        np.count_nonzero(~covered)
    )

    coverage = float(

        np.mean(covered)*100.0
    )

    return coverage, outside


# =====================================================
# 7. SELECT BEST PARTITION
# =====================================================

def select_partition(triangles):

    candidates = []

    for count in PARTITION_OPTIONS:

        models = fit_partition(
            triangles,
            count
        )

        coverage, outside = verify_coverage(

            triangles,
            models
        )

        volume = sum(

            m["volume_m3"]

            for m in models
        )

        candidates.append({

            "models": models,

            "count": len(models),

            "volume_m3": float(volume),

            "coverage_percent": coverage,

            "outside_triangles": outside
        })

    reference = candidates[0][
        "volume_m3"
    ]

    for candidate in candidates:

        # Trade-off between tight geometry
        # and number of collision primitives.

        candidate["score"] = (

            candidate["volume_m3"]
            / max(reference, 1e-15)

            + COMPLEXITY_PENALTY
            * (candidate["count"]-1)
        )

    valid = [

        candidate

        for candidate in candidates

        if candidate["outside_triangles"] == 0
    ]

    if not valid:

        raise RuntimeError(
            "Triangle coverage validation failed."
        )

    return min(

        valid,

        key=lambda c: c["score"]
    )


# =====================================================
# 8. BUILD MULTI-CAPSULE ROBOT
# =====================================================

def build_robot_model(urdf):

    root = ET.parse(urdf).getroot()

    capsules = []
    summaries = []

    for link in root.findall("link"):

        name = link.get("name")

        for ci, collision in enumerate(

            link.findall("collision")
        ):

            triangles, sphere = load_triangles(

                collision,
                urdf
            )

            if sphere is not None:

                a = sphere["center"]

                radius = (
                    sphere["radius"]
                    + GEOMETRY_MARGIN
                )

                models = [{

                    "a": a,

                    "b": a.copy(),

                    "radius": radius,

                    "volume_m3":
                        capsule_volume(
                            a, a, radius
                        ),

                    "triangle_count": 0
                }]

                coverage = 100.0
                outside = 0

            else:

                selected = select_partition(
                    triangles
                )

                models = selected["models"]

                coverage = selected[
                    "coverage_percent"
                ]

                outside = selected[
                    "outside_triangles"
                ]

            summary = {

                "link_name": name,

                "collision_index": ci,

                "capsule_count": len(models),

                "coverage_percent": coverage,

                "outside_triangles": outside,

                "sum_capsule_volume_m3": float(

                    sum(
                        m["volume_m3"]
                        for m in models
                    )
                )
            }

            summaries.append(summary)

            for i, model in enumerate(models):

                capsules.append({

                    "id":
                        f"{name}_{ci:02d}_{i:02d}",

                    "link_name": name,

                    "coordinate_frame":
                        "link_local",

                    "endpoint_a_m":
                        model["a"].tolist(),

                    "endpoint_b_m":
                        model["b"].tolist(),

                    "radius_m":
                        float(model["radius"]),

                    "axis_length_m": float(

                        np.linalg.norm(
                            model["b"]
                            - model["a"]
                        )
                    ),

                    "triangle_count": int(

                        model["triangle_count"]
                    ),

                    "volume_m3":
                        model["volume_m3"],

                    "margin_m":
                        GEOMETRY_MARGIN
                })

            print(

                f"{name:10s} | "

                f"Capsules: {len(models):2d} | "

                f"Coverage: {coverage:.3f}% | "

                f"Outside triangles: {outside}"
            )

    if not capsules:

        raise RuntimeError(
            "No collision geometry found."
        )

    return capsules, summaries


# =====================================================
# 9. ROBOT SELF-COLLISION PAIRS
# =====================================================

def group_capsules(models):

    groups = {}

    for model in models:

        groups.setdefault(

            model["link_name"],

            []
        ).append(model)

    return groups


def get_link_pairs(models):

    names = sorted(

        set(
            m["link_name"]
            for m in models
        )
    )

    pairs = []

    for a, b in combinations(names, 2):

        ia = int(
            a.rsplit("_", 1)[-1]
        )

        ib = int(
            b.rsplit("_", 1)[-1]
        )

        # Retain the same 15 non-adjacent
        # link pairs as the V1 experiment.

        if abs(ia-ib) > 1:

            pairs.append((a, b))

    return pairs


def pair_clearance(
    groups,
    a,
    b
):

    minimum = np.inf

    for ma in groups[a]:

        for mb in groups[b]:

            distance = (

                re.segment_segment_distance(

                    ma["endpoint_a_m"],

                    ma["endpoint_b_m"],

                    mb["endpoint_a_m"],

                    mb["endpoint_b_m"]
                )

                - ma["radius_m"]

                - mb["radius_m"]
            )

            minimum = min(

                minimum,
                distance
            )

    return float(minimum)


# =====================================================
# 10. PYBULLET REFERENCE DISTANCE
# =====================================================

def reference_clearance(
    robot,
    link_indices,
    a,
    b
):

    contacts = p.getClosestPoints(

        robot,
        robot,

        distance=2.0,

        linkIndexA=link_indices[a],

        linkIndexB=link_indices[b]
    )

    if not contacts:

        return None

    return float(

        min(
            c[8]
            for c in contacts
        )
    )


def set_configuration(
    robot,
    joints,
    degrees
):

    q = np.deg2rad(degrees)

    for joint, value in zip(joints, q):

        info = p.getJointInfo(
            robot, joint
        )

        lower = info[8]
        upper = info[9]

        if lower <= upper:

            if not lower <= value <= upper:

                return False

    for joint, value in zip(joints, q):

        p.resetJointState(

            robot,
            joint,
            float(value)
        )

    p.performCollisionDetection()

    return True


# =====================================================
# 11. COMPARE V1 AND V2
# =====================================================

def validate_pose(
    robot,
    joints,
    link_indices,
    degrees,
    pose_name,
    capsules_v1,
    capsules_v2,
    pairs
):

    if not set_configuration(

        robot,
        joints,
        degrees
    ):

        return []

    transforms = v1.get_link_transforms(
        robot
    )

    world_v1 = v1.world_capsules(

        capsules_v1,
        transforms
    )

    world_v2 = v1.world_capsules(

        capsules_v2,
        transforms
    )

    groups_v1 = group_capsules(
        world_v1
    )

    groups_v2 = group_capsules(
        world_v2
    )

    records = []

    for a, b in pairs:

        actual = reference_clearance(

            robot,
            link_indices,
            a, b
        )

        if actual is None:

            continue

        d1 = pair_clearance(

            groups_v1,
            a, b
        )

        d2 = pair_clearance(

            groups_v2,
            a, b
        )

        records.append({

            "pose": pose_name,

            "link_a": a,

            "link_b": b,

            "v1_mm": d1*1000,

            "v2_mm": d2*1000,

            "pybullet_mm": actual*1000,

            "v1_false_positive": bool(

                d1 < 0 and actual > 0
            ),

            "v2_false_positive": bool(

                d2 < 0 and actual > 0
            ),

            "v1_false_negative": bool(

                d1 > 0 and actual < 0
            ),

            "v2_false_negative": bool(

                d2 > 0 and actual < 0
            ),

            "v2_margin_violation": bool(

                d2 < SELF_MARGIN
            )
        })

    return records


# =====================================================
# 12. STATISTICS
# =====================================================

def statistics(records):

    total = len(records)

    clear_reference = sum(

        r["pybullet_mm"] > 0

        for r in records
    )

    result = {

        "tested_pairs": total,

        "reference_clear_pairs":
            clear_reference,

        "v1_false_positives": sum(

            r["v1_false_positive"]

            for r in records
        ),

        "v2_false_positives": sum(

            r["v2_false_positive"]

            for r in records
        ),

        "v1_false_negatives": sum(

            r["v1_false_negative"]

            for r in records
        ),

        "v2_false_negatives": sum(

            r["v2_false_negative"]

            for r in records
        )
    }

    for version in ["v1", "v2"]:

        result[
            version+"_false_positive_rate"
        ] = (

            100.0

            * result[
                version+"_false_positives"
            ]

            / max(clear_reference, 1)
        )

    return result


# =====================================================
# 13. GEOMETRY COMPARISON
# =====================================================

def plot_geometry(
    old,
    new,
    clouds,
    transforms
):

    old_world = v1.world_capsules(
        old,
        transforms
    )

    new_world = v1.world_capsules(
        new,
        transforms
    )

    fig = plt.figure(

        figsize=(19, 8),

        layout="constrained"
    )

    ax1 = fig.add_subplot(
        131, projection="3d"
    )

    ax2 = fig.add_subplot(
        132, projection="3d"
    )

    ax3 = fig.add_subplot(
        133, projection="3d"
    )

    v1.draw_robot_vertices(

        ax1,
        clouds,
        transforms
    )

    v1.draw_robot_vertices(

        ax2,
        clouds,
        transforms
    )

    v1.draw_robot_vertices(

        ax3,
        clouds,
        transforms
    )

    for model in old_world:

        index = int(

            model["link_name"]
            .rsplit("_", 1)[-1]
        )

        v1.draw_capsule(

            ax2,
            model,
            v1.COLORS[index % len(v1.COLORS)],

            alpha=0.23
        )

    for model in new_world:

        index = int(

            model["link_name"]
            .rsplit("_", 1)[-1]
        )

        v1.draw_capsule(

            ax3,
            model,
            v1.COLORS[index % len(v1.COLORS)],

            alpha=0.23
        )

    titles = [

        "A. URDF Collision Mesh",

        f"B. V1 Single Capsule ({len(old)})",

        f"C. V2 Multi-Capsule ({len(new)})"
    ]

    bounds = old_world+new_world

    for ax, title in zip(

        [ax1, ax2, ax3],

        titles
    ):

        v1.setup_axis(
            ax,
            title,
            bounds
        )

    fig.suptitle(

        "NTU LCL | TM5-900 "
        "Adaptive Multi-Capsule Modeling",

        fontsize=17
    )

    fig.savefig(

        OUTPUT / "capsule_v1_v2_comparison.png",

        dpi=220,

        bbox_inches="tight"
    )

    return fig


# =====================================================
# 14. HOME DISTANCE COMPARISON
# =====================================================

def plot_distance_comparison(records):

    home = [

        r for r in records

        if r["pose"] == "home"
    ]

    home.sort(

        key=lambda r: r["v1_mm"]
    )

    names = [

        r["link_a"]+" / "+r["link_b"]

        for r in home
    ]

    y = np.arange(len(home))

    fig, ax = plt.subplots(

        figsize=(13, 10),

        layout="constrained"
    )

    ax.barh(

        y-0.25,

        [r["v1_mm"] for r in home],

        height=0.24,

        color="#cc6655",

        label="V1 Single Capsule"
    )

    ax.barh(

        y,

        [r["v2_mm"] for r in home],

        height=0.24,

        color="#547fb5",

        label="V2 Multi-Capsule"
    )

    ax.barh(

        y+0.25,

        [r["pybullet_mm"] for r in home],

        height=0.24,

        color="#659c54",

        label="PyBullet Reference"
    )

    ax.axvline(

        0,

        color="black",

        linewidth=1
    )

    ax.axvline(

        SELF_MARGIN*1000,

        color="#d89b45",

        linestyle="--",

        label="3 mm self-collision margin"
    )

    ax.set_yticks(
        y,
        names
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Model clearance (mm)"
    )

    ax.set_title(

        "NTU LCL | Self-collision "
        "Distance Comparison"
    )

    ax.grid(

        axis="x",

        alpha=0.25
    )

    ax.legend()

    fig.savefig(

        OUTPUT / "self_collision_comparison.png",

        dpi=220
    )

    return fig


# =====================================================
# 15. FALSE POSITIVE STATISTICS
# =====================================================

def plot_statistics(
    home_stats,
    all_stats
):

    fig, axes = plt.subplots(

        1, 2,

        figsize=(12, 6),

        layout="constrained"
    )

    for ax, stats, title in zip(

        axes,

        [home_stats, all_stats],

        ["Home Pose", "All Tested Poses"]
    ):

        values = [

            stats["v1_false_positive_rate"],

            stats["v2_false_positive_rate"]
        ]

        bars = ax.bar(

            ["V1", "V2"],

            values,

            color=["#cc6655", "#547fb5"]
        )

        ax.bar_label(

            bars,

            fmt="%.2f%%",

            padding=5
        )

        ax.set_ylim(

            0,

            max(10, max(values)*1.25)
        )

        ax.set_ylabel(

            "False positive rate (%)"
        )

        ax.set_title(title)

        ax.grid(

            axis="y",

            alpha=0.25
        )

    fig.suptitle(

        "NTU LCL | False-positive "
        "Collision Evaluation"
    )

    fig.savefig(

        OUTPUT / "false_positive_statistics.png",

        dpi=220
    )

    return fig


# =====================================================
# 16. EXPORT RESULTS
# =====================================================

def save_results(
    capsules,
    summaries,
    records,
    old_count,
    home_stats,
    all_stats,
    urdf
):

    result = {

        "robot": "TM5-900",

        "model_version": "V2",

        "source_urdf": str(urdf),

        "coordinate_frame": "link_local",

        "geometry_margin_m":
            GEOMETRY_MARGIN,

        "reference_self_margin_m":
            SELF_MARGIN,

        "v1_capsule_count": old_count,

        "capsule_count": len(capsules),

        "capsules": capsules,

        "link_summaries": summaries,

        "home_statistics": home_stats,

        "all_pose_statistics": all_stats,

        "adjacent_pairs_validated": False,

        "camera_attachment_validated": False,

        "motion_safety_validated": False
    }

    with open(

        OUTPUT / "robot_collision_model_v2.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            result,

            f,

            indent=4,

            allow_nan=False
        )

    if records:

        with open(

            OUTPUT / "self_collision_validation.csv",

            "w",

            newline="",

            encoding="utf-8"

        ) as f:

            writer = csv.DictWriter(

                f,

                fieldnames=list(
                    records[0].keys()
                )
            )

            writer.writeheader()

            writer.writerows(records)

    np.savez_compressed(

        OUTPUT / "robot_collision_model_v2.npz",

        link_names=np.asarray([

            m["link_name"]

            for m in capsules
        ]),

        endpoint_a=np.asarray([

            m["endpoint_a_m"]

            for m in capsules
        ]),

        endpoint_b=np.asarray([

            m["endpoint_b_m"]

            for m in capsules
        ]),

        radii=np.asarray([

            m["radius_m"]

            for m in capsules
        ])
    )


# =====================================================
# 17. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--random-tests",

        type=int,

        default=20
    )

    parser.add_argument(

        "--plot",

        action="store_true"
    )

    args = parser.parse_args()

    if args.random_tests < 0:

        parser.error(

            "--random-tests must be nonnegative"
        )

    if not args.plot:

        plt.switch_backend("Agg")

    urdf = URDF.resolve()

    OUTPUT.mkdir(

        parents=True,

        exist_ok=True
    )

    print("\n===== V1 BASELINE =====")

    old, clouds, _ = v1.build_robot_model(
        urdf
    )

    print("\n===== V2 ADAPTIVE MODEL =====")

    new, summaries = build_robot_model(
        urdf
    )

    print("\nV1 capsules:", len(old))
    print("V2 capsules:", len(new))

    client = p.connect(p.DIRECT)

    figures = []

    try:

        robot = p.loadURDF(

            str(urdf),

            useFixedBase=True,

            flags=p.URDF_USE_SELF_COLLISION
        )

        joints = [

            i for i in range(

                p.getNumJoints(robot)
            )

            if p.getJointInfo(robot, i)[2]

            == p.JOINT_REVOLUTE
        ]

        if len(joints) != 6:

            raise RuntimeError(

                "Expected six revolute joints."
            )

        link_indices = {

            p.getBodyInfo(robot)[0].decode():

                -1
        }

        for i in range(

            p.getNumJoints(robot)
        ):

            name = p.getJointInfo(

                robot, i

            )[12].decode()

            link_indices[name] = i

        pairs = get_link_pairs(old)

        poses = [

            ("home", HOME),

            ("zero", ZERO),

            ("test", TEST)
        ]

        rng = np.random.default_rng(
            RANDOM_SEED
        )

        # Random local perturbations near
        # the initial working configuration.

        for i in range(args.random_tests):

            q = HOME+rng.uniform(

                -35, 35,

                size=6
            )

            poses.append((

                f"random_{i:03d}",

                q
            ))

        records = []

        print("\n===== MULTI-POSE VALIDATION =====")

        for name, degrees in poses:

            rows = validate_pose(

                robot,

                joints,

                link_indices,

                degrees,

                name,

                old,

                new,

                pairs
            )

            records.extend(rows)

            if not rows:

                print(

                    f"{name:12s} | skipped"
                )

                continue

            stats = statistics(rows)

            print(

                f"{name:12s} | "

                f"Pairs: {len(rows):2d} | "

                f"V1 FP: "

                f"{stats['v1_false_positives']:2d} | "

                f"V2 FP: "

                f"{stats['v2_false_positives']:2d} | "

                f"V2 FN: "

                f"{stats['v2_false_negatives']:2d}",

                flush=True
            )

        home_records = [

            r for r in records

            if r["pose"] == "home"
        ]

        if not home_records:

            raise RuntimeError(

                "Home validation produced no results."
            )

        home_stats = statistics(

            home_records
        )

        all_stats = statistics(

            records
        )

        print("\n===== HOME DISTANCES =====")

        for r in sorted(

            home_records,

            key=lambda r: r["v1_mm"]
        ):

            print(

                f'{r["link_a"]} / '

                f'{r["link_b"]} | '

                f'V1: {r["v1_mm"]:8.2f} mm | '

                f'V2: {r["v2_mm"]:8.2f} mm | '

                f'Bullet: {r["pybullet_mm"]:8.2f} mm'
            )

        if not set_configuration(

            robot, joints, HOME
        ):

            raise RuntimeError(

                "Invalid home configuration."
            )

        transforms = v1.get_link_transforms(
            robot
        )

        save_results(

            new,

            summaries,

            records,

            len(old),

            home_stats,

            all_stats,

            urdf
        )

        figures.append(

            plot_geometry(

                old,

                new,

                clouds,

                transforms
            )
        )

        figures.append(

            plot_distance_comparison(

                records
            )
        )

        figures.append(

            plot_statistics(

                home_stats,

                all_stats
            )
        )

    finally:

        p.disconnect(client)

    print("\n===== FINAL RESULTS =====")

    print("V1 capsules:", len(old))

    print("V2 capsules:", len(new))

    print(

        "Outside triangles:",

        sum(

            s["outside_triangles"]

            for s in summaries
        )
    )

    print(

        "Home V1 false positives:",

        home_stats["v1_false_positives"]
    )

    print(

        "Home V2 false positives:",

        home_stats["v2_false_positives"]
    )

    print(

        "All poses V1 false positives:",

        all_stats["v1_false_positives"]
    )

    print(

        "All poses V2 false positives:",

        all_stats["v2_false_positives"]
    )

    print(

        "All poses V2 false negatives:",

        all_stats["v2_false_negatives"]
    )

    home_margin_failures = [

        r for r in home_records

        if r["v2_margin_violation"]
    ]

    print(

        "Home margin violations:",

        len(home_margin_failures)
    )

    if all_stats["v2_false_negatives"] > 0:

        print(

            "WARNING: Reference collisions missed."
        )

    elif home_margin_failures:

        print(

            "REFINEMENT REQUIRED: "

            "Home margin still violated."
        )

    else:

        print(

            "PASS: Tested home clearance "

            "and sampled collision comparison."
        )

    print(

        "Results:",

        OUTPUT.resolve()
    )

    print(

        "Sampled validation only. "

        "Not a motion safety certificate."
    )

    if args.plot:

        plt.show()

    for fig in figures:

        plt.close(fig)


if __name__ == "__main__":

    main()
