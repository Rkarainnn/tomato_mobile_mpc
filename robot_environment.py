
import argparse
import json
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import pybullet as p
import matplotlib.pyplot as plt

from matplotlib.patches import Patch

import robot_collision_model as rcm
import environment_model as env


# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT = Path("results/active_scan_v2")

ROBOT_MODEL = Path(
    "results/robot_collision_model/"
    "robot_collision_model.json"
)

HOME_DEG = [0, -45, 90, 0, 45, 0]

SAFETY_MARGIN = 0.020
LOCAL_DISTANCE = 0.150

STATE_NAMES = {
    0: "Unknown",
    1: "Observed Free",
    2: "Soft",
    3: "Tomato",
    4: "Unclassified",
    5: "Rigid",
    6: "Ground",
    7: "Prior Candidate"
}


# =====================================================
# 2. LOAD ENVIRONMENT
# =====================================================

def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_source():

    folders = []

    for scan in ROOT.glob("scan_*"):

        source = scan / "tomato_model_13_views"

        required = [
            source / "semantic_map.npz",
            source / "tomato_models.json",
            source / "rigid_geometry/rigid_models.json",
            source / "soft_geometry/soft_models.json",
            source / "integrated_environment_v2/environment_model.json",
            scan / "prior_occupancy_13_views_10mm/prior_occupancy_map.npz"
        ]

        if all(path.is_file() for path in required):

            folders.append(source)

    if not folders:

        raise FileNotFoundError(
            "No complete integrated experiment found."
        )

    return max(
        folders,
        key=lambda folder: folder.parent.name
    )


# =====================================================
# 3. BASIC DISTANCE FUNCTIONS
# =====================================================

def point_segment_distance(point, a, b):

    point = np.asarray(point, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    direction = b-a

    length2 = direction @ direction

    if length2 < 1e-14:

        return float(
            np.linalg.norm(point-a)
        )

    t = (
        (point-a) @ direction
        / length2
    )

    t = np.clip(t, 0.0, 1.0)

    closest = a+t*direction

    return float(
        np.linalg.norm(point-closest)
    )


def segment_segment_distance(a, b, c, d):

    a, b, c, d = [
        np.asarray(x, dtype=float)
        for x in [a, b, c, d]
    ]

    u = b-a
    v = d-c
    w = a-c

    uu = u @ u
    vv = v @ v
    uv = u @ v

    # Boundary solutions

    distances = [
        point_segment_distance(a, c, d),
        point_segment_distance(b, c, d),
        point_segment_distance(c, a, b),
        point_segment_distance(d, a, b)
    ]

    # Interior solution

    determinant = uu*vv-uv*uv

    if determinant > 1e-14*uu*vv:

        uw = u @ w
        vw = v @ w

        s = (
            uv*vw-vv*uw
        ) / determinant

        t = (
            uu*vw-uv*uw
        ) / determinant

        if 0 <= s <= 1 and 0 <= t <= 1:

            distances.append(
                np.linalg.norm(
                    a+s*u-c-t*v
                )
            )

    return float(min(distances))


def capsule_distance(robot, obstacle):

    distance = segment_segment_distance(
        robot["endpoint_a_m"],
        robot["endpoint_b_m"],
        obstacle["endpoint_a_m"],
        obstacle["endpoint_b_m"]
    )

    return (
        distance
        - robot["radius_m"]
        - obstacle["collision_radius_m"]
    )


# =====================================================
# 4. CAPSULE TO TOMATO
# =====================================================

def tomato_distance(robot, tomato):

    center = np.asarray(
        tomato["center_m"]
    )

    # Conservative bounding sphere.

    radius = max(
        tomato["semi_axes_m"]
    )

    distance = point_segment_distance(
        center,
        robot["endpoint_a_m"],
        robot["endpoint_b_m"]
    )

    return (
        distance
        - robot["radius_m"]
        - radius
    )


# =====================================================
# 5. EXACT SEGMENT TO AABB DISTANCE
# =====================================================

def segment_aabb_distance(a, b, lower, upper):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    direction = b-a

    # Divide the segment at box-plane crossings.

    knots = [0.0, 1.0]

    for axis in range(3):

        if abs(direction[axis]) < 1e-14:
            continue

        for boundary in [
            lower[axis],
            upper[axis]
        ]:

            t = (
                boundary-a[axis]
            ) / direction[axis]

            if 0.0 < t < 1.0:

                knots.append(float(t))

    knots = sorted(set(knots))

    def squared_distance(t):

        point = a+t*direction

        closest = np.clip(
            point,
            lower,
            upper
        )

        difference = point-closest

        return float(
            difference @ difference
        )

    best = min(
        squared_distance(t)
        for t in knots
    )

    # Each interval has a quadratic distance.

    for left, right in zip(
        knots[:-1],
        knots[1:]
    ):

        middle = (left+right)/2

        point = a+middle*direction

        below = point < lower
        above = point > upper

        active = below | above

        if not np.any(active):

            return 0.0

        boundary = np.where(
            below,
            lower,
            upper
        )

        k = direction[active]

        offset = (
            a[active]
            - boundary[active]
        )

        denominator = k @ k

        if denominator > 1e-14:

            optimum = np.clip(
                -(k @ offset)/denominator,
                left,
                right
            )

            best = min(
                best,
                squared_distance(optimum)
            )

    return float(
        np.sqrt(max(best, 0.0))
    )


def capsule_box_distance(robot, box):

    center = np.asarray(
        box["center_m"]
    )

    half = np.asarray(
        box["half_extents_m"]
    )

    distance = segment_aabb_distance(
        robot["endpoint_a_m"],
        robot["endpoint_b_m"],
        center-half,
        center+half
    )

    return distance-robot["radius_m"]


# =====================================================
# 6. ANALYTIC UNIT TESTS
# =====================================================

def test_distance_functions():

    assert np.isclose(

        segment_segment_distance(
            [0, 0, 0], [1, 0, 0],
            [0, 1, 0], [1, 1, 0]
        ),

        1.0
    )

    assert np.isclose(

        segment_segment_distance(
            [-1, 0, 0], [1, 0, 0],
            [0, -1, 0], [0, 1, 0]
        ),

        0.0
    )

    assert np.isclose(

        segment_segment_distance(
            [0, 0, 0], [0, 0, 0],
            [2, 0, 0], [3, 0, 0]
        ),

        2.0
    )

    assert np.isclose(

        segment_aabb_distance(
            [-2, 0, 0], [2, 0, 0],
            [-1, -1, -1], [1, 1, 1]
        ),

        0.0
    )

    assert np.isclose(

        segment_aabb_distance(
            [-2, 2, 0], [2, 2, 0],
            [-1, -1, -1], [1, 1, 1]
        ),

        1.0
    )

    print("Analytic distance tests: PASS")


# =====================================================
# 7. DISTANCE RECORD
# =====================================================

def make_record(
    link,
    obstacle,
    category,
    distance
):

    return {
        "link": link,
        "obstacle": obstacle,
        "category": category,
        "distance_m": float(distance),
        "distance_mm": float(distance*1000),
        "status": (
            "OVERLAP"
            if distance < 0
            else "NEAR"
            if distance < SAFETY_MARGIN
            else "CLEAR"
        )
    }


# =====================================================
# 8. ROBOT-ENVIRONMENT DISTANCES
# =====================================================

def calculate_distances(
    robot_models,
    environment
):

    records = []

    for robot in robot_models:

        link = robot["link_name"]

        for obstacle in environment[
            "rigid_capsules"
        ]:

            distance = capsule_distance(
                robot,
                obstacle
            )

            records.append(
                make_record(
                    link,
                    obstacle["id"],
                    "Rigid",
                    distance
                )
            )

        for tomato in environment[
            "tomatoes"
        ]:

            distance = tomato_distance(
                robot,
                tomato
            )

            records.append(
                make_record(
                    link,
                    tomato["id"],
                    "Tomato",
                    distance
                )
            )

        for box in environment.get(
            "unresolved_rigid_boxes", []
        ):

            distance = capsule_box_distance(
                robot,
                box
            )

            records.append(
                make_record(
                    link,
                    box["id"],
                    "Rigid fallback",
                    distance
                )
            )

        for leaf in environment[
            "soft_regions"
        ]:

            distance = capsule_box_distance(
                robot,
                leaf
            )

            record = make_record(
                link,
                leaf["id"],
                "Soft",
                distance
            )

            record["stiffness_N_per_m"] = (
                leaf["stiffness_N_per_m"]
            )

            # Geometric overlap proxy only.
            # Not calibrated physical deformation.

            overlap = max(
                -distance,
                0.0
            )

            record["overlap_proxy_m"] = (
                overlap
            )

            record["force_proxy_N"] = (
                overlap
                * leaf["stiffness_N_per_m"]
            )

            records.append(record)

    return records


# =====================================================
# 9. SELF-COLLISION DISTANCES
# =====================================================

def calculate_self_collision(
    robot_models
):

    records = []

    for i, a in enumerate(robot_models):

        for b in robot_models[i+1:]:

            link_a = a["link_name"]
            link_b = b["link_name"]

            # Specific to current TM5 link names.
            # Adjacent joints share geometry.

            index_a = int(
                link_a.rsplit("_", 1)[-1]
            )

            index_b = int(
                link_b.rsplit("_", 1)[-1]
            )

            if abs(index_a-index_b) <= 1:

                continue

            distance = (

                segment_segment_distance(
                    a["endpoint_a_m"],
                    a["endpoint_b_m"],
                    b["endpoint_a_m"],
                    b["endpoint_b_m"]
                )

                - a["radius_m"]
                - b["radius_m"]
            )

            records.append(

                make_record(
                    link_a,
                    link_b,
                    "Self",
                    distance
                )
            )

    return records


# =====================================================
# 10. OCCUPANCY GRID INTERSECTION
# =====================================================

def query_capsule_occupancy(
    model,
    states,
    origin,
    resolution
):

    a = np.asarray(
        model["endpoint_a_m"]
    )

    b = np.asarray(
        model["endpoint_b_m"]
    )

    radius = float(
        model["radius_m"]
    )

    # Include all potentially intersecting voxels.
    # Bounding-sphere inflation is conservative.

    voxel_radius = (
        np.sqrt(3)*resolution/2
    )

    expanded_radius = (
        radius+voxel_radius
    )

    lower = np.minimum(a, b)-radius
    upper = np.maximum(a, b)+radius

    map_upper = (
        origin
        + np.asarray(states.shape)
        * resolution
    )

    outside = bool(

        np.any(lower < origin-1e-9)

        or np.any(upper > map_upper+1e-9)
    )

    lo = np.floor(
        (lower-origin)/resolution
    ).astype(int)

    hi = np.floor(
        (upper-origin)/resolution
    ).astype(int)

    lo = np.maximum(lo, 0)

    hi = np.minimum(
        hi,
        np.asarray(states.shape)-1
    )

    result = {

        "link": model["link_name"],

        "outside_map": outside,

        "counts": {
            name: 0
            for name in STATE_NAMES.values()
        }
    }

    if np.any(hi < lo):

        return result

    grid = np.meshgrid(

        np.arange(lo[0], hi[0]+1),

        np.arange(lo[1], hi[1]+1),

        np.arange(lo[2], hi[2]+1),

        indexing="ij"
    )

    ijk = np.column_stack([
        item.ravel()
        for item in grid
    ])

    centers = (
        origin
        + (ijk+0.5)*resolution
    )

    direction = b-a

    length2 = direction @ direction

    if length2 < 1e-14:

        distances = np.linalg.norm(
            centers-a,
            axis=1
        )

    else:

        t = np.clip(

            (centers-a) @ direction
            / length2,

            0.0,
            1.0
        )

        closest = (
            a+t[:, None]*direction
        )

        distances = np.linalg.norm(
            centers-closest,
            axis=1
        )

    ijk = ijk[
        distances <= expanded_radius
    ]

    values = states[
        tuple(ijk.T)
    ]

    result["counts"] = {

        name: int(
            np.count_nonzero(values == state)
        )

        for state, name
        in STATE_NAMES.items()
    }

    return result


# =====================================================
# 11. VISUALIZATION
# =====================================================

def plot_scene(
    output,
    robot_models,
    clouds,
    transforms,
    points,
    labels,
    tomato,
    rigid,
    soft,
    degrees
):

    fig = plt.figure(
        figsize=(17, 9),
        layout="constrained"
    )

    views = [
        ("Perspective", 20, 145),
        ("Top / depth view", 85, 180)
    ]

    for i, (title, elev, azim) in enumerate(
        views
    ):

        ax = fig.add_subplot(
            1, 2, i+1,
            projection="3d"
        )

        # Reuse existing environment renderer.

        env.draw_integrated(
            ax,
            points,
            labels,
            tomato,
            rigid,
            soft
        )

        rcm.draw_robot_vertices(
            ax,
            clouds,
            transforms
        )

        for j, model in enumerate(
            robot_models
        ):

            rcm.draw_capsule(
                ax,
                model,
                rcm.COLORS[
                    j % len(rcm.COLORS)
                ],
                alpha=0.30
            )

        ax.set_xlim(-0.85, 1.15)
        ax.set_ylim(-0.70, 0.70)
        ax.set_zlim(-0.10, 1.40)

        ax.set_box_aspect(
            [2.0, 1.4, 1.5]
        )

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

        ax.view_init(
            elev=elev,
            azim=azim
        )

        ax.set_proj_type("ortho")

        ax.set_title(title)

    fig.suptitle(

        "NTU LCL | TM5-900 "
        "Integrated Robot and Environment\n"

        f"Joint configuration: {degrees} deg",

        fontsize=16
    )

    fig.savefig(

        output / "robot_environment.png",

        dpi=220,

        bbox_inches="tight"
    )

    return fig


# =====================================================
# 12. DISTANCE STATISTICS
# =====================================================

def plot_distances(
    records,
    output
):

    categories = [

        "Rigid",
        "Tomato",
        "Soft",
        "Self"
    ]

    fig, axes = plt.subplots(

        2, 2,

        figsize=(15, 10),

        layout="constrained"
    )

    for ax, category in zip(
        axes.ravel(),
        categories
    ):

        selected = [

            record for record in records

            if record["category"] == category
        ]

        selected.sort(
            key=lambda r: r["distance_m"]
        )

        selected = selected[:10]

        names = [

            f'{r["link"]} / {r["obstacle"]}'

            for r in selected
        ]

        distances = [

            r["distance_mm"]

            for r in selected
        ]

        colors = [

            "#d43d32"
            if distance < 0

            else "#d89b45"
            if distance < SAFETY_MARGIN*1000

            else "#659c54"

            for distance in distances
        ]

        ax.barh(
            names,
            distances,
            color=colors
        )

        ax.axvline(
            0,
            color="black",
            linewidth=1
        )

        ax.axvline(

            SAFETY_MARGIN*1000,

            color="#d89b45",

            linestyle="--",

            label="20 mm reference margin"
        )

        ax.invert_yaxis()

        ax.set_title(
            f"{category}: closest pairs"
        )

        ax.set_xlabel(
            "Model clearance (mm)"
        )

        ax.grid(
            axis="x",
            alpha=0.25
        )

        ax.legend(fontsize=8)

    fig.suptitle(
        "NTU LCL | Collision Distance Analysis",
        fontsize=17
    )

    fig.savefig(

        output / "collision_distances.png",

        dpi=220,

        bbox_inches="tight"
    )

    return fig


# =====================================================
# 13. DISTANCE MATRIX
# =====================================================

def plot_rigid_matrix(
    records,
    output
):

    selected = [

        r for r in records

        if r["category"] == "Rigid"
    ]

    if not selected:
        return None

    links = list(dict.fromkeys(

        r["link"] for r in selected
    ))

    obstacles = list(dict.fromkeys(

        r["obstacle"] for r in selected
    ))

    matrix = np.full(
        (len(links), len(obstacles)),
        np.nan
    )

    for r in selected:

        i = links.index(r["link"])

        j = obstacles.index(r["obstacle"])

        old = matrix[i, j]

        matrix[i, j] = (

            r["distance_mm"]

            if np.isnan(old)

            else min(old, r["distance_mm"])
        )

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    image = ax.imshow(
        matrix,
        cmap="RdYlGn"
    )

    ax.set_xticks(
        np.arange(len(obstacles)),
        obstacles
    )

    ax.set_yticks(
        np.arange(len(links)),
        links
    )

    for i in range(len(links)):

        for j in range(len(obstacles)):

            ax.text(
                j, i,

                f"{matrix[i, j]:.0f}",

                ha="center",

                va="center",

                fontsize=8
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Clearance (mm)"
    )

    ax.set_title(
        "Robot Link / Rigid Obstacle Distance Matrix"
    )

    ax.set_xlabel("Rigid capsule")
    ax.set_ylabel("Robot link")

    fig.tight_layout()

    fig.savefig(

        output / "rigid_distance_matrix.png",

        dpi=220
    )

    return fig


# =====================================================
# 14. SAVE RESULTS
# =====================================================

def save_results(
    output,
    records,
    occupancy,
    source,
    degrees
):

    local = [

        r for r in records

        if r["distance_m"] <= LOCAL_DISTANCE
    ]

    records = sorted(
        records,
        key=lambda r: r["distance_m"]
    )

    local = sorted(
        local,
        key=lambda r: r["distance_m"]
    )

    result = {

        "coordinate_frame": "robot_base",

        "source": str(source.resolve()),

        "joint_angles_deg": degrees,

        "safety_margin_m": SAFETY_MARGIN,

        "local_distance_m": LOCAL_DISTANCE,

        "total_pairs": len(records),

        "local_pairs": len(local),

        "distance_records": records,

        "local_records": local,

        "occupancy_checks": occupancy,

        "prior_verified": False,

        "camera_attachment_validated": False,

        "motion_validated": False,

        "physical_contact_calibrated": False
    }

    with open(

        output / "collision_analysis.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(
            result,
            f,
            indent=4,
            allow_nan=False
        )

    with open(

        output / "collision_distances.csv",

        "w",

        newline="",

        encoding="utf-8"

    ) as f:

        fields = [

            "link",
            "obstacle",
            "category",
            "distance_m",
            "distance_mm",
            "status",
            "stiffness_N_per_m",
            "overlap_proxy_m",
            "force_proxy_N"
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(records)

    print("\n===== DISTANCE SUMMARY =====")

    print("Total pairs:", len(records))

    print(
        "Local pairs within 150 mm:",
        len(local)
    )

    print("\n===== CLOSEST PAIRS =====")

    for category in [

        "Rigid",
        "Tomato",
        "Soft",
        "Rigid fallback",
        "Self"
    ]:

        matches = [

            r for r in records

            if r["category"] == category
        ]

        if not matches:
            continue

        nearest = matches[0]

        print(

            f"{category:16s} | "

            f'{nearest["link"]} / '

            f'{nearest["obstacle"]} | '

            f'{nearest["distance_mm"]:.2f} mm | '

            f'{nearest["status"]}'
        )


# =====================================================
# 15. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--q",

        nargs=6,

        type=float,

        default=HOME_DEG
    )

    parser.add_argument(

        "--plot",

        action="store_true"
    )

    args = parser.parse_args()

    if not args.plot:

        plt.switch_backend("Agg")

    test_distance_functions()

    source = find_source()

    output = source / "robot_environment"

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    robot_data = load_json(
        ROBOT_MODEL
    )

    environment = load_json(

        source

        / "integrated_environment_v2"

        / "environment_model.json"
    )

    points, labels, tomato, rigid, soft = (
        env.load_environment(source)
    )

    prior_path = (

        source.parent

        / "prior_occupancy_13_views_10mm"

        / "prior_occupancy_map.npz"
    )

    with np.load(
        prior_path,
        allow_pickle=False
    ) as data:

        states = data["states"].copy()

        origin = data["origin"].copy()

        resolution = float(
            data["resolution"].item()
        )

        if str(
            data["coordinate_frame"].item()
        ) != "robot_base":

            raise ValueError(
                "Occupancy coordinate frame mismatch."
            )

    if environment.get(
        "coordinate_frame"
    ) != "robot_base":

        raise ValueError(
            "Environment frame mismatch."
        )

    urdf = Path(
        robot_data["source_urdf"]
    )

    capsules, clouds, _ = (
        rcm.build_robot_model(urdf)
    )

    client = p.connect(p.DIRECT)

    try:

        robot = p.loadURDF(

            str(urdf),

            basePosition=[0, 0, 0],

            useFixedBase=True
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

        for joint, q in zip(

            joints,

            np.deg2rad(args.q)
        ):

            info = p.getJointInfo(
                robot,
                joint
            )

            lower = info[8]
            upper = info[9]

            if lower <= upper:

                if not lower <= q <= upper:

                    raise ValueError(
                        f"Joint {joint} outside limits."
                    )

            p.resetJointState(
                robot,
                joint,
                float(q)
            )

        p.performCollisionDetection()

        transforms = (
            rcm.get_link_transforms(robot)
        )

        robot_models = (
            rcm.world_capsules(
                capsules,
                transforms
            )
        )

        print("\n===== ROBOT ENVIRONMENT =====")

        print("Source:", source.resolve())

        print("Joint angles:", args.q)

        print(
            "Robot capsules:",
            len(robot_models)
        )

        start = perf_counter()

        records = calculate_distances(
            robot_models,
            environment
        )

        records.extend(
            calculate_self_collision(
                robot_models
            )
        )

        print(

            "Geometry distance time:",

            round(
                perf_counter()-start,
                4
            ),

            "s"
        )

        occupancy = []

        print("\n===== OCCUPANCY CHECK =====")

        for model in robot_models:

            result = query_capsule_occupancy(
                model,
                states,
                origin,
                resolution
            )

            occupancy.append(result)

            counts = result["counts"]

            print(

                result["link"],

                "| Unknown:", counts["Unknown"],

                "| Prior:", counts["Prior Candidate"],

                "| Unclassified:", counts["Unclassified"],

                "| Rigid:", counts["Rigid"],

                "| Ground:", counts["Ground"],

                "| Outside:", result["outside_map"]
            )

        save_results(

            output,

            records,

            occupancy,

            source,

            list(args.q)
        )

        figures = [

            plot_scene(

                output,

                robot_models,

                clouds,

                transforms,

                points,

                labels,

                tomato,

                rigid,

                soft,

                args.q
            ),

            plot_distances(
                records,
                output
            ),

            plot_rigid_matrix(
                records,
                output
            )
        ]

    finally:

        p.disconnect(client)

    print("\n===== EXPORT COMPLETE =====")

    print("Results:", output.resolve())

    print(
        "Static simulation analysis only."
    )

    print(
        "Prior candidates remain unverified."
    )

    if args.plot:

        plt.show()

    for figure in figures:

        if figure is not None:

            plt.close(figure)


if __name__ == "__main__":

    main()
