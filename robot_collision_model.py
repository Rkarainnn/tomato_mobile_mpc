
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pybullet as p
import trimesh
import matplotlib.pyplot as plt

from scipy.spatial.transform import Rotation


# =====================================================
# 1. CONFIGURATION
# =====================================================

URDF_PATH = (
    Path.home()
    / "tm5_slam/models/tm5-900_fixed.urdf"
)

OUTPUT = Path(
    "results/robot_collision_model"
)

CAPSULE_MARGIN = 0.005

HOME_DEG = [
    0, -45, 90, 0, 45, 0
]

COLORS = [
    "#547fb5",
    "#d89b45",
    "#659c54",
    "#987eb5",
    "#4b9ca6",
    "#c86b5c",
    "#84919e"
]


# =====================================================
# 2. URDF UTILITIES
# =====================================================

def parse_vector(text, default):

    if text is None:

        return np.asarray(
            default,
            dtype=float
        )

    return np.asarray(
        text.split(),
        dtype=float
    )


def origin_transform(element):

    T = np.eye(4)

    if element is None:
        return T

    xyz = parse_vector(
        element.get("xyz"),
        [0, 0, 0]
    )

    rpy = parse_vector(
        element.get("rpy"),
        [0, 0, 0]
    )

    T[:3, :3] = (
        Rotation.from_euler(
            "xyz",
            rpy
        ).as_matrix()
    )

    T[:3, 3] = xyz

    return T


def transform_points(points, T):

    return (
        points @ T[:3, :3].T
        + T[:3, 3]
    )


# =====================================================
# 3. RESOLVE MESH PATH
# =====================================================

def resolve_mesh(filename, urdf):

    if filename.startswith("file://"):

        filename = filename[7:]

    if filename.startswith("package://"):

        relative = filename[
            len("package://"):
        ]

        package, _, remainder = (
            relative.partition("/")
        )

        roots = [
            Path.home() / "tmr_ros2",
            Path.home() / "tmr_ws/src",
            Path.home() / "tm5_slam",
            urdf.parent
        ]

        for root in roots:

            if not root.exists():
                continue

            direct = (
                root / package / remainder
            )

            if direct.is_file():
                return direct.resolve()

            for folder in root.rglob(package):

                candidate = (
                    folder / remainder
                )

                if candidate.is_file():

                    return candidate.resolve()

        raise FileNotFoundError(filename)

    path = Path(filename).expanduser()

    if path.is_absolute():

        if path.is_file():
            return path

        raise FileNotFoundError(path)

    path = urdf.parent / path

    if path.is_file():

        return path.resolve()

    raise FileNotFoundError(path)


# =====================================================
# 4. LOAD COLLISION GEOMETRY
# =====================================================

def load_collision_geometry(
    collision,
    urdf
):

    geometry = collision.find("geometry")

    if geometry is None:

        raise ValueError(
            "Collision has no geometry."
        )

    mesh_element = geometry.find("mesh")
    box_element = geometry.find("box")
    cylinder_element = geometry.find("cylinder")
    sphere_element = geometry.find("sphere")

    extra_margin = 0.0

    if mesh_element is not None:

        mesh_path = resolve_mesh(
            mesh_element.get("filename"),
            urdf
        )

        mesh = trimesh.load(
            str(mesh_path),
            force="mesh",
            process=False
        )

        scale = parse_vector(
            mesh_element.get("scale"),
            [1, 1, 1]
        )

        vertices = (
            np.asarray(mesh.vertices)
            * scale
        )

        geometry_type = "mesh"

    elif box_element is not None:

        size = parse_vector(
            box_element.get("size"),
            [0, 0, 0]
        )

        mesh = trimesh.creation.box(
            extents=size
        )

        vertices = np.asarray(
            mesh.vertices
        )

        geometry_type = "box"

    elif cylinder_element is not None:

        radius = float(
            cylinder_element.get("radius")
        )

        length = float(
            cylinder_element.get("length")
        )

        mesh = trimesh.creation.cylinder(
            radius=radius,
            height=length,
            sections=64
        )

        vertices = np.asarray(
            mesh.vertices
        )

        # Covers the circular boundary between
        # tessellated cylinder vertices.
        extra_margin = (
            radius
            * (1 - np.cos(np.pi / 64))
        )

        geometry_type = "cylinder"

    elif sphere_element is not None:

        radius = float(
            sphere_element.get("radius")
        )

        mesh = trimesh.creation.icosphere(
            subdivisions=3,
            radius=radius
        )

        vertices = np.asarray(
            mesh.vertices
        )

        # Use the exact analytic sphere later.
        geometry_type = "sphere"

    else:

        raise ValueError(
            "Unsupported collision geometry."
        )

    T = origin_transform(
        collision.find("origin")
    )

    vertices = transform_points(
        vertices,
        T
    )

    if len(vertices) == 0:

        raise ValueError(
            "Empty collision geometry."
        )

    if not np.isfinite(vertices).all():

        raise ValueError(
            "Invalid collision vertices."
        )

    return (
        vertices,
        geometry_type,
        extra_margin
    )


# =====================================================
# 5. POINT-TO-SEGMENT DISTANCE
# =====================================================

def point_segment_distance(
    points,
    a,
    b
):

    points = np.asarray(points)

    direction = b - a

    length_squared = (
        direction @ direction
    )

    if length_squared < 1e-12:

        return np.linalg.norm(
            points - a,
            axis=1
        )

    t = (
        (points - a) @ direction
        / length_squared
    )

    t = np.clip(t, 0.0, 1.0)

    closest = (
        a + t[:, None] * direction
    )

    return np.linalg.norm(
        points - closest,
        axis=1
    )


# =====================================================
# 6. PCA CAPSULE FITTING
# =====================================================

def fit_capsule(vertices, extra_margin=0.0):

    center = vertices.mean(axis=0)

    centered = vertices - center

    covariance = (
        centered.T @ centered
        / max(len(vertices), 1)
    )

    eigenvalues, eigenvectors = (
        np.linalg.eigh(covariance)
    )

    axis = eigenvectors[
        :, np.argmax(eigenvalues)
    ]

    projection = centered @ axis

    a = (
        center
        + projection.min() * axis
    )

    b = (
        center
        + projection.max() * axis
    )

    distances = point_segment_distance(
        vertices,
        a,
        b
    )

    radius = (
        float(distances.max())
        + CAPSULE_MARGIN
        + extra_margin
    )

    return a, b, radius


# =====================================================
# 7. BUILD ALL LINK CAPSULES
# =====================================================

def build_robot_model(urdf):

    root = ET.parse(urdf).getroot()

    capsules = []
    clouds = {}
    empty_links = []

    print("\n===== LINK COLLISION MODEL =====")

    for link in root.findall("link"):

        name = link.get("name")

        collisions = link.findall(
            "collision"
        )

        if not collisions:

            empty_links.append(name)
            continue

        clouds[name] = []

        for i, collision in enumerate(
            collisions
        ):

            (
                vertices,
                geometry_type,
                extra_margin

            ) = load_collision_geometry(
                collision,
                urdf
            )

            if geometry_type == "sphere":

                T = origin_transform(
                    collision.find("origin")
                )

                a = T[:3, 3].copy()
                b = a.copy()

                radius = float(
                    collision.find(
                        "geometry/sphere"
                    ).get("radius")
                ) + CAPSULE_MARGIN

            else:

                a, b, radius = fit_capsule(
                    vertices,
                    extra_margin
                )

            distances = (
                point_segment_distance(
                    vertices,
                    a,
                    b
                )
            )

            inside = (
                distances <= radius + 1e-9
            )

            coverage = float(
                np.mean(inside)
                * 100.0
            )

            outside = int(
                np.count_nonzero(~inside)
            )

            clearance = float(
                radius - distances.max()
            )

            model = {

                "id": f"{name}_{i:02d}",

                "link_name": name,

                "geometry_source":
                    geometry_type,

                "coordinate_frame":
                    "link_local",

                "endpoint_a_m":
                    a.tolist(),

                "endpoint_b_m":
                    b.tolist(),

                "radius_m":
                    radius,

                "axis_length_m":
                    float(
                        np.linalg.norm(b-a)
                    ),

                "vertex_count":
                    int(len(vertices)),

                "coverage_percent":
                    coverage,

                "outside_vertices":
                    outside,

                "minimum_vertex_clearance_m":
                    clearance,

                "margin_m":
                    CAPSULE_MARGIN
            }

            capsules.append(model)

            clouds[name].append(vertices)

            print(
                f"{name:20s} | "
                f"R={radius*1000:7.2f} mm | "
                f"Coverage={coverage:7.3f}% | "
                f"Outside={outside}"
            )

    if not capsules:

        raise RuntimeError(
            "No robot collision capsules."
        )

    if any(
        m["outside_vertices"] > 0
        for m in capsules
    ):

        raise RuntimeError(
            "Capsule coverage test failed."
        )

    print("\nLinks without collision geometry:")

    for name in empty_links:

        print(" -", name)

    return capsules, clouds, empty_links


# =====================================================
# 8. FORWARD KINEMATICS
# =====================================================

def get_link_transforms(robot):

    transforms = {}

    base_name = (
        p.getBodyInfo(robot)[0]
        .decode("utf-8")
    )

    pos, orn = (
        p.getBasePositionAndOrientation(
            robot
        )
    )

    dynamics = p.getDynamicsInfo(
        robot,
        -1
    )

    local_pos = dynamics[3]
    local_orn = dynamics[4]

    inv_pos, inv_orn = (
        p.invertTransform(
            local_pos,
            local_orn
        )
    )

    link_pos, link_orn = (
        p.multiplyTransforms(
            pos,
            orn,
            inv_pos,
            inv_orn
        )
    )

    T = np.eye(4)

    T[:3, :3] = np.asarray(
        p.getMatrixFromQuaternion(
            link_orn
        )
    ).reshape(3, 3)

    T[:3, 3] = link_pos

    transforms[base_name] = T

    for i in range(
        p.getNumJoints(robot)
    ):

        info = p.getJointInfo(
            robot,
            i
        )

        link_name = info[12].decode(
            "utf-8"
        )

        state = p.getLinkState(
            robot,
            i,
            computeForwardKinematics=True
        )

        position = state[4]
        orientation = state[5]

        T = np.eye(4)

        T[:3, :3] = np.asarray(
            p.getMatrixFromQuaternion(
                orientation
            )
        ).reshape(3, 3)

        T[:3, 3] = position

        transforms[link_name] = T

    return transforms


# =====================================================
# 9. TRANSFORM CAPSULES TO WORLD
# =====================================================

def world_capsules(
    capsules,
    transforms
):

    results = []

    for model in capsules:

        name = model["link_name"]

        if name not in transforms:

            raise KeyError(
                f"Missing FK for {name}"
            )

        T = transforms[name]

        endpoints = np.asarray([
            model["endpoint_a_m"],
            model["endpoint_b_m"]
        ])

        endpoints = transform_points(
            endpoints,
            T
        )

        results.append({

            "id": model["id"],

            "link_name": name,

            "endpoint_a_m":
                endpoints[0].tolist(),

            "endpoint_b_m":
                endpoints[1].tolist(),

            "radius_m":
                model["radius_m"]
        })

    return results


# =====================================================
# 10. CAPSULE SURFACE VISUALIZATION
# =====================================================

def draw_sphere(
    ax,
    center,
    radius,
    color,
    alpha
):

    u, v = np.meshgrid(
        np.linspace(0, 2*np.pi, 32),
        np.linspace(0, np.pi, 20)
    )

    x = (
        center[0]
        + radius*np.cos(u)*np.sin(v)
    )

    y = (
        center[1]
        + radius*np.sin(u)*np.sin(v)
    )

    z = (
        center[2]
        + radius*np.cos(v)
    )

    ax.plot_surface(
        x, y, z,

        color=color,
        alpha=alpha,
        linewidth=0,
        shade=True
    )


def draw_capsule(
    ax,
    model,
    color,
    alpha=0.35
):

    a = np.asarray(
        model["endpoint_a_m"]
    )

    b = np.asarray(
        model["endpoint_b_m"]
    )

    radius = model["radius_m"]

    direction = b-a

    length = np.linalg.norm(
        direction
    )

    if length < 1e-9:

        draw_sphere(
            ax, a, radius, color, alpha
        )

        return

    direction /= length

    reference = np.array([
        0., 0., 1.
    ])

    if abs(direction @ reference) > 0.9:

        reference = np.array([
            1., 0., 0.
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

    t, theta = np.meshgrid(
        np.linspace(0, length, 20),
        np.linspace(0, 2*np.pi, 32)
    )

    surface = (

        a
        + t[..., None]*direction

        + radius
        * np.cos(theta)[..., None]*u

        + radius
        * np.sin(theta)[..., None]*v
    )

    ax.plot_surface(

        surface[..., 0],
        surface[..., 1],
        surface[..., 2],

        color=color,

        alpha=alpha,

        linewidth=0
    )

    for center in [a, b]:

        draw_sphere(
            ax,
            center,
            radius,
            color,
            alpha
        )

    ax.plot(

        [a[0], b[0]],
        [a[1], b[1]],
        [a[2], b[2]],

        color=color,

        linestyle="--",

        linewidth=1.5
    )


# =====================================================
# 11. DRAW ORIGINAL MESH VERTICES
# =====================================================

def draw_robot_vertices(
    ax,
    clouds,
    transforms
):

    rng = np.random.default_rng(21)

    for name, parts in clouds.items():

        vertices = np.vstack(parts)

        if len(vertices) > 15000:

            indices = rng.choice(
                len(vertices),
                15000,
                replace=False
            )

            vertices = vertices[indices]

        vertices = transform_points(
            vertices,
            transforms[name]
        )

        ax.scatter(

            vertices[:, 0],
            vertices[:, 1],
            vertices[:, 2],

            c="#626e79",

            s=1.3,

            alpha=0.65,

            depthshade=False
        )


# =====================================================
# 12. AXIS SETTINGS
# =====================================================

def setup_axis(ax, title, models):

    lower = np.min([

        np.minimum(
            m["endpoint_a_m"],
            m["endpoint_b_m"]
        ) - m["radius_m"]

        for m in models

    ], axis=0) - 0.03

    upper = np.max([

        np.maximum(
            m["endpoint_a_m"],
            m["endpoint_b_m"]
        ) + m["radius_m"]

        for m in models

    ], axis=0) + 0.03

    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_zlim(lower[2], upper[2])

    ax.set_box_aspect(
        upper-lower
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.set_title(title)

    ax.view_init(
        elev=20,
        azim=-145
    )


# =====================================================
# 13. ROBOT COMPARISON FIGURE
# =====================================================

def plot_comparison(
    clouds,
    transforms,
    models,
    output,
    name
):

    fig = plt.figure(
        figsize=(19, 7),

        layout="constrained"
    )

    ax1 = fig.add_subplot(
        131,
        projection="3d"
    )

    ax2 = fig.add_subplot(
        132,
        projection="3d"
    )

    ax3 = fig.add_subplot(
        133,
        projection="3d"
    )

    draw_robot_vertices(
        ax1,
        clouds,
        transforms
    )

    draw_robot_vertices(
        ax3,
        clouds,
        transforms
    )

    link_names = list(dict.fromkeys(
        m["link_name"]
        for m in models
    ))

    for model in models:

        i = link_names.index(
            model["link_name"]
        )

        color = COLORS[
            i % len(COLORS)
        ]

        draw_capsule(
            ax2,
            model,
            color,
            alpha=0.50
        )

        draw_capsule(
            ax3,
            model,
            color,
            alpha=0.20
        )

    setup_axis(
        ax1,
        "A. URDF Collision Geometry",
        models
    )

    setup_axis(
        ax2,
        "B. Whole-body Capsules",
        models
    )

    setup_axis(
        ax3,
        "C. Geometry Coverage",
        models
    )

    fig.suptitle(
        "NTU LCL | TM5-900 "
        "Whole-body Collision Modeling",

        fontsize=17
    )

    fig.savefig(
        output / name,

        dpi=220,

        bbox_inches="tight"
    )

    return fig


# =====================================================
# 14. COVERAGE STATISTICS
# =====================================================

def plot_statistics(
    capsules,
    output
):

    names = [
        m["id"]
        for m in capsules
    ]

    radii = [
        m["radius_m"]*1000
        for m in capsules
    ]

    coverage = [
        m["coverage_percent"]
        for m in capsules
    ]

    fig, axes = plt.subplots(

        1, 2,

        figsize=(15, max(5, len(names)*0.4)),

        layout="constrained"
    )

    bars = axes[0].barh(
        names,
        radii,

        color="#547fb5"
    )

    axes[0].bar_label(
        bars,

        fmt="%.2f",

        padding=3
    )

    axes[0].set_xlabel(
        "Capsule radius (mm)"
    )

    axes[0].set_title(
        "Collision Capsule Size"
    )

    bars = axes[1].barh(
        names,
        coverage,

        color="#659c54"
    )

    axes[1].bar_label(
        bars,

        fmt="%.2f%%",

        padding=3
    )

    axes[1].set_xlim(0, 115)

    axes[1].set_xlabel(
        "Vertex coverage (%)"
    )

    axes[1].set_title(
        "Collision Geometry Coverage"
    )

    for ax in axes:

        ax.invert_yaxis()

        ax.grid(
            axis="x",
            alpha=0.25
        )

        ax.set_axisbelow(True)

    fig.savefig(

        output / "capsule_statistics.png",

        dpi=220,

        bbox_inches="tight"
    )

    return fig


# =====================================================
# 15. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--urdf",
        default=str(URDF_PATH)
    )

    parser.add_argument(
        "--plot",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.plot:

        plt.switch_backend("Agg")

    urdf = Path(
        args.urdf
    ).expanduser().resolve()

    if not urdf.is_file():

        raise FileNotFoundError(urdf)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        capsules,
        clouds,
        empty_links

    ) = build_robot_model(urdf)

    client = p.connect(p.DIRECT)

    figures = []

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

            if p.getJointInfo(
                robot, i
            )[2] == p.JOINT_REVOLUTE
        ]

        if len(joints) != 6:

            raise RuntimeError(
                f"Expected 6 joints, got {joints}"
            )

        poses = {

            "home": HOME_DEG,

            "zero": [
                0, 0, 0, 0, 0, 0
            ],

            "test": [
                25, -55, 75, 20, 50, 15
            ]
        }

        pose_results = {}

        for name, degrees in poses.items():

            radians = np.deg2rad(
                degrees
            )

            for joint, q in zip(
                joints,
                radians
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
                            f"{name}: "
                            f"joint {joint} "
                            "outside limits"
                        )

                p.resetJointState(
                    robot,
                    joint,
                    float(q)
                )

            p.performCollisionDetection()

            transforms = (
                get_link_transforms(robot)
            )

            models = world_capsules(
                capsules,
                transforms
            )

            pose_results[name] = {

                "joint_angles_deg":
                    list(degrees),

                "joint_angles_rad":
                    radians.tolist(),

                "world_capsules":
                    models
            }

            figure = plot_comparison(

                clouds,

                transforms,

                models,

                OUTPUT,

                f"robot_capsules_{name}.png"
            )

            figures.append(figure)

            print(
                f"FK pose exported: {name}"
            )

    finally:

        p.disconnect(client)

    # -------------------------------------------------
    # Export reusable link-local model.
    # -------------------------------------------------

    result = {

        "robot": "TM5-900",

        "source_urdf": str(urdf),

        "units": "m",

        "capsule_count":
            len(capsules),

        "capsule_margin_m":
            CAPSULE_MARGIN,

        "collision_links":
            list(clouds.keys()),

        "links_without_collision_geometry":
            empty_links,

        "vertex_coverage_passed":
            True,

        "attachment_geometry_validated":
            False,

        "self_collision_validated":
            False,

        "motion_safety_validated":
            False,

        "capsules":
            capsules,

        "pose_examples":
            pose_results
    }

    with open(

        OUTPUT / "robot_collision_model.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            result,

            f,

            indent=4,

            allow_nan=False
        )

    np.savez_compressed(

        OUTPUT / "robot_collision_model.npz",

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

    figures.append(

        plot_statistics(
            capsules,
            OUTPUT
        )
    )

    print("\n===== FINAL RESULTS =====")

    print(
        "Collision links:",
        len(clouds)
    )

    print(
        "Capsules:",
        len(capsules)
    )

    print(
        "Outside vertices:",
        sum(
            m["outside_vertices"]
            for m in capsules
        )
    )

    print(
        "Minimum coverage:",
        min(
            m["coverage_percent"]
            for m in capsules
        ),
        "%"
    )

    print(
        "Results:",
        OUTPUT.resolve()
    )

    print(
        "Note: Static geometry coverage only."
    )

    print(
        "Camera and other attachments "
        "require separate coverage checks."
    )

    print(
        "Motion safety is not yet validated."
    )

    if args.plot:

        plt.show()

    for fig in figures:

        plt.close(fig)


if __name__ == "__main__":

    main()
