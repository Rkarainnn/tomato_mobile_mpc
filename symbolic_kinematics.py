
import argparse
import json
import csv
import xml.etree.ElementTree as ET
from pathlib import Path
from time import perf_counter

import numpy as np
import casadi as ca
import pybullet as p
import matplotlib.pyplot as plt

from scipy.spatial.transform import Rotation

import robot_collision_model as rcm


# =====================================================
# 1. CONFIGURATION
# =====================================================

URDF_PATH = rcm.URDF_PATH

MODEL_PATH = Path(
    "results/robot_collision_model_v2/"
    "robot_collision_model_v2.json"
)

OUTPUT = Path(
    "results/symbolic_kinematics"
)

HOME_DEG = [
    0, -45, 90, 0, 45, 0
]

NUM_RANDOM_TESTS = 50

POSITION_TOLERANCE = 1e-5
ROTATION_TOLERANCE = 1e-5
JACOBIAN_TOLERANCE = 5e-4

RANDOM_SEED = 21


# =====================================================
# 2. BASIC TRANSFORM FUNCTIONS
# =====================================================

def parse_vector(text, default):

    if text is None:
        return np.asarray(
            default, dtype=float
        )

    return np.asarray(
        text.split(), dtype=float
    )


def origin_matrix(element):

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
            "xyz", rpy
        ).as_matrix()
    )

    T[:3, 3] = xyz

    return T


def skew(v):

    x, y, z = v[0], v[1], v[2]

    return ca.vertcat(

        ca.horzcat(0, -z, y),

        ca.horzcat(z, 0, -x),

        ca.horzcat(-y, x, 0)
    )


def axis_rotation(axis, angle):

    axis = np.asarray(
        axis, dtype=float
    )

    norm = np.linalg.norm(axis)

    if norm < 1e-12:
        raise ValueError(
            "Invalid joint axis"
        )

    axis /= norm

    K = skew(ca.DM(axis))

    # Rodrigues rotation formula

    R = (

        ca.SX.eye(3)

        + ca.sin(angle)*K

        + (1-ca.cos(angle))
        * ca.mtimes(K, K)
    )

    return R


def motion_transform(
    joint_type,
    axis,
    value
):

    T = ca.SX.eye(4)

    if joint_type in [
        "revolute",
        "continuous"
    ]:

        T[:3, :3] = axis_rotation(
            axis, value
        )

    elif joint_type == "prismatic":

        axis = np.asarray(
            axis, dtype=float
        )

        axis /= np.linalg.norm(axis)

        T[:3, 3] = (
            ca.DM(axis)*value
        )

    elif joint_type != "fixed":

        raise ValueError(
            f"Unsupported joint: {joint_type}"
        )

    return T


# =====================================================
# 3. READ URDF TREE
# =====================================================

def load_urdf_tree(urdf):

    root = ET.parse(urdf).getroot()

    links = [
        element.get("name")
        for element in root.findall("link")
    ]

    joints = []

    for element in root.findall("joint"):

        if element.find("mimic") is not None:

            raise ValueError(
                "Mimic joints require "
                "additional handling."
            )

        axis_element = element.find("axis")

        axis = parse_vector(

            axis_element.get("xyz")
            if axis_element is not None
            else None,

            [1, 0, 0]
        )

        joint = {

            "name": element.get("name"),

            "type": element.get("type"),

            "parent":
                element.find("parent").get("link"),

            "child":
                element.find("child").get("link"),

            "origin":
                origin_matrix(
                    element.find("origin")
                ),

            "axis": axis
        }

        joints.append(joint)

    children = {
        j["child"]
        for j in joints
    }

    roots = [
        name for name in links
        if name not in children
    ]

    if len(roots) != 1:

        raise RuntimeError(
            "URDF must have one root link."
        )

    return roots[0], links, joints


# =====================================================
# 4. SYMBOLIC KINEMATICS CLASS
# =====================================================

class SymbolicKinematics:

    def __init__(
        self,
        urdf,
        joint_names,
        capsules,
        flange_name="flange"
    ):

        self.urdf = Path(urdf)

        self.joint_names = list(
            joint_names
        )

        self.capsules = capsules

        self.nq = len(
            self.joint_names
        )

        if self.nq != 6:
            raise ValueError(
                "Expected six active joints."
            )

        self.q = ca.SX.sym(
            "q", self.nq
        )

        root, links, joints = (
            load_urdf_tree(self.urdf)
        )

        self.root = root

        self.link_names = links

        active_names = {
            j["name"]
            for j in joints
            if j["type"] != "fixed"
        }

        if active_names != set(
            self.joint_names
        ):

            raise ValueError(
                "URDF and PyBullet joint "
                "names do not match."
            )

        index = {
            name: i
            for i, name
            in enumerate(self.joint_names)
        }

        transforms = {
            root: ca.SX.eye(4)
        }

        pending = list(joints)

        # Traverse the URDF tree.

        while pending:

            progress = False

            for joint in pending[:]:

                parent = joint["parent"]
                child = joint["child"]

                if parent not in transforms:
                    continue

                joint_type = joint["type"]

                if joint_type == "fixed":

                    motion = ca.SX.eye(4)

                else:

                    value = self.q[
                        index[joint["name"]]
                    ]

                    motion = motion_transform(
                        joint_type,
                        joint["axis"],
                        value
                    )

                transforms[child] = ca.mtimes([

                    transforms[parent],

                    ca.DM(joint["origin"]),

                    motion
                ])

                pending.remove(joint)

                progress = True

            if not progress:

                raise RuntimeError(
                    "Cannot resolve URDF tree."
                )

        self.transforms = transforms

        if flange_name not in transforms:

            raise KeyError(
                f"Missing flange: {flange_name}"
            )

        self.flange_name = flange_name

        # ---------------------------------------------
        # Individual link FK functions
        # ---------------------------------------------

        self.link_functions = {}

        for i, name in enumerate(
            self.link_names
        ):

            self.link_functions[name] = (
                ca.Function(

                    f"fk_link_{i}",

                    [self.q],

                    [transforms[name]]
                )
            )

        # ---------------------------------------------
        # End-effector FK
        # ---------------------------------------------

        self.T_ee = transforms[
            flange_name
        ]

        self.ee_position = (
            self.T_ee[:3, 3]
        )

        self.ee_rotation = (
            self.T_ee[:3, :3]
        )

        self.fk = ca.Function(

            "fk",

            [self.q],

            [self.T_ee]
        )

        self.position_function = (
            ca.Function(

                "ee_position",

                [self.q],

                [self.ee_position]
            )
        )

        # ---------------------------------------------
        # Translational Jacobian
        # ---------------------------------------------

        self.J_position = ca.jacobian(

            self.ee_position,

            self.q
        )

        # ---------------------------------------------
        # Angular velocity Jacobian
        # expressed in robot_base frame
        # ---------------------------------------------

        R = self.ee_rotation

        angular_columns = []

        for i in range(self.nq):

            dR = ca.reshape(

                ca.jacobian(
                    ca.reshape(R, 9, 1),
                    self.q
                )[:, i],

                3, 3
            )

            W = ca.mtimes(
                dR, R.T
            )

            W = 0.5*(W-W.T)

            omega = ca.vertcat(

                W[2, 1],

                W[0, 2],

                W[1, 0]
            )

            angular_columns.append(omega)

        self.J_angular = ca.horzcat(
            *angular_columns
        )

        self.J_full = ca.vertcat(

            self.J_position,

            self.J_angular
        )

        self.jacobian = ca.Function(

            "geometric_jacobian",

            [self.q],

            [self.J_full]
        )

        # ---------------------------------------------
        # Capsule endpoints
        # ---------------------------------------------

        endpoints_a = []
        endpoints_b = []

        for model in capsules:

            name = model["link_name"]

            T = transforms[name]

            R = T[:3, :3]
            t = T[:3, 3]

            a_local = ca.DM(
                model["endpoint_a_m"]
            )

            b_local = ca.DM(
                model["endpoint_b_m"]
            )

            a_world = (
                ca.mtimes(R, a_local)+t
            )

            b_world = (
                ca.mtimes(R, b_local)+t
            )

            endpoints_a.append(a_world)
            endpoints_b.append(b_world)

        self.A = ca.horzcat(
            *endpoints_a
        )

        self.B = ca.horzcat(
            *endpoints_b
        )

        self.capsule_function = (
            ca.Function(

                "capsule_endpoints",

                [self.q],

                [self.A, self.B]
            )
        )

        self.capsule_jacobian = (
            ca.Function(

                "capsule_jacobian",

                [self.q],

                [
                    ca.jacobian(
                        ca.vec(self.A),
                        self.q
                    ),

                    ca.jacobian(
                        ca.vec(self.B),
                        self.q
                    )
                ]
            )
        )

    def numeric_capsules(self, q):

        A, B = self.capsule_function(q)

        A = np.asarray(A).T
        B = np.asarray(B).T

        models = []

        for i, model in enumerate(
            self.capsules
        ):

            models.append({

                "id": model["id"],

                "link_name":
                    model["link_name"],

                "endpoint_a_m":
                    A[i].tolist(),

                "endpoint_b_m":
                    B[i].tolist(),

                "radius_m":
                    model["radius_m"]
            })

        return models

    def export(self, output):

        self.fk.save(
            str(output / "fk.casadi")
        )

        self.position_function.save(
            str(output / "ee_position.casadi")
        )

        self.jacobian.save(
            str(output / "jacobian.casadi")
        )

        self.capsule_function.save(
            str(output / "capsule_fk.casadi")
        )

        self.capsule_jacobian.save(
            str(output / "capsule_jacobian.casadi")
        )

        combined = ca.Function(

            "all_link_fk",

            [self.q],

            [
                self.transforms[name]
                for name in self.link_names
            ]
        )

        combined.save(
            str(output / "all_link_fk.casadi")
        )


# =====================================================
# 5. PYBULLET REFERENCE
# =====================================================

def get_active_joints(robot):

    indices = []
    names = []
    lower = []
    upper = []

    for i in range(
        p.getNumJoints(robot)
    ):

        info = p.getJointInfo(
            robot, i
        )

        if info[2] != p.JOINT_REVOLUTE:
            continue

        indices.append(i)

        names.append(
            info[1].decode()
        )

        lo = info[8]
        hi = info[9]

        if lo > hi:
            lo, hi = -np.pi, np.pi

        lower.append(lo)
        upper.append(hi)

    return (

        indices,

        names,

        np.asarray(lower),

        np.asarray(upper)
    )


def reset_joints(
    robot,
    joints,
    q
):

    for joint, value in zip(
        joints, q
    ):

        p.resetJointState(

            robot,

            joint,

            float(value)
        )


def bullet_transforms(
    robot,
    joints,
    q
):

    reset_joints(
        robot, joints, q
    )

    return rcm.get_link_transforms(
        robot
    )


# =====================================================
# 6. ROTATION ERROR
# =====================================================

def rotation_error(R1, R2):

    delta = R1 @ R2.T

    return float(

        Rotation.from_matrix(
            delta
        ).magnitude()
    )


# =====================================================
# 7. NUMERICAL REFERENCE JACOBIAN
# =====================================================

def bullet_fd_jacobian(
    robot,
    joints,
    q,
    flange,
    h=1e-3
):

    J = np.zeros((6, len(q)))

    for i in range(len(q)):

        plus = q.copy()
        minus = q.copy()

        plus[i] += h
        minus[i] -= h

        Tp = bullet_transforms(

            robot, joints, plus

        )[flange]

        Tm = bullet_transforms(

            robot, joints, minus

        )[flange]

        J[:3, i] = (

            Tp[:3, 3]
            - Tm[:3, 3]

        ) / (2*h)

        delta_R = (

            Tp[:3, :3]

            @ Tm[:3, :3].T
        )

        J[3:, i] = (

            Rotation.from_matrix(
                delta_R
            ).as_rotvec()

            / (2*h)
        )

    reset_joints(
        robot, joints, q
    )

    return J


# =====================================================
# 8. CAPSULE JACOBIAN CHECK
# =====================================================

def capsule_fd_jacobian(
    model,
    q,
    h=1e-6
):

    A, B = model.capsule_function(q)

    A = np.asarray(A)
    B = np.asarray(B)

    JA = np.zeros(
        (A.size, len(q))
    )

    JB = np.zeros(
        (B.size, len(q))
    )

    for i in range(len(q)):

        qp = q.copy()
        qm = q.copy()

        qp[i] += h
        qm[i] -= h

        Ap, Bp = (
            model.capsule_function(qp)
        )

        Am, Bm = (
            model.capsule_function(qm)
        )

        JA[:, i] = (

            np.asarray(Ap-Am)
            .reshape(-1, order="F")

            / (2*h)
        )

        JB[:, i] = (

            np.asarray(Bp-Bm)
            .reshape(-1, order="F")

            / (2*h)
        )

    return JA, JB


# =====================================================
# 9. VALIDATE ONE CONFIGURATION
# =====================================================

def validate_pose(
    name,
    q,
    model,
    robot,
    joints,
    capsules
):

    reference = bullet_transforms(
        robot, joints, q
    )

    max_position_error = 0.0
    max_rotation_error = 0.0

    # All-link transform comparison

    for link in model.link_names:

        symbolic = np.asarray(

            model.link_functions[link](q)
        )

        actual = reference[link]

        pos_error = np.linalg.norm(

            symbolic[:3, 3]
            - actual[:3, 3]
        )

        rot_error = rotation_error(

            symbolic[:3, :3],

            actual[:3, :3]
        )

        max_position_error = max(

            max_position_error,

            float(pos_error)
        )

        max_rotation_error = max(

            max_rotation_error,

            rot_error
        )

    # End-effector comparison

    T = np.asarray(
        model.fk(q)
    )

    T_ref = reference[
        model.flange_name
    ]

    ee_error = np.linalg.norm(

        T[:3, 3]
        - T_ref[:3, 3]
    )

    # Capsule endpoint comparison

    symbolic_capsules = (
        model.numeric_capsules(q)
    )

    bullet_capsules = (
        rcm.world_capsules(
            capsules, reference
        )
    )

    endpoint_error = 0.0

    for a, b in zip(

        symbolic_capsules,

        bullet_capsules
    ):

        for key in [

            "endpoint_a_m",

            "endpoint_b_m"
        ]:

            error = np.linalg.norm(

                np.asarray(a[key])

                - np.asarray(b[key])
            )

            endpoint_error = max(

                endpoint_error,

                float(error)
            )

    # Geometric Jacobian comparison

    J = np.asarray(
        model.jacobian(q)
    )

    J_ref = bullet_fd_jacobian(

        robot,

        joints,

        q,

        model.flange_name
    )

    jacobian_error = float(

        np.max(
            np.abs(J-J_ref)
        )
    )

    translation_jacobian_error = float(

        np.max(
            np.abs(J[:3]-J_ref[:3])
        )
    )

    angular_jacobian_error = float(

        np.max(
            np.abs(J[3:]-J_ref[3:])
        )
    )

    # Capsule endpoint gradients

    JA, JB = model.capsule_jacobian(q)

    JA_ref, JB_ref = (
        capsule_fd_jacobian(model, q)
    )

    capsule_jacobian_error = float(max(

        np.max(
            np.abs(
                np.asarray(JA)-JA_ref
            )
        ),

        np.max(
            np.abs(
                np.asarray(JB)-JB_ref
            )
        )
    ))

    # Jacobian singular values

    singular_values = np.linalg.svd(

        J[:3],

        compute_uv=False
    )

    return {

        "pose": name,

        "ee_error_m":
            float(ee_error),

        "max_link_error_m":
            max_position_error,

        "max_rotation_error_rad":
            max_rotation_error,

        "capsule_endpoint_error_m":
            endpoint_error,

        "jacobian_max_error":
            jacobian_error,

        "translation_jacobian_error":
            translation_jacobian_error,

        "angular_jacobian_error":
            angular_jacobian_error,

        "capsule_jacobian_error":
            capsule_jacobian_error,

        "minimum_position_singular_value":
            float(singular_values.min())
    }


# =====================================================
# 10. VALIDATION CONFIGURATIONS
# =====================================================

def generate_poses(
    lower,
    upper,
    num_random
):

    home = np.deg2rad(HOME_DEG)

    poses = [

        ("home", home),

        ("zero", np.zeros(6)),

        (
            "test",

            np.deg2rad(
                [25, -55, 75, 20, 50, 15]
            )
        )
    ]

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    # Leave room for finite differences.

    lower = lower+0.002
    upper = upper-0.002

    for i in range(num_random):

        if i % 2 == 0:

            q = home+rng.uniform(

                -np.deg2rad(45),

                np.deg2rad(45),

                size=6
            )

            q = np.clip(
                q, lower, upper
            )

        else:

            q = rng.uniform(
                lower, upper
            )

        poses.append((

            f"random_{i:03d}",

            q
        ))

    return [

        (name, q)

        for name, q in poses

        if np.all(q >= lower)
        and np.all(q <= upper)
    ]


# =====================================================
# 11. BENCHMARK
# =====================================================

def benchmark(
    model,
    configurations
):

    configs = [
        q for _, q in configurations
    ]

    repeat = 20

    # Warm up

    model.fk(configs[0])

    model.jacobian(configs[0])

    model.capsule_function(
        configs[0]
    )

    functions = {

        "End-effector FK":
            model.fk,

        "Geometric Jacobian":
            model.jacobian,

        "Capsule FK":
            model.capsule_function,

        "Capsule Jacobian":
            model.capsule_jacobian
    }

    timings = {}

    for name, function in (
        functions.items()
    ):

        start = perf_counter()

        for _ in range(repeat):

            for q in configs:

                function(q)

        elapsed = (
            perf_counter()-start
        )

        timings[name] = (

            elapsed

            / (repeat*len(configs))

            * 1000.0
        )

    return timings


# =====================================================
# 12. VALIDATION FIGURE
# =====================================================

def plot_validation(
    records,
    timings
):

    x = np.arange(len(records))

    fig, axes = plt.subplots(

        2, 2,

        figsize=(15, 10),

        layout="constrained"
    )

    errors = [

        (
            "ee_error_m",
            "End-effector position"
        ),

        (
            "max_link_error_m",
            "Maximum link position"
        ),

        (
            "capsule_endpoint_error_m",
            "Capsule endpoints"
        )
    ]

    for key, name in errors:

        axes[0, 0].plot(

            x,

            [
                r[key]*1000
                for r in records
            ],

            label=name
        )

    axes[0, 0].axhline(

        POSITION_TOLERANCE*1000,

        linestyle="--",

        color="#d89b45",

        label="Tolerance"
    )

    axes[0, 0].set_title(
        "Position Validation"
    )

    axes[0, 0].set_ylabel(
        "Error (mm)"
    )

    axes[0, 0].legend(
        fontsize=8
    )

    axes[0, 1].plot(

        x,

        [
            np.rad2deg(
                r["max_rotation_error_rad"]
            )

            for r in records
        ],

        color="#547fb5"
    )

    axes[0, 1].axhline(

        np.rad2deg(
            ROTATION_TOLERANCE
        ),

        linestyle="--",

        color="#d89b45"
    )

    axes[0, 1].set_title(
        "All-link Rotation Validation"
    )

    axes[0, 1].set_ylabel(
        "Rotation error (deg)"
    )

    axes[1, 0].plot(

        x,

        [
            r["translation_jacobian_error"]
            for r in records
        ],

        label="Translational (m/rad)"
    )

    axes[1, 0].plot(

        x,

        [
            r["angular_jacobian_error"]
            for r in records
        ],

        label="Angular (rad/rad)"
    )

    axes[1, 0].axhline(

        JACOBIAN_TOLERANCE,

        linestyle="--",

        color="#d89b45"
    )

    axes[1, 0].set_title(
        "Geometric Jacobian Validation"
    )

    axes[1, 0].set_ylabel(
        "Maximum component error"
    )

    axes[1, 0].legend(
        fontsize=8
    )

    bars = axes[1, 1].barh(

        list(timings.keys()),

        list(timings.values()),

        color="#659c54"
    )

    axes[1, 1].bar_label(

        bars,

        fmt="%.4f ms",

        padding=3
    )

    axes[1, 1].set_xlim(

        0,

        max(timings.values())*1.4
    )

    axes[1, 1].set_title(
        "CasADi Evaluation Time"
    )

    axes[1, 1].set_xlabel(
        "Mean time (ms)"
    )

    for ax in axes.ravel():

        ax.grid(
            True, alpha=0.20
        )

    for ax in [

        axes[0, 0],

        axes[0, 1],

        axes[1, 0]
    ]:

        ax.set_xlabel(
            "Configuration index"
        )

    fig.suptitle(

        "NTU LCL | TM5-900 "
        "Symbolic Kinematics Validation",

        fontsize=17
    )

    fig.savefig(

        OUTPUT / "fk_validation.png",

        dpi=220
    )

    return fig


# =====================================================
# 13. ROBOT GEOMETRY OVERLAY
# =====================================================

def plot_geometry(
    model,
    robot,
    joints,
    capsules,
    clouds
):

    q = np.deg2rad(HOME_DEG)

    reference = bullet_transforms(

        robot, joints, q
    )

    actual = rcm.world_capsules(

        capsules, reference
    )

    symbolic = model.numeric_capsules(q)

    fig = plt.figure(

        figsize=(18, 9),

        layout="constrained"
    )

    axes = [

        fig.add_subplot(
            121, projection="3d"
        ),

        fig.add_subplot(
            122, projection="3d"
        )
    ]

    for ax, models, title in zip(

        axes,

        [actual, symbolic],

        [
            "A. PyBullet FK",

            "B. CasADi Symbolic FK"
        ]
    ):

        rcm.draw_robot_vertices(

            ax,

            clouds,

            reference
        )

        for i, capsule in enumerate(
            models
        ):

            rcm.draw_capsule(

                ax,

                capsule,

                rcm.COLORS[
                    i % len(rcm.COLORS)
                ],

                alpha=0.30
            )

        rcm.setup_axis(

            ax,

            title,

            actual+symbolic
        )

        from matplotlib.ticker import (
            MaxNLocator
        )

        for axis in [

            ax.xaxis,

            ax.yaxis,

            ax.zaxis
        ]:

            axis.set_major_locator(
                MaxNLocator(5)
            )

    fig.suptitle(

        "NTU LCL | PyBullet vs "
        "CasADi Capsule Kinematics",

        fontsize=17
    )

    fig.savefig(

        OUTPUT / "fk_geometry_comparison.png",

        dpi=220
    )

    return fig


# =====================================================
# 14. SAVE RESULTS
# =====================================================

def save_results(
    model,
    records,
    timings,
    passed
):

    maxima = {}

    keys = [

        "ee_error_m",

        "max_link_error_m",

        "max_rotation_error_rad",

        "capsule_endpoint_error_m",

        "jacobian_max_error",

        "translation_jacobian_error",

        "angular_jacobian_error",

        "capsule_jacobian_error"
    ]

    for key in keys:

        maxima[key] = float(

            max(
                r[key] for r in records
            )
        )

    metadata = {

        "robot": "TM5-900",

        "coordinate_frame":
            "robot_base",

        "source_urdf":
            str(model.urdf.resolve()),

        "collision_model":
            str(MODEL_PATH.resolve()),

        "joint_names":
            model.joint_names,

        "link_names":
            model.link_names,

        "flange_name":
            model.flange_name,

        "capsule_ids": [

            m["id"]
            for m in model.capsules
        ],

        "capsule_radii_m": [

            float(m["radius_m"])
            for m in model.capsules
        ],

        "tested_poses":
            len(records),

        "maximum_errors":
            maxima,

        "mean_evaluation_time_ms":
            timings,

        "sampled_validation_passed":
            bool(passed),

        "motion_safety_validated":
            False
    }

    with open(

        OUTPUT / "kinematics_metadata.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            metadata,

            f,

            indent=4,

            allow_nan=False
        )

    with open(

        OUTPUT / "fk_validation.csv",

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

    return maxima


# =====================================================
# 15. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--random-tests",

        type=int,

        default=NUM_RANDOM_TESTS
    )

    parser.add_argument(

        "--plot",

        action="store_true"
    )

    args = parser.parse_args()

    if args.random_tests < 0:
        parser.error(
            "Random tests must be nonnegative."
        )

    if not args.plot:
        plt.switch_backend("Agg")

    OUTPUT.mkdir(

        parents=True,

        exist_ok=True
    )

    with open(

        MODEL_PATH,

        "r",

        encoding="utf-8"

    ) as f:

        robot_model = json.load(f)

    capsules = robot_model["capsules"]

    if len(capsules) != 7:

        raise ValueError(

            "Expected seven V2 capsules, "
            "not the 28-capsule V3 model."
        )

    if Path(
        robot_model["source_urdf"]
    ).resolve() != URDF_PATH.resolve():

        raise ValueError(
            "Robot model URDF mismatch."
        )

    client = p.connect(p.DIRECT)

    figures = []

    try:

        robot = p.loadURDF(

            str(URDF_PATH),

            basePosition=[0, 0, 0],

            useFixedBase=True
        )

        (

            joints,

            joint_names,

            lower,

            upper

        ) = get_active_joints(robot)

        print(
            "\n===== ACTIVE JOINTS ====="
        )

        for i, name in enumerate(
            joint_names
        ):

            print(
                f"q{i+1}: {name}"
            )

        print(
            "\n===== SYMBOLIC FK ====="
        )

        start = perf_counter()

        model = SymbolicKinematics(

            URDF_PATH,

            joint_names,

            capsules,

            flange_name="flange"
        )

        print(

            "Symbolic model build time:",

            round(
                perf_counter()-start, 4
            ),

            "s"
        )

        print(
            "Root link:", model.root
        )

        print(
            "Links:", len(model.link_names)
        )

        print(
            "Capsules:", len(capsules)
        )

        # ---------------------------------------------
        # Validation
        # ---------------------------------------------

        poses = generate_poses(

            lower,

            upper,

            args.random_tests
        )

        if not poses:

            raise RuntimeError(
                "No valid test poses."
            )

        if not any(
            name == "home"
            for name, _ in poses
        ):

            raise RuntimeError(
                "Home pose outside test limits."
            )

        records = []

        print(
            "\n===== FK VALIDATION ====="
        )

        for name, q in poses:

            record = validate_pose(

                name,

                q,

                model,

                robot,

                joints,

                capsules
            )

            records.append(record)

            print(

                f"{name:12s} | "

                f'EE: '
                f'{record["ee_error_m"]*1000:.6f} mm | '

                f'Link: '
                f'{record["max_link_error_m"]*1000:.6f} mm | '

                f'Capsule: '
                f'{record["capsule_endpoint_error_m"]*1000:.6f} mm | '

                f'J: '
                f'{record["jacobian_max_error"]:.3e}',

                flush=True
            )

        timings = benchmark(

            model, poses
        )

        passed = all(

            r["ee_error_m"]
            <= POSITION_TOLERANCE

            and r["max_link_error_m"]
            <= POSITION_TOLERANCE

            and r["max_rotation_error_rad"]
            <= ROTATION_TOLERANCE

            and r["capsule_endpoint_error_m"]
            <= POSITION_TOLERANCE

            and r["jacobian_max_error"]
            <= JACOBIAN_TOLERANCE

            and r["capsule_jacobian_error"]
            <= 1e-6

            for r in records
        )

        maxima = save_results(

            model,

            records,

            timings,

            passed
        )

        # Export symbolic functions only
        # after numerical validation passes.

        if passed:

            model.export(OUTPUT)

        else:

            print(

                "WARNING: Validation failed. "

                "New CasADi functions not exported. "

                "Do not use previous exports "
                "until the problem is resolved."
            )

        # ---------------------------------------------
        # Home results
        # ---------------------------------------------

        home = np.deg2rad(HOME_DEG)

        T = np.asarray(
            model.fk(home)
        )

        J = np.asarray(
            model.jacobian(home)
        )

        np.set_printoptions(

            precision=6,

            suppress=True
        )

        print(
            "\n===== HOME FK ====="
        )

        print(T)

        print(
            "\nFlange position (m):"
        )

        print(T[:3, 3])

        print(
            "\nGeometric Jacobian:"
        )

        print(J)

        print(
            "\n===== FINAL RESULTS ====="
        )

        print(
            "Tested configurations:",
            len(records)
        )

        print(

            "Maximum EE error (mm):",

            maxima["ee_error_m"]*1000
        )

        print(

            "Maximum link error (mm):",

            maxima["max_link_error_m"]*1000
        )

        print(

            "Maximum capsule error (mm):",

            maxima[
                "capsule_endpoint_error_m"
            ]*1000
        )

        print(

            "Maximum rotation error (rad):",

            maxima[
                "max_rotation_error_rad"
            ]
        )

        print(

            "Maximum Jacobian error:",

            maxima[
                "jacobian_max_error"
            ]
        )

        print(

            "Maximum capsule Jacobian error:",

            maxima[
                "capsule_jacobian_error"
            ]
        )

        print(
            "\n===== BENCHMARK ====="
        )

        for name, value in timings.items():

            print(

                f"{name:24s}: "

                f"{value:.5f} ms"
            )

        print(

            "\nValidation:",

            "PASS" if passed
            else "FAIL"
        )

        print(
            "Results:", OUTPUT.resolve()
        )

        # ---------------------------------------------
        # Visualization
        # ---------------------------------------------

        _, clouds, _ = (
            rcm.build_robot_model(
                URDF_PATH
            )
        )

        figures.append(

            plot_validation(

                records,

                timings
            )
        )

        figures.append(

            plot_geometry(

                model,

                robot,

                joints,

                capsules,

                clouds
            )
        )

    finally:

        p.disconnect(client)

    if args.plot:

        plt.show()

    for fig in figures:

        plt.close(fig)


if __name__ == "__main__":

    main()
