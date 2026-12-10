
import argparse
import json
import time
from pathlib import Path
from itertools import combinations
from time import perf_counter

import numpy as np
import casadi as ca
import pybullet as p
import matplotlib.pyplot as plt

import robot_collision_model as rcm


# =====================================================
# 1. CONFIGURATION
# =====================================================

FK_DIR = Path("results/symbolic_kinematics")

OUTPUT = Path("results/nmpc_baseline")

URDF = rcm.URDF_PATH

HOME = np.deg2rad([
    0, -45, 90, 0, 45, 0
])

DT = 0.1
N = 20

MAX_VELOCITY = 0.35

W_POSITION = 150.0
W_VELOCITY = 0.1
W_SMOOTH = 0.5
W_TERMINAL = 500.0

GOAL_TOLERANCE = 0.005

SELF_MARGIN = 0.003
GROUND_MARGIN = 0.003

PATH_STEP = np.deg2rad(0.5)


# =====================================================
# 2. LOAD VALIDATED FK
# =====================================================

def load_fk():

    metadata = json.loads(
        (FK_DIR / "kinematics_metadata.json")
        .read_text()
    )

    if not metadata["sampled_validation_passed"]:

        raise RuntimeError(
            "Symbolic FK validation failed."
        )

    if Path(
        metadata["source_urdf"]
    ).resolve() != URDF.resolve():

        raise RuntimeError(
            "URDF mismatch."
        )

    fk = ca.Function.load(
        str(FK_DIR / "ee_position.casadi")
    )

    return fk, metadata


def position(fk, q):

    return np.asarray(
        fk(q)
    ).reshape(3)


# =====================================================
# 3. PYBULLET ROBOT
# =====================================================

def get_robot_info(robot):

    joints = []
    names = []
    lower = []
    upper = []
    velocity = []

    links = {
        p.getBodyInfo(robot)[0].decode(): -1
    }

    for i in range(p.getNumJoints(robot)):

        info = p.getJointInfo(robot, i)

        links[info[12].decode()] = i

        if info[2] != p.JOINT_REVOLUTE:
            continue

        joints.append(i)
        names.append(info[1].decode())

        lo = float(info[8])
        hi = float(info[9])

        if lo > hi:
            lo, hi = -2*np.pi, 2*np.pi

        lower.append(lo)
        upper.append(hi)

        urdf_velocity = float(info[11])

        vmax = MAX_VELOCITY

        if urdf_velocity > 0:

            vmax = min(
                vmax,
                urdf_velocity
            )

        velocity.append(vmax)

    if len(joints) != 6:

        raise RuntimeError(
            "Expected six active joints."
        )

    return (
        joints,
        names,
        np.asarray(lower),
        np.asarray(upper),
        np.asarray(velocity),
        links
    )


def set_q(robot, joints, q):

    for joint, value in zip(joints, q):

        p.resetJointState(
            robot,
            joint,
            float(value)
        )

    p.performCollisionDetection()


def get_q(robot, joints):

    return np.asarray([

        p.getJointState(robot, j)[0]

        for j in joints
    ])


# =====================================================
# 4. HYBRID COLLISION VALIDATOR
# =====================================================

class CollisionValidator:

    def __init__(
        self,
        robot,
        joints,
        links,
        lower,
        upper,
        ground
    ):

        self.robot = robot
        self.joints = joints
        self.links = links

        self.lower = lower
        self.upper = upper

        self.ground = ground

        self.self_pairs = []

        names = [
            f"link_{i}"
            for i in range(7)
        ]

        for name in names:

            if name not in links:

                raise KeyError(
                    f"Missing robot link: {name}"
                )

        # Retain the 15 non-adjacent pairs
        # used in previous experiments.

        for i, j in combinations(range(7), 2):

            if abs(i-j) > 1:

                self.self_pairs.append((

                    names[i],

                    names[j]
                ))

    def check_current(self):

        q = get_q(
            self.robot,
            self.joints
        )

        if (
            np.any(q < self.lower-1e-8)
            or np.any(q > self.upper+1e-8)
        ):

            return False, "Joint limit"

        # Original URDF collision geometry.

        for a, b in self.self_pairs:

            contacts = p.getClosestPoints(

                self.robot,
                self.robot,

                distance=SELF_MARGIN,

                linkIndexA=self.links[a],

                linkIndexB=self.links[b]
            )

            if contacts:

                distance = min(
                    c[8] for c in contacts
                )

                if distance < SELF_MARGIN:

                    return False, (
                        f"Self: {a}/{b}, "
                        f"{distance*1000:.3f} mm"
                    )

        # Fixed mounting contact is excluded
        # only for the stationary link_0.
        # Moving links must still be checked.

        for i in range(1, 7):

            name = f"link_{i}"

            contacts = p.getClosestPoints(

                self.robot,
                self.ground,

                distance=GROUND_MARGIN,

                linkIndexA=self.links[name]
            )

            if contacts:

                distance = min(
                    c[8] for c in contacts
                )

                if distance < GROUND_MARGIN:

                    return False, (
                        f"Ground: {name}, "
                        f"{distance*1000:.3f} mm"
                    )

        return True, "PASS"

    def check_configuration(self, q):

        original = get_q(
            self.robot,
            self.joints
        )

        try:

            set_q(
                self.robot,
                self.joints,
                q
            )

            return self.check_current()

        finally:

            set_q(
                self.robot,
                self.joints,
                original
            )

    def check_path(self, q_start, q_end):

        original = get_q(
            self.robot,
            self.joints
        )

        difference = np.asarray(
            q_end-q_start
        )

        steps = max(

            1,

            int(np.ceil(

                np.max(np.abs(difference))
                / PATH_STEP
            ))
        )

        try:

            for t in np.linspace(
                0, 1, steps+1
            ):

                q = q_start+t*difference

                set_q(

                    self.robot,

                    self.joints,

                    q
                )

                valid, reason = (
                    self.check_current()
                )

                if not valid:

                    return False, reason

            return True, "PASS"

        finally:

            set_q(
                self.robot,
                self.joints,
                original
            )

    def check_prediction(self, trajectory):

        for k in range(len(trajectory)-1):

            valid, reason = self.check_path(

                trajectory[k],

                trajectory[k+1]
            )

            if not valid:

                return False, (
                    f"Prediction step {k}: "
                    + reason
                )

        return True, "PASS"


# =====================================================
# 5. NMPC CONTROLLER
# =====================================================

class NMPCController:

    def __init__(
        self,
        fk,
        lower,
        upper,
        velocity
    ):

        self.lower = lower
        self.upper = upper
        self.velocity = velocity

        # Decision variables: 6 x N.

        U = ca.MX.sym("U", 6, N)

        # Parameters:
        # current q, target xyz, previous u.

        P = ca.MX.sym("P", 15)

        q_initial = P[:6]

        target = P[6:9]

        previous_u = P[9:15]

        q = q_initial

        objective = 0

        constraints = []

        for k in range(N):

            u = U[:, k]

            # Discrete kinematic model.

            q = q + DT*u

            ee = fk(q)

            tracking_error = ee-target

            objective += (

                W_POSITION

                * ca.dot(
                    tracking_error,
                    tracking_error
                )
            )

            objective += (

                W_VELOCITY

                * ca.dot(u, u)
            )

            difference = u-previous_u

            objective += (

                W_SMOOTH

                * ca.dot(
                    difference,
                    difference
                )
            )

            previous_u = u

            constraints.append(q)

        # Terminal tracking cost.

        terminal_error = fk(q)-target

        objective += (

            W_TERMINAL

            * ca.dot(
                terminal_error,
                terminal_error
            )
        )

        G = ca.vertcat(*constraints)

        nlp = {

            "x": ca.vec(U),

            "p": P,

            "f": objective,

            "g": G
        }

        options = {

            "ipopt.print_level": 0,

            "ipopt.max_iter": 150,

            "ipopt.tol": 1e-6,

            "ipopt.acceptable_tol": 1e-5,

            "print_time": False
        }

        self.solver = ca.nlpsol(

            "nmpc_solver",

            "ipopt",

            nlp,

            options
        )

        self.lbx = np.tile(
            -velocity, N
        )

        self.ubx = np.tile(
            velocity, N
        )

        self.lbg = np.tile(
            lower, N
        )

        self.ubg = np.tile(
            upper, N
        )

        self.guess = np.zeros((6, N))

    def solve(
        self,
        q,
        target,
        previous_u
    ):

        parameters = np.concatenate([

            q,

            target,

            previous_u
        ])

        start = perf_counter()

        result = self.solver(

            x0=self.guess.reshape(
                -1, order="F"
            ),

            p=parameters,

            lbx=self.lbx,

            ubx=self.ubx,

            lbg=self.lbg,

            ubg=self.ubg
        )

        elapsed = (
            perf_counter()-start
        )*1000

        stats = self.solver.stats()

        if not stats.get("success", False):

            raise RuntimeError(

                "IPOPT failed: "

                + str(stats.get(
                    "return_status"
                ))
            )

        controls = np.asarray(

            result["x"]

        ).reshape((6, N), order="F")

        if not np.isfinite(controls).all():

            raise RuntimeError(
                "Invalid control values."
            )

        if np.any(

            np.abs(controls)

            > self.velocity[:, None]+1e-7
        ):

            raise RuntimeError(
                "Velocity limit violation."
            )

        # Recover predicted joint trajectory.

        trajectory = [q.copy()]

        current = q.copy()

        for k in range(N):

            current = (

                current

                + DT*controls[:, k]
            )

            trajectory.append(
                current.copy()
            )

        trajectory = np.asarray(
            trajectory
        )

        if (

            np.any(
                trajectory < self.lower-1e-7
            )

            or np.any(
                trajectory > self.upper+1e-7
            )
        ):

            raise RuntimeError(
                "Predicted joint limit violation."
            )

        # Shift warm-start solution.

        self.guess = np.column_stack([

            controls[:, 1:],

            controls[:, -1]
        ])

        return {

            "u": controls[:, 0],

            "trajectory": trajectory,

            "objective": float(result["f"]),

            "solve_time_ms": elapsed,

            "iterations": int(

                stats.get("iter_count", -1)
            )
        }


# =====================================================
# 6. SELECT REACHABLE TEST TARGET
# =====================================================

def choose_target(
    fk,
    validator,
    lower,
    upper
):

    # Choose a reachable position from a
    # nearby joint configuration.
    # This avoids guessing an unreachable XYZ.

    offsets = [

        [15, 10, -15, 0, 10, 0],

        [-15, 10, -10, 0, -10, 0],

        [20, 0, -10, 0, 0, 0],

        [-20, 0, 10, 0, 0, 0],

        [10, 5, -5, 0, 0, 0],

        [-10, 5, -5, 0, 0, 0]
    ]

    candidates = []

    start_position = position(
        fk, HOME
    )

    for offset in offsets:

        goal_q = HOME + np.deg2rad(
            offset
        )

        if (

            np.any(goal_q < lower)

            or np.any(goal_q > upper)
        ):

            continue

        valid, reason = validator.check_path(

            HOME,

            goal_q
        )

        if not valid:

            continue

        target = position(
            fk, goal_q
        )

        distance = np.linalg.norm(

            target-start_position
        )

        if distance >= 0.030:

            candidates.append((

                float(distance),

                target,

                goal_q
            ))

    if not candidates:

        raise RuntimeError(

            "No valid baseline target found."
        )

    # Prefer a displacement near 150 mm.

    selected = min(

        candidates,

        key=lambda c: abs(c[0]-0.15)
    )

    return selected[1], selected[2]


# =====================================================
# 7. VISUALIZATION HELPERS
# =====================================================

def create_target_marker(target):

    visual = p.createVisualShape(

        p.GEOM_SPHERE,

        radius=0.018,

        rgbaColor=[1, 0.1, 0.1, 0.85]
    )

    marker = p.createMultiBody(

        baseMass=0,

        baseCollisionShapeIndex=-1,

        baseVisualShapeIndex=visual,

        basePosition=target.tolist()
    )

    p.addUserDebugText(

        "NMPC TARGET",

        (target+[0, 0, 0.05]).tolist(),

        textColorRGB=[1, 0, 0],

        textSize=1.3
    )

    return marker


def draw_prediction(fk, trajectory, old_ids):

    for item in old_ids:

        p.removeUserDebugItem(item)

    points = [

        position(fk, q)

        for q in trajectory
    ]

    ids = []

    for a, b in zip(
        points[:-1],
        points[1:]
    ):

        item = p.addUserDebugLine(

            a.tolist(),

            b.tolist(),

            lineColorRGB=[0.1, 0.9, 0.3],

            lineWidth=3
        )

        ids.append(item)

    return ids


def execute_kinematic_step(
    robot,
    joints,
    q_start,
    q_end,
    gui
):

    steps = max(

        1,

        int(np.ceil(

            np.max(np.abs(q_end-q_start))

            / PATH_STEP
        ))
    )

    for i in range(1, steps+1):

        t = i/steps

        q = (

            q_start

            + t*(q_end-q_start)
        )

        set_q(
            robot,
            joints,
            q
        )

        if gui:

            time.sleep(
                DT/steps
            )


# =====================================================
# 8. EXPORT RESULTS
# =====================================================

def save_results(
    Q,
    U,
    P,
    errors,
    solve_times,
    iterations,
    objectives,
    target,
    goal_q,
    status
):

    Q = np.asarray(Q)

    U = np.asarray(U).reshape(-1, 6)

    P = np.asarray(P)

    errors = np.asarray(errors)

    solve_times = np.asarray(solve_times)

    iterations = np.asarray(iterations)

    objectives = np.asarray(objectives)

    state_time = np.arange(len(Q))*DT

    input_time = np.arange(len(U))*DT

    summary = {

        "controller": "Baseline kinematic NMPC",

        "status": status,

        "prediction_steps": N,

        "dt_s": DT,

        "target_m": target.tolist(),

        "reference_goal_q_rad": goal_q.tolist(),

        "initial_error_mm": float(

            errors[0]*1000
        ),

        "final_error_mm": float(

            errors[-1]*1000
        ),

        "executed_steps": int(len(U)),

        "simulated_duration_s": float(

            len(U)*DT
        ),

        "mean_solver_time_ms": (

            float(solve_times.mean())

            if len(solve_times)

            else None
        ),

        "maximum_solver_time_ms": (

            float(solve_times.max())

            if len(solve_times)

            else None
        ),

        "deadline_misses": int(

            np.count_nonzero(

                solve_times > DT*1000
            )
        ),

        "environment_obstacle_avoidance": False,

        "occupancy_validation": False,

        "sampled_self_collision_validation": True,

        "dynamic_control_validated": False,

        "real_robot_safety_validated": False
    }

    with open(

        OUTPUT / "nmpc_summary.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    np.savez_compressed(

        OUTPUT / "nmpc_trajectory.npz",

        q_rad=Q,

        u_rad_s=U,

        position_m=P,

        error_m=errors,

        solver_time_ms=solve_times,

        iterations=iterations,

        objective=objectives,

        target_m=target,

        time_s=state_time
    )

    np.savetxt(

        OUTPUT / "nmpc_tracking.csv",

        np.column_stack([

            state_time,

            P,

            errors*1000,

            np.rad2deg(Q)
        ]),

        delimiter=",",

        header=(

            "time_s,x_m,y_m,z_m,error_mm,"

            "q1_deg,q2_deg,q3_deg,"

            "q4_deg,q5_deg,q6_deg"
        ),

        comments=""
    )

    print("\n===== FINAL RESULTS =====")

    for key, value in summary.items():

        print(f"{key}: {value}")

    return (

        Q, U, P,

        errors,

        solve_times,

        iterations,

        objectives,

        state_time,

        input_time
    )


# =====================================================
# 9. TRACKING AND CONTROL PLOTS
# =====================================================

def plot_results(data, target):

    (

        Q, U, P,

        errors,

        solve_times,

        iterations,

        objectives,

        state_time,

        input_time

    ) = data

    fig, axes = plt.subplots(

        2, 3,

        figsize=(19, 10),

        layout="constrained"
    )

    colors = [
        "#547fb5",
        "#d89b45",
        "#659c54"
    ]

    # A. Position tracking

    for i, name in enumerate(
        ["X", "Y", "Z"]
    ):

        axes[0, 0].plot(

            state_time,

            P[:, i],

            color=colors[i],

            label=name
        )

        axes[0, 0].axhline(

            target[i],

            color=colors[i],

            linestyle="--",

            alpha=0.6
        )

    axes[0, 0].set_title(
        "A. End-effector Tracking"
    )

    axes[0, 0].set_ylabel(
        "Position (m)"
    )

    axes[0, 0].legend()

    # B. Position error

    axes[0, 1].plot(

        state_time,

        errors*1000,

        color="#547fb5",

        linewidth=2
    )

    axes[0, 1].axhline(

        GOAL_TOLERANCE*1000,

        color="#659c54",

        linestyle="--",

        label="5 mm target"
    )

    axes[0, 1].set_title(
        "B. Tracking Error"
    )

    axes[0, 1].set_ylabel(
        "Error (mm)"
    )

    axes[0, 1].legend()

    # C. Joint positions

    for i in range(6):

        axes[0, 2].plot(

            state_time,

            np.rad2deg(Q[:, i]),

            label=f"q{i+1}"
        )

    axes[0, 2].set_title(
        "C. Joint Positions"
    )

    axes[0, 2].set_ylabel(
        "Angle (deg)"
    )

    axes[0, 2].legend(
        ncol=2
    )

    # D. Joint velocities

    for i in range(6):

        axes[1, 0].plot(

            input_time,

            U[:, i],

            label=f"u{i+1}"
        )

    axes[1, 0].axhline(

        MAX_VELOCITY,

        color="red",

        linestyle="--"
    )

    axes[1, 0].axhline(

        -MAX_VELOCITY,

        color="red",

        linestyle="--"
    )

    axes[1, 0].set_title(
        "D. Joint Velocity"
    )

    axes[1, 0].set_ylabel(
        "Velocity (rad/s)"
    )

    axes[1, 0].legend(
        ncol=2
    )

    # E. Solver time

    axes[1, 1].plot(

        input_time,

        solve_times,

        color="#987eb5",

        marker=".",

        label="IPOPT time"
    )

    axes[1, 1].axhline(

        DT*1000,

        color="red",

        linestyle="--",

        label="100 ms reference"
    )

    axes[1, 1].set_title(
        "E. NMPC Solver Time"
    )

    axes[1, 1].set_ylabel(
        "Time (ms)"
    )

    axes[1, 1].legend()

    # F. Objective function

    axes[1, 2].plot(

        input_time,

        objectives,

        color="#659c54"
    )

    axes[1, 2].set_title(
        "F. Optimization Objective"
    )

    axes[1, 2].set_ylabel(
        "Cost"
    )

    for ax in axes.ravel():

        ax.set_xlabel(
            "Simulated time (s)"
        )

        ax.grid(alpha=0.25)

    fig.suptitle(

        "NTU LCL | TM5-900 Baseline NMPC",

        fontsize=18
    )

    fig.savefig(

        OUTPUT / "nmpc_performance.png",

        dpi=220
    )

    return fig


# =====================================================
# 10. 3D TRAJECTORY
# =====================================================

def plot_trajectory(P, target):

    fig = plt.figure(
        figsize=(10, 9)
    )

    ax = fig.add_subplot(
        111, projection="3d"
    )

    ax.plot(

        P[:, 0],

        P[:, 1],

        P[:, 2],

        color="#547fb5",

        linewidth=3,

        label="Executed kinematic trajectory"
    )

    ax.scatter(

        *P[0],

        color="#659c54",

        s=100,

        label="Start"
    )

    ax.scatter(

        *target,

        color="#d43d32",

        marker="*",

        s=200,

        label="Target"
    )

    ax.scatter(

        *P[-1],

        color="#d89b45",

        s=75,

        label="Final position"
    )

    all_points = np.vstack([
        P, target
    ])

    center = (

        all_points.min(axis=0)

        + all_points.max(axis=0)

    )/2

    span = max(

        0.10,

        float(

            np.ptp(
                all_points,
                axis=0
            ).max()
        )
    )*0.65

    ax.set_xlim(
        center[0]-span,
        center[0]+span
    )

    ax.set_ylim(
        center[1]-span,
        center[1]+span
    )

    ax.set_zlim(
        center[2]-span,
        center[2]+span
    )

    ax.set_box_aspect(
        [1, 1, 1]
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.view_init(
        elev=25,
        azim=-145
    )

    ax.legend()

    ax.set_title(

        "NTU LCL | NMPC End-effector Trajectory"
    )

    fig.savefig(

        OUTPUT / "nmpc_trajectory.png",

        dpi=220,

        bbox_inches="tight"
    )

    return fig


# =====================================================
# 11. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--gui",

        action="store_true"
    )

    parser.add_argument(

        "--plot",

        action="store_true"
    )

    parser.add_argument(

        "--max-steps",

        type=int,

        default=150
    )

    args = parser.parse_args()

    if args.max_steps <= 0:

        parser.error(
            "--max-steps must be positive"
        )

    if not args.plot:

        plt.switch_backend("Agg")

    OUTPUT.mkdir(

        parents=True,

        exist_ok=True
    )

    fk, metadata = load_fk()

    client = p.connect(

        p.GUI if args.gui

        else p.DIRECT
    )

    if client < 0:

        raise RuntimeError(
            "Cannot connect to PyBullet."
        )

    try:

        p.setGravity(
            0, 0, -9.81
        )

        p.setTimeStep(
            1.0/240.0
        )

        # Empty baseline scene.
        # No tomato plants are loaded.

        ground_shape = p.createCollisionShape(

            p.GEOM_PLANE
        )

        ground = p.createMultiBody(

            baseMass=0,

            baseCollisionShapeIndex=ground_shape,

            basePosition=[0, 0, 0]
        )

        # Visible floor.

        floor_visual = p.createVisualShape(

            p.GEOM_BOX,

            halfExtents=[1.2, 1.0, 0.01],

            rgbaColor=[0.85, 0.85, 0.85, 1]
        )

        p.createMultiBody(

            baseMass=0,

            baseCollisionShapeIndex=-1,

            baseVisualShapeIndex=floor_visual,

            basePosition=[0, 0, -0.01]
        )

        robot = p.loadURDF(

            str(URDF),

            basePosition=[0, 0, 0],

            useFixedBase=True,

            flags=p.URDF_USE_SELF_COLLISION
        )

        (

            joints,

            names,

            lower,

            upper,

            velocity,

            links

        ) = get_robot_info(robot)

        if names != metadata["joint_names"]:

            raise RuntimeError(
                "Joint ordering mismatch."
            )

        set_q(robot, joints, HOME)

        if args.gui:

            p.resetDebugVisualizerCamera(

                cameraDistance=1.60,

                cameraYaw=-145,

                cameraPitch=-15,

                cameraTargetPosition=[
                    0.15, 0, 0.55
                ]
            )

        validator = CollisionValidator(

            robot,

            joints,

            links,

            lower,

            upper,

            ground
        )

        # Initial configuration validation.

        valid, reason = (
            validator.check_current()
        )

        print("\n===== HOME VALIDATION =====")

        print(reason)

        if not valid:

            raise RuntimeError(

                "Home rejected: " + reason
            )

        target, goal_q = choose_target(

            fk,

            validator,

            lower,

            upper
        )

        start_position = position(
            fk, HOME
        )

        print("\n===== TARGET =====")

        print(
            "Start position:", start_position
        )

        print(
            "Target position:", target
        )

        print(

            "Target displacement (mm):",

            np.linalg.norm(

                target-start_position

            )*1000
        )

        if args.gui:

            create_target_marker(target)

        print("\n===== BUILD NMPC =====")

        build_start = perf_counter()

        controller = NMPCController(

            fk,

            lower,

            upper,

            velocity
        )

        print(

            "Build time:",

            perf_counter()-build_start,

            "s"
        )

        q = HOME.copy()

        previous_u = np.zeros(6)

        Q = [q.copy()]

        U = []

        P = [start_position.copy()]

        errors = [

            np.linalg.norm(

                start_position-target
            )
        ]

        solve_times = []

        iterations = []

        objectives = []

        prediction_ids = []

        status = "MAX_STEPS"

        print("\n===== NMPC CONTROL =====")

        for step in range(args.max_steps):

            if errors[-1] <= GOAL_TOLERANCE:

                status = "GOAL_REACHED"

                break

            try:

                result = controller.solve(

                    q,

                    target,

                    previous_u
                )

            except RuntimeError as exc:

                status = "SOLVER_FAILED"

                print(exc)

                break

            trajectory = result["trajectory"]

            # Validate the entire predicted path
            # before applying the first input.

            valid, reason = (

                validator.check_prediction(

                    trajectory
                )
            )

            if not valid:

                status = "COLLISION_REJECTED"

                print(

                    "Predicted trajectory rejected:",

                    reason
                )

                break

            if args.gui:

                prediction_ids = draw_prediction(

                    fk,

                    trajectory,

                    prediction_ids
                )

            # Receding horizon:
            # execute ONLY the first control step.

            u = result["u"]

            q_next = trajectory[1]

            execute_kinematic_step(

                robot,

                joints,

                q,

                q_next,

                args.gui
            )

            q = get_q(
                robot,
                joints
            )

            current_position = position(
                fk, q
            )

            if args.gui:

                p.addUserDebugLine(

                    P[-1].tolist(),

                    current_position.tolist(),

                    lineColorRGB=[0.1, 0.4, 1.0],

                    lineWidth=4
                )

            error = np.linalg.norm(

                current_position-target
            )

            Q.append(q.copy())

            U.append(u.copy())

            P.append(
                current_position.copy()
            )

            errors.append(
                float(error)
            )

            solve_times.append(

                result["solve_time_ms"]
            )

            iterations.append(

                result["iterations"]
            )

            objectives.append(

                result["objective"]
            )

            previous_u = u.copy()

            print(

                f"Step {step+1:03d} | "

                f"Error: {error*1000:8.3f} mm | "

                f"Solver: "

                f'{result["solve_time_ms"]:8.3f} ms | '

                f'Iter: {result["iterations"]:3d}',

                flush=True
            )

        if errors[-1] <= GOAL_TOLERANCE:

            status = "GOAL_REACHED"

        data = save_results(

            Q,

            U,

            P,

            errors,

            solve_times,

            iterations,

            objectives,

            target,

            goal_q,

            status
        )

        figures = [

            plot_results(
                data, target
            ),

            plot_trajectory(

                np.asarray(P),

                target
            )
        ]

        print(

            "\nResults:",

            OUTPUT.resolve()
        )

        print(

            "Kinematic simulation only. "

            "Not real robot control."
        )

        if args.plot:

            plt.show()

        if args.gui:

            try:

                input(
                    "\nPress Enter to close PyBullet..."
                )

            except EOFError:

                pass

        for fig in figures:

            plt.close(fig)

    finally:

        p.disconnect(client)


if __name__ == "__main__":

    main()
