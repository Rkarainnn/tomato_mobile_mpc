
import argparse
import json
import time

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p
import matplotlib.pyplot as plt

import tm5_greenhouse_scene as scene


# =====================================================
# 1. CONFIGURATION
# =====================================================

FPS = 60

COLORS = [
    "#397fc1",
    "#d89b45",
    "#659c54",
    "#c94e49",
    "#987eb5",
    "#65717c"
]


# =====================================================
# 2. LOAD NMPC TRAJECTORY
# =====================================================

def load_trajectory(directory):

    path = directory / "rigid_trajectory.npz"

    summary_path = directory / "rigid_summary.json"

    if not path.is_file():
        raise FileNotFoundError(path)

    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)

    summary = json.loads(
        summary_path.read_text()
    )

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        Q = data["q_rad"].copy()

        U = data["u_rad_s"].copy()

        P = data["position_m"].copy()

        T = data["time_s"].copy()

        target = data["target_m"].copy()

    if Q.ndim != 2 or Q.shape[1] != 6:

        raise RuntimeError(
            "Invalid joint trajectory shape."
        )

    if len(Q) < 2:

        raise RuntimeError(
            "No accepted motion to replay."
        )

    if len(T) != len(Q):

        raise RuntimeError(
            "Invalid time array."
        )

    if P.shape != (len(Q), 3):

        raise RuntimeError(
            "Invalid position array."
        )

    if U.shape != (len(Q)-1, 6):

        raise RuntimeError(
            "Invalid velocity array."
        )

    if target.shape != (3,):

        raise RuntimeError(
            "Invalid target position."
        )

    for array in [Q, U, P, T, target]:

        if not np.isfinite(array).all():

            raise RuntimeError(
                "Trajectory contains invalid values."
            )

    if np.any(np.diff(T) <= 0):

        raise RuntimeError(
            "Invalid time intervals."
        )

    if summary["executed_steps"] != len(Q)-1:

        raise RuntimeError(
            "Trajectory and summary mismatch."
        )

    print("\n===== TRAJECTORY =====")

    print("Controller:", summary["controller"])

    print("Status:", summary["status"])

    print("Accepted steps:", len(Q)-1)

    print("Simulated duration:", T[-1]-T[0], "s")

    print(
        "Final error:",
        summary["final_error_mm"],
        "mm"
    )

    if summary["status"] != "GOAL_REACHED":

        print(
            "WARNING: Replaying accepted portion "
            "of an incomplete trajectory."
        )

    return Q, U, P, T, target, summary


# =====================================================
# 3. ORIGINAL GREENHOUSE SCENE
# =====================================================

def initialize_scene():

    p.setRealTimeSimulation(0)

    p.configureDebugVisualizer(
        p.COV_ENABLE_GUI,
        0
    )

    p.configureDebugVisualizer(
        p.COV_ENABLE_RENDERING,
        0
    )

    p.configureDebugVisualizer(
        p.COV_ENABLE_SHADOWS,
        1
    )

    p.configureDebugVisualizer(
        lightPosition=[-3, -2, 5]
    )

    scene.ROBOT_LOGOS.clear()

    scene.LABEL_IDS.clear()

    # Original tomato greenhouse

    scene.scene()

    # Original robot color and appearance

    robot, joints, flange = scene.load_robot()

    # Original camera view

    scene.setup_camera(
        SimpleNamespace(
            yaw=-145,
            pitch=-15,
            distance=1.35
        )
    )

    p.configureDebugVisualizer(
        p.COV_ENABLE_RENDERING,
        1
    )

    return robot, joints, flange


# =====================================================
# 4. SET ROBOT CONFIGURATION
# =====================================================

def set_joints(robot, joints, q):

    for joint, value in zip(joints, q):

        p.resetJointState(
            robot,
            joint,
            float(value)
        )

    scene.update_robot_logos()


# =====================================================
# 5. RESTORE NTU LCL LOGO
# =====================================================

def initialize_logo(robot):

    time.sleep(0.2)

    try:

        eye, right, _ = (
            scene.camera_geometry()
        )

        scene.project_logo(
            robot,
            eye,
            right
        )

        scene.update_robot_logos()

        print("NTU LCL logo: PASS")

    except Exception as error:

        print("Logo warning:", error)


# =====================================================
# 6. DRAW TOMATO AND APPROACH TARGET
# =====================================================

def draw_target(target, summary):

    visual = p.createVisualShape(

        p.GEOM_SPHERE,

        radius=0.012,

        rgbaColor=[
            1.0,
            0.65,
            0.05,
            1
        ]
    )

    p.createMultiBody(

        baseMass=0,

        baseCollisionShapeIndex=-1,

        baseVisualShapeIndex=visual,

        basePosition=target.tolist()
    )

    center = np.asarray(
        summary["tomato_center_m"]
    )

    p.addUserDebugLine(

        target.tolist(),

        center.tolist(),

        lineColorRGB=[
            1.0, 0.6, 0.1
        ],

        lineWidth=2
    )

    p.addUserDebugText(

        summary["target_id"],

        (center+[0, 0, 0.055]).tolist(),

        textColorRGB=[
            0.9, 0.1, 0.1
        ],

        textSize=1.3
    )

    p.addUserDebugText(

        "Approach",

        (target+[0, 0, 0.06]).tolist(),

        textColorRGB=[
            0.85, 0.45, 0.05
        ],

        textSize=1.1
    )


# =====================================================
# 7. DRAW SAVED MOTION PATH
# =====================================================

def draw_trajectory(P):

    for a, b in zip(
        P[:-1],
        P[1:]
    ):

        p.addUserDebugLine(

            a.tolist(),

            b.tolist(),

            lineColorRGB=[
                0.1, 0.45, 1.0
            ],

            lineWidth=3
        )


# =====================================================
# 8. SMOOTH TRAJECTORY REPLAY
# =====================================================

def replay(
    robot,
    joints,
    Q,
    T,
    speed,
    fps
):

    duration = T[-1]-T[0]

    frames = max(
        1,
        int(
            np.ceil(
                duration / speed * fps
            )
        )
    )

    playback_times = np.linspace(

        T[0],

        T[-1],

        frames+1
    )

    print("\n===== REPLAY =====")

    print("Playback speed:", speed)

    print("Target FPS:", fps)

    print("Frames:", len(playback_times))

    start = time.perf_counter()

    for t in playback_times:

        if not p.isConnected():
            return

        # Joint-space linear interpolation.
        # Preserve the original motion segments.

        q = np.array([

            np.interp(
                t,
                T,
                Q[:, j]
            )

            for j in range(6)
        ])

        set_joints(
            robot,
            joints,
            q
        )

        deadline = (
            start
            + (t-T[0])/speed
        )

        delay = (
            deadline
            - time.perf_counter()
        )

        if delay > 0:

            time.sleep(delay)

    elapsed = (
        time.perf_counter()-start
    )

    print("Replay complete.")

    print(
        "Average update rate:",
        round(
            len(playback_times)
            / max(elapsed, 1e-9),
            2
        ),
        "Hz"
    )


# =====================================================
# 9. JOINT MOTION ANALYSIS
# =====================================================

def plot_motion(
    directory,
    Q,
    U,
    T,
    P,
    target
):

    dt = np.diff(T)

    velocity = (

        np.diff(Q, axis=0)

        / dt[:, None]
    )

    mid_time = (

        T[:-1]+T[1:]

    )/2

    if len(velocity) >= 2:

        acceleration = (

            np.diff(
                velocity,
                axis=0
            )

            / np.diff(
                mid_time
            )[:, None]
        )

        acceleration_time = (

            mid_time[:-1]

            + mid_time[1:]

        )/2

    else:

        acceleration = np.empty(
            (0, 6)
        )

        acceleration_time = np.empty(0)

    errors = np.linalg.norm(

        P-target,

        axis=1
    )

    fig, axes = plt.subplots(

        2, 2,

        figsize=(15, 10),

        layout="constrained"
    )

    # Joint angles

    for j in range(6):

        axes[0, 0].plot(

            T,

            np.rad2deg(Q[:, j]),

            color=COLORS[j],

            label=f"q{j+1}"
        )

        # Joint velocities

        axes[0, 1].plot(

            mid_time,

            velocity[:, j],

            color=COLORS[j],

            label=f"q{j+1}"
        )

        # Joint accelerations

        if len(acceleration):

            axes[1, 0].plot(

                acceleration_time,

                acceleration[:, j],

                color=COLORS[j],

                label=f"q{j+1}"
            )

    axes[0, 0].set_title(
        "A. Joint Positions"
    )

    axes[0, 0].set_ylabel(
        "Angle (deg)"
    )

    axes[0, 1].set_title(
        "B. Joint Velocity"
    )

    axes[0, 1].set_ylabel(
        "Velocity (rad/s)"
    )

    axes[0, 1].axhline(

        0.35,

        color="red",

        linestyle="--",

        label="Velocity limit"
    )

    axes[0, 1].axhline(

        -0.35,

        color="red",

        linestyle="--"
    )

    axes[1, 0].set_title(
        "C. Discrete Joint Acceleration"
    )

    axes[1, 0].set_ylabel(
        "Acceleration (rad/s²)"
    )

    if not len(acceleration):

        axes[1, 0].text(

            0.5, 0.5,

            "Insufficient motion steps",

            transform=axes[1, 0].transAxes,

            ha="center"
        )

    # Tracking errors

    axes[1, 1].plot(

        T,

        errors*1000,

        color="#397fc1",

        linewidth=2
    )

    axes[1, 1].axhline(

        5,

        color="green",

        linestyle="--",

        label="5 mm tolerance"
    )

    axes[1, 1].set_title(
        "D. Tracking Error"
    )

    axes[1, 1].set_ylabel(
        "Error (mm)"
    )

    for ax in axes.ravel():

        ax.set_xlabel(
            "Simulated time (s)"
        )

        ax.grid(alpha=0.25)

        if ax.get_legend_handles_labels()[0]:

            ax.legend(ncol=2)

    fig.suptitle(

        "NTU LCL | NMPC Motion Smoothness",

        fontsize=17
    )

    output = (
        directory
        / "motion_smoothness.png"
    )

    fig.savefig(

        output,

        dpi=220
    )

    plt.close(fig)

    # Save numerical analysis

    metrics = {

        "executed_steps":
            int(len(Q)-1),

        "initial_error_mm":
            float(errors[0]*1000),

        "final_error_mm":
            float(errors[-1]*1000),

        "max_velocity_rad_s":
            float(
                np.max(
                    np.abs(velocity)
                )
            ),

        "max_acceleration_rad_s2":
            float(
                np.max(
                    np.abs(acceleration)
                )
            ) if len(acceleration) else None,

        "velocity_consistency_error_rad_s":
            float(
                np.max(
                    np.abs(velocity-U)
                )
            ),

        "joint_path_length_rad":
            float(
                np.sum(
                    np.linalg.norm(
                        np.diff(Q, axis=0),
                        axis=1
                    )
                )
            ),

        "ee_path_length_m":
            float(
                np.sum(
                    np.linalg.norm(
                        np.diff(P, axis=0),
                        axis=1
                    )
                )
            ),

        "interpolation":
            "piecewise linear",

        "dynamic_control_validated":
            False
    }

    (
        directory / "motion_metrics.json"
    ).write_text(

        json.dumps(
            metrics,
            indent=4
        ),

        encoding="utf-8"
    )

    print("\n===== MOTION ANALYSIS =====")

    for key, value in metrics.items():

        print(key, ":", value)

    print("Motion figure:", output)


# =====================================================
# 10. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--source",

        default="results/nmpc_rigid_v4"
    )

    parser.add_argument(

        "--speed",

        type=float,

        default=0.5
    )

    parser.add_argument(

        "--fps",

        type=int,

        default=FPS
    )

    parser.add_argument(

        "--analysis-only",

        action="store_true"
    )

    args = parser.parse_args()

    if not np.isfinite(args.speed) or args.speed <= 0:

        parser.error(
            "Speed must be positive and finite."
        )

    if args.fps <= 0:

        parser.error(
            "FPS must be positive."
        )

    plt.switch_backend("Agg")

    directory = Path(args.source)

    Q, U, P, T, target, summary = (
        load_trajectory(directory)
    )

    plot_motion(

        directory,

        Q,

        U,

        T,

        P,

        target
    )

    if args.analysis_only:

        return

    client = p.connect(

        p.GUI,

        options=(

            "--background_color_red=0.90 "

            "--background_color_green=0.92 "

            "--background_color_blue=0.94"
        )
    )

    if client < 0:

        raise RuntimeError(
            "Cannot open PyBullet GUI."
        )

    try:

        robot, joints, flange = (
            initialize_scene()
        )

        set_joints(

            robot,

            joints,

            Q[0]
        )

        initialize_logo(robot)

        draw_target(

            target,

            summary
        )

        draw_trajectory(P)

        while p.isConnected():

            # Reset before replay

            set_joints(

                robot,

                joints,

                Q[0]
            )

            time.sleep(0.5)

            replay(

                robot,

                joints,

                Q,

                T,

                args.speed,

                args.fps
            )

            command = input(

                "\nEnter: replay again | q: quit: "

            ).strip().lower()

            if command == "q":

                break

    except (
        KeyboardInterrupt,
        EOFError
    ):

        pass

    finally:

        if p.isConnected():

            p.disconnect()


if __name__ == "__main__":

    main()
