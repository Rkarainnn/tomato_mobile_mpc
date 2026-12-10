import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p
import casadi as ca

import tm5_greenhouse_scene as scene
import virtual_tool as vt


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        default="results/nmpc_tcp_complete/T1"
    )

    parser.add_argument(
        "--speed", type=float, default=0.5
    )

    parser.add_argument(
        "--fps", type=int, default=30
    )

    args = parser.parse_args()

    if args.speed <= 0 or args.fps <= 0:
        parser.error("Speed and FPS must be positive.")

    source = Path(args.source)

    with np.load(
        source / "rigid_trajectory.npz"
    ) as data:

        Q = data["q_rad"].copy()
        P = data["position_m"].copy()
        T = data["time_s"].copy()
        target = data["target_m"].copy()

    summary = json.loads(
        (source / "rigid_summary.json").read_text()
    )

    tcp_fk = ca.Function.load(
        "results/tool_kinematics_v2/tcp_position.casadi"
    )

    assert len(Q) == len(T) == len(P)
    assert len(Q) >= 2
    assert np.all(np.diff(T) > 0)

    print("\n===== TCP REPLAY =====")
    print("Status:", summary["status"])
    print("Frames:", len(Q))
    print("Duration:", T[-1], "s")
    print("Final error:", summary["final_error_mm"], "mm")
    print("Fruit gap:",
          summary["final_target_clearance_mm"], "mm")

    p.connect(
        p.GUI,
        options=(
            "--background_color_red=0.90 "
            "--background_color_green=0.92 "
            "--background_color_blue=0.94"
        )
    )

    try:

        p.setRealTimeSimulation(0)

        p.configureDebugVisualizer(
            p.COV_ENABLE_GUI, 0
        )

        p.configureDebugVisualizer(
            p.COV_ENABLE_RENDERING, 0
        )

        p.configureDebugVisualizer(
            p.COV_ENABLE_SHADOWS, 1
        )

        p.configureDebugVisualizer(
            lightPosition=[-3, -2, 5]
        )

        scene.ROBOT_LOGOS.clear()
        scene.LABEL_IDS.clear()

        scene.scene()

        robot, joints, flange = scene.load_robot()

        tool = vt.create_tool(robot, flange)

        scene.setup_camera(
            SimpleNamespace(
                yaw=-145,
                pitch=-15,
                distance=1.35
            )
        )

        def set_q(q):

            for joint, value in zip(joints, q):

                p.resetJointState(
                    robot, joint, float(value)
                )

            vt.update_tool(
                robot, flange, tool
            )

            scene.update_robot_logos()

        set_q(Q[0])

        # Restore original robot logo
        try:

            eye, right, _ = scene.camera_geometry()

            scene.project_logo(
                robot, eye, right
            )

            scene.update_robot_logos()

        except Exception as error:

            print("Logo warning:", error)

        # Draw complete TCP trajectory
        for a, b in zip(P[:-1], P[1:]):

            p.addUserDebugLine(
                a.tolist(),
                b.tolist(),
                lineColorRGB=[0.1, 0.45, 1.0],
                lineWidth=2
            )

        # Target marker
        target_visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.004,
            rgbaColor=[1.0, 0.65, 0.0, 1.0]
        )

        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=target_visual,
            basePosition=target.tolist()
        )

        # Moving TCP marker
        tcp_visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.003,
            rgbaColor=[0.1, 0.8, 1.0, 1.0]
        )

        tcp_marker = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=tcp_visual,
            basePosition=P[0].tolist()
        )

        p.addUserDebugText(
            "T1 TCP Goal",
            (target + [0, 0, 0.06]).tolist(),
            textColorRGB=[0.9, 0.5, 0.0],
            textSize=1.2
        )

        def update_marker(q):

            tcp = np.asarray(
                tcp_fk(q)
            ).reshape(3)

            p.resetBasePositionAndOrientation(
                tcp_marker,
                tcp.tolist(),
                [0, 0, 0, 1]
            )

        p.configureDebugVisualizer(
            p.COV_ENABLE_RENDERING, 1
        )

        print("\nPlaying trajectory.")
        print("Blue line: TCP trajectory")
        print("Orange point: target")
        print("Cyan point: current TCP")

        time.sleep(1.0)

        # Smooth kinematic interpolation
        for i in range(len(Q)-1):

            dt = T[i+1] - T[i]

            duration = dt / args.speed

            frames = max(
                1,
                int(np.ceil(duration * args.fps))
            )

            for frame in range(1, frames+1):

                alpha = frame / frames

                q = (
                    (1-alpha)*Q[i]
                    + alpha*Q[i+1]
                )

                set_q(q)
                update_marker(q)

                time.sleep(duration / frames)

        # Hold final configuration
        set_q(Q[-1])
        update_marker(Q[-1])

        print("\n===== REPLAY COMPLETE =====")
        print("Final TCP:", vt.tcp_position(robot, flange))
        print("Target:", target)
        print("Press Ctrl+C to close.")

        while p.isConnected():

            time.sleep(0.1)

    except KeyboardInterrupt:

        pass

    finally:

        if p.isConnected():
            p.disconnect()


if __name__ == "__main__":
    main()
