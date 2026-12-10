
import argparse
import json
import time

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p

import tm5_greenhouse_scene as scene
import virtual_tool as vt


OUTPUT = Path(
    "results/virtual_tool"
)


# =====================================================
# 1. TEST CONFIGURATIONS
# =====================================================

TEST_POSES = [

    [0, -45, 90, 0, 45, 0],

    [15, -45, 90, 0, 45, 0],

    [-15, -45, 90, 0, 45, 0],

    [0, -35, 80, 0, 45, 0],

    [0, -45, 90, 15, 45, 0],

    [0, -45, 90, 0, 60, 0]
]


def set_q(robot, joints, q):

    for j, value in zip(joints, q):

        p.resetJointState(
            robot,
            j,
            float(value)
        )


# =====================================================
# 2. VALIDATE TOOL GEOMETRY
# =====================================================

def validate_tool(
    robot,
    joints,
    flange,
    tool
):

    print("\n===== TOOL VALIDATION =====")

    results = []

    for i, pose in enumerate(TEST_POSES):

        q = np.radians(pose)

        set_q(
            robot,
            joints,
            q
        )

        vt.update_tool(
            robot,
            flange,
            tool
        )

        position, rotation, _ = (
            vt.flange_transform(
                robot,
                flange
            )
        )

        tcp = vt.tcp_position(
            robot,
            flange
        )

        direction = vt.tcp_direction(
            robot,
            flange
        )

        capsule = vt.world_capsule(
            robot,
            flange
        )

        a = np.asarray(
            capsule["endpoint_a_m"]
        )

        b = np.asarray(
            capsule["endpoint_b_m"]
        )

        radius = capsule["radius_m"]

        tool_center, _ = (
            p.getBasePositionAndOrientation(
                tool
            )
        )

        length = np.linalg.norm(
            tcp-position
        )

        length_error = abs(
            length-vt.TCP_LENGTH
        )

        capsule_length = (
            np.linalg.norm(b-a)
            + 2*radius
        )

        capsule_error = abs(
            capsule_length
            - vt.TOOL_LENGTH
        )

        tip_error = np.linalg.norm(

            b + radius*direction

            - tcp
        )

        center_error = np.linalg.norm(

            np.asarray(tool_center)

            - (a+b)/2
        )

        passed = (

            length_error < 1e-6

            and capsule_error < 1e-6

            and tip_error < 1e-6

            and center_error < 1e-6
        )

        print(

            f"Pose {i+1:02d} | "

            f"Length: {length*1000:.3f} mm | "

            f"TCP error: {tip_error*1000:.6f} mm | "

            f"{'PASS' if passed else 'FAIL'}"
        )

        results.append({

            "pose_deg": pose,

            "tcp_m": tcp.tolist(),

            "direction": direction.tolist(),

            "length_error_mm":
                float(length_error*1000),

            "capsule_error_mm":
                float(capsule_error*1000),

            "tip_error_mm":
                float(tip_error*1000),

            "center_error_mm":
                float(center_error*1000),

            "passed": bool(passed)
        })

    set_q(
        robot,
        joints,
        np.radians(TEST_POSES[0])
    )

    vt.update_tool(
        robot,
        flange,
        tool
    )

    return results


# =====================================================
# 3. DRAW TCP MARKER
# =====================================================

def draw_tcp(robot, flange):

    position, _, _ = (
        vt.flange_transform(
            robot,
            flange
        )
    )

    tcp = vt.tcp_position(
        robot,
        flange
    )

    direction = vt.tcp_direction(
        robot,
        flange
    )

    p.addUserDebugLine(

        position.tolist(),

        (
            tcp+direction*0.035
        ).tolist(),

        lineColorRGB=[
            0.1, 0.5, 1.0
        ],

        lineWidth=3
    )

    visual = p.createVisualShape(

        p.GEOM_SPHERE,

        radius=0.005,

        rgbaColor=[
            1.0, 0.6, 0.0, 1
        ]
    )

    p.createMultiBody(

        baseMass=0,

        baseCollisionShapeIndex=-1,

        baseVisualShapeIndex=visual,

        basePosition=tcp.tolist()
    )

    p.addUserDebugText(

        "TCP",

        (
            tcp+[0, 0, 0.035]
        ).tolist(),

        textColorRGB=[
            0.9, 0.45, 0.0
        ],

        textSize=1.3
    )


# =====================================================
# 4. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gui",
        action="store_true"
    )

    args = parser.parse_args()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    client = p.connect(

        p.GUI if args.gui else p.DIRECT,

        options=(

            "--background_color_red=0.90 "

            "--background_color_green=0.92 "

            "--background_color_blue=0.94"
        )
    )

    if client < 0:

        raise RuntimeError(
            "Cannot connect PyBullet."
        )

    try:

        p.setRealTimeSimulation(0)

        scene.ROBOT_LOGOS.clear()
        scene.LABEL_IDS.clear()

        if args.gui:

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

        scene.scene()

        robot, joints, flange = (
            scene.load_robot()
        )

        tool = vt.create_tool(
            robot,
            flange
        )

        results = validate_tool(

            robot,

            joints,

            flange,

            tool
        )

        J = vt.numerical_tcp_jacobian(

            robot,

            joints,

            flange
        )

        position, _, _ = (
            vt.flange_transform(
                robot,
                flange
            )
        )

        tcp = vt.tcp_position(
            robot,
            flange
        )

        direction = vt.tcp_direction(
            robot,
            flange
        )

        print("\n===== HOME TOOL STATE =====")

        print("Flange position:", position)

        print("TCP position:", tcp)

        print("TCP direction:", direction)

        print(
            "TCP Jacobian shape:",
            J.shape
        )

        print(J)

        summary = {

            "tool_length_m":
                vt.TOOL_LENGTH,

            "mount_offset_m":
                vt.MOUNT_OFFSET,

            "tcp_length_m":
                vt.TCP_LENGTH,

            "tool_radius_m":
                vt.TOOL_RADIUS,

            "tool_axis_flange":
                vt.TOOL_AXIS.tolist(),

            "local_capsule":
                vt.local_capsule(),

            "home_flange_m":
                position.tolist(),

            "home_tcp_m":
                tcp.tolist(),

            "home_tool_direction":
                direction.tolist(),

            "tcp_jacobian":
                J.tolist(),

            "test_poses":
                results,

            "geometry_validation_passed":
                all(r["passed"] for r in results),

            "axis_physically_confirmed":
                False,

            "nmpc_integration_validated":
                False,

            "collision_free_motion_validated":
                False
        }

        path = OUTPUT / "tool_model.json"

        path.write_text(

            json.dumps(
                summary,
                indent=4
            ),

            encoding="utf-8"
        )

        print("\n===== FINAL RESULTS =====")

        print(

            "Geometry validation:",

            "PASS"
            if summary["geometry_validation_passed"]
            else "FAIL"
        )

        print("Saved:", path)

        if not args.gui:
            return

        scene.setup_camera(
            SimpleNamespace(
                yaw=-145,
                pitch=-15,
                distance=1.35
            )
        )

        p.configureDebugVisualizer(
            p.COV_ENABLE_RENDERING, 1
        )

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

        except Exception as error:

            print(
                "Logo warning:",
                error
            )

        draw_tcp(
            robot,
            flange
        )

        print("\nVirtual tool scene ready.")

        print("Press Ctrl+C to exit.")

        # Static kinematic inspection.
        # No physical dynamics are simulated.

        while p.isConnected():

            vt.update_tool(

                robot,

                flange,

                tool
            )

            time.sleep(1/30)

    except KeyboardInterrupt:

        pass

    finally:

        if p.isConnected():

            p.disconnect()


if __name__ == "__main__":

    main()
