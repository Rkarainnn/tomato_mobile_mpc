
import json
import numpy as np
import pybullet as p

from pathlib import Path

import virtual_tool as vt
import tm5_greenhouse_scene as scene


OUTPUT = Path("results/tool_mount")

AXES = {
    "+X": [1, 0, 0],
    "-X": [-1, 0, 0],
    "+Y": [0, 1, 0],
    "-Y": [0, -1, 0],
    "+Z": [0, 0, 1],
    "-Z": [0, 0, -1]
}

OFFSETS = [
    0.000,
    0.005,
    0.010,
    0.015,
    0.020,
    0.025,
    0.030,
    0.040,
    0.050
]

QUERY_DISTANCE = 0.15


# =====================================================
# 1. ROTATE CAPSULE TO DESIRED AXIS
# =====================================================

def axis_quaternion(axis):

    z = np.array([0., 0., 1.])

    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)

    dot = float(np.dot(z, axis))

    if dot > 1-1e-10:
        return [0, 0, 0, 1]

    if dot < -1+1e-10:
        return [1, 0, 0, 0]

    cross = np.cross(z, axis)

    quat = np.r_[cross, 1+dot]

    quat /= np.linalg.norm(quat)

    return quat.tolist()


# =====================================================
# 2. UPDATE CANDIDATE TOOL POSE
# =====================================================

def set_candidate(
    robot,
    flange,
    tool,
    axis,
    offset
):

    pf, Rf, qf = vt.flange_transform(
        robot,
        flange
    )

    axis = np.asarray(axis, dtype=float)

    local_center = axis * (
        offset + vt.TOOL_LENGTH/2
    )

    local_rotation = axis_quaternion(axis)

    center, orientation = p.multiplyTransforms(

        pf.tolist(),
        qf,

        local_center.tolist(),
        local_rotation
    )

    p.resetBasePositionAndOrientation(
        tool,
        center,
        orientation
    )

    p.performCollisionDetection()

    tcp = pf + Rf @ (
        axis * (offset + vt.TOOL_LENGTH)
    )

    return tcp


# =====================================================
# 3. CHECK ALL ROBOT LINKS
# =====================================================

def robot_distances(robot, tool):

    results = []

    for link in range(
        -1,
        p.getNumJoints(robot)
    ):

        points = p.getClosestPoints(

            bodyA=tool,

            bodyB=robot,

            distance=QUERY_DISTANCE,

            linkIndexB=link
        )

        if not points:
            continue

        closest = min(
            points,
            key=lambda x: x[8]
        )

        name = (
            p.getJointInfo(
                robot,
                link
            )[12].decode()

            if link >= 0

            else "base"
        )

        results.append({

            "link_index": link,

            "link_name": name,

            "distance_m":
                float(closest[8]),

            "point_on_tool_m":
                list(closest[5]),

            "point_on_robot_m":
                list(closest[6])
        })

    return sorted(
        results,
        key=lambda x: x["distance_m"]
    )


# =====================================================
# 4. CHECK RIGID ENVIRONMENT
# =====================================================

def environment_distances(tool):

    results = []

    for body in scene.HARD_IDS:

        points = p.getClosestPoints(

            bodyA=tool,

            bodyB=body,

            distance=QUERY_DISTANCE
        )

        if not points:
            continue

        distance = min(
            pt[8] for pt in points
        )

        results.append({

            "body_id": int(body),

            "distance_m": float(distance)
        })

    return sorted(
        results,
        key=lambda x: x["distance_m"]
    )


# =====================================================
# 5. PRINT ORIGINAL COLLISION DETAILS
# =====================================================

def inspect_original(
    robot,
    flange,
    tool
):

    print("\n===== ORIGINAL MOUNT =====")

    set_candidate(
        robot,
        flange,
        tool,
        AXES["+Z"],
        0
    )

    pf, Rf, _ = vt.flange_transform(
        robot,
        flange
    )

    for result in robot_distances(
        robot,
        tool
    ):

        print(
            result["link_name"],
            "| Distance:",
            round(
                result["distance_m"]*1000,
                4
            ),
            "mm"
        )

        if result["distance_m"] < 0:

            tool_point = np.asarray(
                result["point_on_tool_m"]
            )

            robot_point = np.asarray(
                result["point_on_robot_m"]
            )

            local_tool = Rf.T @ (
                tool_point-pf
            )

            local_robot = Rf.T @ (
                robot_point-pf
            )

            print(
                "  Tool point in flange frame (mm):",
                local_tool*1000
            )

            print(
                "  Robot point in flange frame (mm):",
                local_robot*1000
            )

    print("\n===== FLANGE COLLISION SHAPE =====")

    print(
        p.getCollisionShapeData(
            robot,
            flange
        )
    )

    print("\n===== LINK 6 COLLISION SHAPE =====")

    print(
        p.getCollisionShapeData(
            robot,
            6
        )
    )


# =====================================================
# 6. SCAN MOUNTING CANDIDATES
# =====================================================

def test_candidates(
    robot,
    flange,
    tool
):

    results = []

    print("\n===== TOOL MOUNT SCAN =====")

    for name, axis in AXES.items():

        print(f"\n--- Axis {name} ---")

        for offset in OFFSETS:

            tcp = set_candidate(

                robot,
                flange,
                tool,
                axis,
                offset
            )

            robot_report = robot_distances(
                robot,
                tool
            )

            env_report = environment_distances(
                tool
            )

            robot_min = min(

                (
                    r["distance_m"]
                    for r in robot_report
                ),

                default=QUERY_DISTANCE
            )

            env_min = min(

                (
                    r["distance_m"]
                    for r in env_report
                ),

                default=QUERY_DISTANCE
            )

            passed = (

                robot_min >= -1e-5

                and env_min >= 0.020
            )

            closest = (

                robot_report[0]["link_name"]

                if robot_report

                else "none within query"
            )

            print(

                f"Offset {offset*1000:5.1f} mm | "

                f"Robot {robot_min*1000:8.3f} mm | "

                f"Env {env_min*1000:8.3f} mm | "

                f"{closest} | "

                f"{'PASS' if passed else 'FAIL'}"
            )

            results.append({

                "axis_name": name,

                "axis": axis,

                "offset_m": offset,

                "tcp_m": tcp.tolist(),

                "robot_min_distance_m":
                    robot_min,

                "environment_min_distance_m":
                    env_min,

                "robot_report": robot_report,

                "environment_report": env_report,

                "passed": bool(passed)
            })

    return results


# =====================================================
# 7. SUMMARY
# =====================================================

def summarize(results):

    print("\n===== AXIS SUMMARY =====")

    for axis_name in AXES:

        candidates = [

            r for r in results

            if r["axis_name"] == axis_name

            and r["passed"]
        ]

        if not candidates:

            print(
                axis_name,
                "| No passing candidate"
            )

            continue

        best = min(

            candidates,

            key=lambda r: r["offset_m"]
        )

        print(

            f"{axis_name} | "

            f"Minimum passing offset: "

            f"{best['offset_m']*1000:.1f} mm | "

            f"Robot clearance: "

            f"{best['robot_min_distance_m']*1000:.3f} mm"
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    path = OUTPUT / "mount_scan.json"

    path.write_text(

        json.dumps(
            results,
            indent=4
        ),

        encoding="utf-8"
    )

    print("\nSaved:", path)

    print(
        "Diagnostic only. "
        "Original tool model was not modified."
    )


# =====================================================
# 8. MAIN
# =====================================================

def main():

    client = p.connect(p.DIRECT)

    if client < 0:
        raise RuntimeError(
            "PyBullet connection failed."
        )

    try:

        p.setRealTimeSimulation(0)

        scene.scene()

        robot, joints, flange = (
            scene.load_robot()
        )

        tool = vt.create_tool(
            robot,
            flange
        )

        inspect_original(
            robot,
            flange,
            tool
        )

        results = test_candidates(
            robot,
            flange,
            tool
        )

        summarize(results)

    finally:

        if p.isConnected():
            p.disconnect()


if __name__ == "__main__":

    main()
