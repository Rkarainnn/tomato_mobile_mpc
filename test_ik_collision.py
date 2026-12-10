
import argparse
import time
from types import SimpleNamespace

import numpy as np
import pybullet as p

import tm5_greenhouse_scene as env


# =====================================================
# 1. CONFIGURATION
# =====================================================

DT = 1 / 240

SAFE_DISTANCE = 0.010
IK_TOLERANCE = 0.005

PATH_SAMPLES = 100

Q_HOME = np.radians([
    0, -45, 90, 0, 45, 0
])


# =====================================================
# 2. ROBOT STATE
# =====================================================

def get_q(robot, joints):

    return np.array([
        p.getJointState(robot, j)[0]
        for j in joints
    ])


def set_q(robot, joints, q):

    for j, angle in zip(joints, q):

        p.resetJointState(
            robot,
            j,
            float(angle)
        )

    p.performCollisionDetection()


def get_tcp(robot, flange):

    state = p.getLinkState(
        robot,
        flange,
        computeForwardKinematics=True
    )

    return np.array(state[4])


def get_joint_limits(robot, joints):

    lower = []
    upper = []

    for j in joints:

        info = p.getJointInfo(
            robot, j
        )

        lo = info[8]
        hi = info[9]

        if lo >= hi:

            lo = -2*np.pi
            hi = 2*np.pi

        lower.append(lo)
        upper.append(hi)

    return (
        np.array(lower),
        np.array(upper)
    )


# =====================================================
# 3. INVERSE KINEMATICS
# =====================================================

def solve_ik(
    robot,
    joints,
    flange,
    target,
    seed
):

    lower, upper = get_joint_limits(
        robot, joints
    )

    set_q(
        robot,
        joints,
        seed
    )

    solution = p.calculateInverseKinematics(
        robot,
        flange,
        targetPosition=target.tolist(),

        lowerLimits=lower.tolist(),
        upperLimits=upper.tolist(),

        jointRanges=(
            upper-lower
        ).tolist(),

        restPoses=seed.tolist(),

        maxNumIterations=1000,
        residualThreshold=1e-6
    )

    q = np.array(
        solution[:len(joints)]
    )

    within_limits = bool(
        np.all(q >= lower-1e-6)
        and np.all(q <= upper+1e-6)
    )

    set_q(robot, joints, q)

    actual = get_tcp(
        robot,
        flange
    )

    error = np.linalg.norm(
        actual-target
    )

    return {
        "q": q,
        "actual": actual,
        "error": error,
        "success": (
            error < IK_TOLERANCE
            and within_limits
        )
    }


# =====================================================
# 4. RIGID OBSTACLE COLLISION DISTANCE
# =====================================================

def rigid_distance(robot):

    minimum = float("inf")
    nearest = None

    ground = env.HARD_IDS[0]

    for obstacle in env.HARD_IDS:

        points = p.getClosestPoints(
            bodyA=robot,
            bodyB=obstacle,
            distance=0.15
        )

        for contact in points:

            robot_link = contact[3]

            # Ignore intended mounting contact
            # between the robot base and floor.
            if (
                obstacle == ground
                and robot_link in [-1, 0]
            ):
                continue

            distance = contact[8]

            if distance < minimum:

                minimum = distance

                nearest = {
                    "link": robot_link,
                    "obstacle": obstacle,
                    "point_robot": contact[5],
                    "point_obstacle": contact[6]
                }

    return minimum, nearest


# =====================================================
# 5. CHECK JOINT INTERPOLATION PATH
# =====================================================

def check_path(
    robot,
    joints,
    flange,
    q_start,
    q_goal
):

    minimum = float("inf")
    collision_count = 0
    unsafe_count = 0

    positions = []
    clearances = []
    path = []

    for alpha in np.linspace(
        0, 1, PATH_SAMPLES
    ):

        q = (
            (1-alpha)*q_start
            + alpha*q_goal
        )

        set_q(
            robot,
            joints,
            q
        )

        distance, nearest = (
            rigid_distance(robot)
        )

        minimum = min(
            minimum,
            distance
        )

        if distance < 0:

            collision_count += 1

        if distance < SAFE_DISTANCE:

            unsafe_count += 1

        positions.append(
            get_tcp(robot, flange)
        )

        clearances.append(distance)
        path.append(q.copy())

    positions = np.array(positions)

    length = np.sum(
        np.linalg.norm(
            np.diff(
                positions, axis=0
            ),
            axis=1
        )
    )

    set_q(
        robot,
        joints,
        q_start
    )

    return {
        "path": np.array(path),
        "positions": positions,
        "clearances": np.array(clearances),
        "length": length,
        "minimum_distance": minimum,
        "collision_count": collision_count,
        "unsafe_count": unsafe_count,
        "safe": unsafe_count == 0
    }


# =====================================================
# 6. TARGET TEST
# =====================================================

def test_target(
    robot,
    joints,
    flange,
    target
):

    name = target["name"]

    center = np.array(
        target["center"]
    )

    radius = target["radius"]

    # Approach point on the robot-facing
    # side of the tomato.
    goal = center + np.array([
        -radius-0.045,
        0,
        0
    ])

    print("\n" + "="*50)

    print(
        f"Target {name}: "
        f"{target['case']}"
    )

    print(
        "Tomato center:",
        np.round(center, 4)
    )

    print(
        "Approach point:",
        np.round(goal, 4)
    )

    ik = solve_ik(
        robot,
        joints,
        flange,
        goal,
        Q_HOME
    )

    endpoint_distance, nearest = (
        rigid_distance(robot)
    )

    print(
        "IK error:",
        round(ik["error"]*1000, 3),
        "mm"
    )

    print(
        "IK:",
        "PASS" if ik["success"]
        else "FAIL"
    )

    print(
        "Joint angles (deg):",
        np.round(
            np.degrees(ik["q"]),
            2
        )
    )

    print(
        "Endpoint clearance:",
        round(
            endpoint_distance*1000,
            2
        ),
        "mm"
    )

    if not ik["success"]:

        set_q(
            robot, joints, Q_HOME
        )

        return None

    path = check_path(
        robot,
        joints,
        flange,
        Q_HOME,
        ik["q"]
    )

    print(
        "Path length:",
        round(path["length"], 4),
        "m"
    )

    print(
        "Minimum rigid clearance:",
        round(
            path["minimum_distance"]*1000,
            2
        ),
        "mm"
    )

    print(
        "Collision samples:",
        path["collision_count"],
        "/",
        PATH_SAMPLES
    )

    print(
        "Unsafe samples:",
        path["unsafe_count"],
        "/",
        PATH_SAMPLES
    )

    print(
        "Path:",
        "SAFE" if path["safe"]
        else "UNSAFE"
    )

    return {
        "name": name,
        "goal": goal,
        "ik": ik,
        "path": path
    }


# =====================================================
# 7. VISUALIZATION
# =====================================================

def draw_path(result):

    positions = result["path"]["positions"]
    distances = result["path"]["clearances"]

    for i in range(
        len(positions)-1
    ):

        # Red: collision
        # Orange: insufficient clearance
        # Blue: safe

        distance = min(
            distances[i],
            distances[i+1]
        )

        if distance < 0:

            color = [1, 0.1, 0.1]

        elif distance < SAFE_DISTANCE:

            color = [1, 0.55, 0.05]

        else:

            color = [0.1, 0.4, 1]

        p.addUserDebugLine(
            positions[i].tolist(),
            positions[i+1].tolist(),
            lineColorRGB=color,
            lineWidth=3,
            lifeTime=0
        )

    goal = result["goal"]

    # Mark the desired approach point
    p.addUserDebugPoints(
        [goal.tolist()],
        [[0.1, 0.4, 1]],
        pointSize=12,
        lifeTime=0
    )


# =====================================================
# 8. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        choices=["A", "B", "C", "D", "all"],
        default="all"
    )

    parser.add_argument(
        "--direct",
        action="store_true"
    )

    args = parser.parse_args()

    p.connect(
        p.DIRECT if args.direct else p.GUI
    )

    try:

        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)

        if not args.direct:

            p.configureDebugVisualizer(
                p.COV_ENABLE_GUI, 0
            )

            p.configureDebugVisualizer(
                p.COV_ENABLE_RENDERING, 0
            )

        # Import existing greenhouse
        env.scene()

        robot, joints, flange = (
            env.load_robot()
        )

        set_q(
            robot,
            joints,
            Q_HOME
        )

        # Validate the initial configuration
        distance, nearest = (
            rigid_distance(robot)
        )

        print(
            "\nHome clearance:",
            round(distance*1000, 2),
            "mm"
        )

        if distance < SAFE_DISTANCE:

            print(
                "WARNING: Initial configuration "
                "does not satisfy safety distance."
            )

        results = []

        for target in env.TARGETS:

            if (
                args.target != "all"
                and target["name"] != args.target
            ):

                continue

            result = test_target(
                robot,
                joints,
                flange,
                target
            )

            if result is not None:

                results.append(result)

        set_q(
            robot,
            joints,
            Q_HOME
        )

        print("\n===== SUMMARY =====")

        for result in results:

            print(
                result["name"],
                "IK:",
                "PASS",
                "| Path:",
                "SAFE"
                if result["path"]["safe"]
                else "UNSAFE"
            )

        if args.direct:

            return

        # Camera settings from previous scene
        env.setup_camera(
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

        env.labels()

        try:

            eye, right, _ = (
                env.camera_geometry()
            )

            env.project_logo(
                robot,
                eye,
                right
            )

        except Exception as error:

            print(
                "Logo warning:",
                error
            )

        # Draw all tested paths
        for result in results:

            draw_path(result)

        print(
            "\nBlue: Safe path"
        )

        print(
            "Orange: Insufficient clearance"
        )

        print(
            "Red: Collision"
        )

        print(
            "Kinematic preview only."
        )

        while p.isConnected():

            env.update_robot_logos()

            time.sleep(DT)

    except KeyboardInterrupt:

        pass

    finally:

        if p.isConnected():

            p.disconnect()


if __name__ == "__main__":

    main()
