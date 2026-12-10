
import json
from pathlib import Path

import casadi as ca
import numpy as np
import pybullet as p

import virtual_tool as vt
import tm5_greenhouse_scene as scene


# =====================================================
# 1. PARAMETERS
# =====================================================

SOURCE = Path(
    "results/symbolic_kinematics"
)

OUTPUT = Path(
    "results/tool_kinematics_v2"
)

HOME = np.radians([
    0, -45, 90, 0, 45, 0
])

POSITION_TOL = 1e-5
DIRECTION_TOL = 1e-5
JACOBIAN_TOL = 1e-3

RANDOM_SEED = 42
RANDOM_POSES = 30


# =====================================================
# 2. LOAD ORIGINAL CASADI FUNCTIONS
# =====================================================

def load_original_functions():

    fk_path = SOURCE / "fk.casadi"

    capsule_path = (
        SOURCE / "capsule_fk.casadi"
    )

    metadata_path = (
        SOURCE / "kinematics_metadata.json"
    )

    for path in [
        fk_path,
        capsule_path,
        metadata_path
    ]:

        if not path.is_file():

            raise FileNotFoundError(path)

    fk = ca.Function.load(
        str(fk_path)
    )

    capsule_fk = ca.Function.load(
        str(capsule_path)
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    print("\n===== ORIGINAL FUNCTIONS =====")

    print("FK:", fk)

    print("Capsule FK:", capsule_fk)

    print("Joint names:", metadata["joint_names"])

    print(
        "Original capsule count:",
        len(metadata["capsule_ids"])
    )

    if fk.n_in() != 1:

        raise RuntimeError(
            "Unexpected original FK inputs."
        )

    if fk.numel_in(0) != 6:

        raise RuntimeError(
            "Expected six joint variables."
        )

    if len(metadata["capsule_ids"]) != 7:

        raise RuntimeError(
            "Expected seven original capsules."
        )

    return fk, capsule_fk, metadata


# =====================================================
# 3. RESOLVE ORIGINAL FLANGE FK FORMAT
# =====================================================

def resolve_flange_transform(fk, q):

    values = fk(q)

    if not isinstance(values, (list, tuple)):

        values = [values]

    # Case A: homogeneous transformation

    for value in values:

        if value.shape == (4, 4):

            return (
                value[:3, 3],
                value[:3, :3]
            )

    # Case B: 3x4 transformation

    for value in values:

        if value.shape == (3, 4):

            return (
                value[:, 3],
                value[:, :3]
            )

    # Case C: separate position and rotation

    position = None
    rotation = None

    for value in values:

        if value.shape == (3, 3):

            rotation = value

        elif value.numel() == 3:

            position = ca.reshape(
                value,
                3,
                1
            )

    if (
        position is not None
        and rotation is not None
    ):

        return position, rotation

    raise RuntimeError(

        "Unsupported FK output structure. "
        f"Output shapes: {[v.shape for v in values]}"
    )


# =====================================================
# 4. BUILD SYMBOLIC TCP FUNCTIONS
# =====================================================

def build_functions(
    original_fk,
    original_capsule_fk
):

    q = ca.SX.sym(
        "q",
        6
    )

    pf, Rf = resolve_flange_transform(
        original_fk,
        q
    )

    axis = ca.DM(
        vt.TOOL_AXIS
    )

    direction = ca.mtimes(
        Rf,
        axis
    )

    tcp = (

        pf

        + vt.TCP_LENGTH
        * direction
    )

    tool_a = (

        pf

        + (vt.MOUNT_OFFSET + vt.TOOL_RADIUS)
        * direction
    )

    tool_b = (

        pf

        + (
            vt.MOUNT_OFFSET
            + vt.TOOL_LENGTH
            - vt.TOOL_RADIUS
        )
        * direction
    )

    original_A, original_B = (
        original_capsule_fk(q)
    )

    if original_A.shape != (3, 7):

        raise RuntimeError(
            f"Unexpected A shape: "
            f"{original_A.shape}"
        )

    if original_B.shape != (3, 7):

        raise RuntimeError(
            f"Unexpected B shape: "
            f"{original_B.shape}"
        )

    adapter_a = pf

    adapter_b = (
        pf + vt.MOUNT_OFFSET * direction
    )

    A8 = ca.horzcat(
        original_A,
        tool_a,
        adapter_a
    )

    B8 = ca.horzcat(
        original_B,
        tool_b,
        adapter_b
    )

    J_tcp = ca.jacobian(
        tcp,
        q
    )

    J_direction = ca.jacobian(
        direction,
        q
    )

    functions = {

        "flange_position":

            ca.Function(
                "flange_position",
                [q],
                [pf]
            ),

        "flange_rotation":

            ca.Function(
                "flange_rotation",
                [q],
                [Rf]
            ),

        "tcp_fk":

            ca.Function(
                "tcp_fk",
                [q],
                [tcp, direction]
            ),

        "tcp_position":

            ca.Function(
                "tcp_position",
                [q],
                [tcp]
            ),

        "tcp_direction":

            ca.Function(
                "tcp_direction",
                [q],
                [direction]
            ),

        "tcp_jacobian":

            ca.Function(
                "tcp_jacobian",
                [q],
                [J_tcp]
            ),

        "tcp_direction_jacobian":

            ca.Function(
                "tcp_direction_jacobian",
                [q],
                [J_direction]
            ),

        "tool_capsule_fk":

            ca.Function(
                "tool_capsule_fk",
                [q],
                [tool_a, tool_b]
            ),

        "adapter_capsule_fk":

            ca.Function(
                "adapter_capsule_fk",
                [q],
                [adapter_a, adapter_b]
            ),

        "capsule_fk_9":

            ca.Function(
                "capsule_fk_9",
                [q],
                [A8, B8]
            )
    }

    return functions


# =====================================================
# 5. NUMERICAL SUPPORT
# =====================================================

def vector(value):

    return np.asarray(
        value,
        dtype=float
    ).reshape(-1)


def set_q(robot, joints, q):

    for joint, value in zip(
        joints,
        q
    ):

        p.resetJointState(
            robot,
            joint,
            float(value)
        )


def get_joint_limits(
    robot,
    joints
):

    lower = []
    upper = []

    for joint in joints:

        info = p.getJointInfo(
            robot,
            joint
        )

        lower.append(info[8])
        upper.append(info[9])

    return (
        np.asarray(lower),
        np.asarray(upper)
    )


# =====================================================
# 6. CREATE VALIDATION POSES
# =====================================================

def create_test_poses(
    robot,
    joints
):

    poses = [
        HOME.copy()
    ]

    lower, upper = (
        get_joint_limits(
            robot,
            joints
        )
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    for _ in range(RANDOM_POSES):

        offset = np.radians(

            rng.uniform(
                -25,
                25,
                size=6
            )
        )

        q = HOME + offset

        q = np.clip(
            q,
            lower + 1e-4,
            upper - 1e-4
        )

        poses.append(q)

    return poses


# =====================================================
# 7. FINITE DIFFERENCE JACOBIAN
# =====================================================

def finite_difference_tcp(
    robot,
    joints,
    flange,
    q,
    epsilon=1e-3
):

    J = np.zeros(
        (3, 6)
    )

    try:

        for i in range(6):

            q_plus = q.copy()
            q_minus = q.copy()

            q_plus[i] += epsilon
            q_minus[i] -= epsilon

            set_q(
                robot,
                joints,
                q_plus
            )

            plus = vt.tcp_position(
                robot,
                flange
            )

            set_q(
                robot,
                joints,
                q_minus
            )

            minus = vt.tcp_position(
                robot,
                flange
            )

            J[:, i] = (

                plus-minus

            ) / (2*epsilon)

    finally:

        set_q(
            robot,
            joints,
            q
        )

    return J


# =====================================================
# 8. VALIDATE AGAINST PYBULLET
# =====================================================

def validate_functions(
    functions,
    original_capsule_fk,
    robot,
    joints,
    flange,
    tool
):

    poses = create_test_poses(
        robot,
        joints
    )

    results = []

    print("\n===== TCP VALIDATION =====")

    for index, q in enumerate(poses):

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

        # ---------------------------------------------
        # Independent PyBullet reference
        # ---------------------------------------------

        pf_ref, Rf_ref, _ = (
            vt.flange_transform(
                robot,
                flange
            )
        )

        tcp_ref = vt.tcp_position(
            robot,
            flange
        )

        direction_ref = vt.tcp_direction(
            robot,
            flange
        )

        tool_ref = vt.world_capsule(
            robot,
            flange
        )

        a_ref = np.asarray(
            tool_ref["endpoint_a_m"]
        )

        b_ref = np.asarray(
            tool_ref["endpoint_b_m"]
        )

        # ---------------------------------------------
        # CasADi outputs
        # ---------------------------------------------

        pf = vector(
            functions["flange_position"](q)
        )

        Rf = np.asarray(
            functions["flange_rotation"](q)
        )

        tcp = vector(
            functions["tcp_position"](q)
        )

        direction = vector(
            functions["tcp_direction"](q)
        )

        A, B = (
            functions["capsule_fk_9"](q)
        )

        A = np.asarray(A)
        B = np.asarray(B)

        original_A, original_B = (
            original_capsule_fk(q)
        )

        original_A = np.asarray(
            original_A
        )

        original_B = np.asarray(
            original_B
        )

        J = np.asarray(
            functions["tcp_jacobian"](q)
        )

        J_ref = finite_difference_tcp(
            robot,
            joints,
            flange,
            q
        )

        # ---------------------------------------------
        # Validation errors
        # ---------------------------------------------

        flange_error = np.linalg.norm(
            pf-pf_ref
        )

        rotation_error = np.linalg.norm(
            Rf-Rf_ref
        )

        tcp_error = np.linalg.norm(
            tcp-tcp_ref
        )

        direction_error = np.linalg.norm(
            direction-direction_ref
        )

        a_error = np.linalg.norm(
            A[:, 7]-a_ref
        )

        b_error = np.linalg.norm(
            B[:, 7]-b_ref
        )

        original_error = max(

            np.max(
                np.abs(
                    A[:, :7]-original_A
                )
            ),

            np.max(
                np.abs(
                    B[:, :7]-original_B
                )
            )
        )

        jacobian_error = np.max(

            np.abs(
                J-J_ref
            )
        )

        capsule_length = (

            np.linalg.norm(
                B[:, 7]-A[:, 7]
            )

            + 2*vt.TOOL_RADIUS
        )

        adapter_model = (
            vt.adapter_local_capsule()
        )

        adapter_a_ref = (
            pf_ref + Rf_ref @ np.asarray(
                adapter_model["endpoint_a_m"]
            )
        )

        adapter_b_ref = (
            pf_ref + Rf_ref @ np.asarray(
                adapter_model["endpoint_b_m"]
            )
        )

        adapter_a_error = np.linalg.norm(
            A[:, 8] - adapter_a_ref
        )

        adapter_b_error = np.linalg.norm(
            B[:, 8] - adapter_b_ref
        )

        adapter_body = vt.ADAPTER_IDS[tool]

        adapter_center, _ = (
            p.getBasePositionAndOrientation(
                adapter_body
            )
        )

        adapter_center_error = np.linalg.norm(
            np.asarray(adapter_center)
            - (adapter_a_ref + adapter_b_ref)/2
        )

        passed = (

            flange_error < POSITION_TOL

            and rotation_error < DIRECTION_TOL

            and tcp_error < POSITION_TOL

            and direction_error < DIRECTION_TOL

            and a_error < POSITION_TOL

            and b_error < POSITION_TOL

            and original_error < 1e-10

            and jacobian_error < JACOBIAN_TOL

            and A.shape == (3, 9)

            and B.shape == (3, 9)

            and adapter_a_error < POSITION_TOL

            and adapter_b_error < POSITION_TOL

            and adapter_center_error < POSITION_TOL

            and abs(
                capsule_length
                - vt.TOOL_LENGTH
            ) < POSITION_TOL
        )

        print(

            f"Pose {index+1:02d} | "

            f"TCP: {tcp_error*1000:.6f} mm | "

            f"Direction: {direction_error:.3e} | "

            f"Jacobian: {jacobian_error:.3e} | "

            f"{'PASS' if passed else 'FAIL'}"
        )

        results.append({

            "pose": index+1,

            "q_rad": q.tolist(),

            "flange_error_mm":
                float(flange_error*1000),

            "rotation_error":
                float(rotation_error),

            "tcp_error_mm":
                float(tcp_error*1000),

            "direction_error":
                float(direction_error),

            "tool_a_error_mm":
                float(a_error*1000),

            "tool_b_error_mm":
                float(b_error*1000),

            "original_capsule_error_m":
                float(original_error),

            "jacobian_error":
                float(jacobian_error),

            "adapter_a_error_mm":
                float(adapter_a_error*1000),

            "adapter_b_error_mm":
                float(adapter_b_error*1000),

            "adapter_center_error_mm":
                float(adapter_center_error*1000),

            "passed": bool(passed)
        })

    return results


# =====================================================
# 9. INITIAL TOOL COLLISION INSPECTION
# =====================================================

def inspect_home_collisions(
    robot,
    joints,
    flange,
    tool
):

    set_q(
        robot,
        joints,
        HOME
    )

    vt.update_tool(
        robot,
        flange,
        tool
    )

    p.performCollisionDetection()

    print("\n===== HOME TOOL COLLISION =====")

    report = []

    # Inspect the tool against every robot link.
    # Do not silently exclude mounting contacts.

    for link in range(
        -1,
        p.getNumJoints(robot)
    ):

        points = p.getClosestPoints(

            bodyA=tool,

            bodyB=robot,

            distance=0.05,

            linkIndexB=link
        )

        if not points:
            continue

        distance = min(
            point[8]
            for point in points
        )

        name = (

            p.getJointInfo(
                robot,
                link
            )[12].decode()

            if link >= 0

            else "base"
        )

        report.append({

            "link_index": link,

            "link_name": name,

            "distance_mm":
                float(distance*1000)
        })

        print(

            f"Tool vs {name:15s} | "

            f"{distance*1000:9.3f} mm"
        )

    hard_report = []

    for body in scene.HARD_IDS:

        points = p.getClosestPoints(

            bodyA=tool,

            bodyB=body,

            distance=0.05
        )

        if not points:
            continue

        distance = min(
            point[8]
            for point in points
        )

        hard_report.append({

            "body_id": int(body),

            "distance_mm":
                float(distance*1000)
        })

        print(

            f"Tool vs environment body {body} | "

            f"{distance*1000:.3f} mm"
        )

    if not report and not hard_report:

        print(
            "No robot or hard-scene geometry "
            "within 50 mm of the tool."
        )

    return {
        "robot_links": report,
        "hard_environment": hard_report
    }


# =====================================================
# 10. EXPORT VALIDATED FUNCTIONS
# =====================================================

def export_functions(
    functions,
    metadata,
    results,
    collision_report
):

    passed = all(
        result["passed"]
        for result in results
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    validation_path = (

        OUTPUT

        / "validation_results.json"
    )

    validation_path.write_text(

        json.dumps(
            results,
            indent=4
        ),

        encoding="utf-8"
    )

    if not passed:

        raise RuntimeError(

            "TCP validation failed. "
            "New functions were not exported. "
            f"See {validation_path}"
        )

    for name, function in functions.items():

        path = OUTPUT / (
            name + ".casadi"
        )

        function.save(
            str(path)
        )

        print("Exported:", path)

    radii = metadata["capsule_radii_m"]

    tool_metadata = {

        "source_kinematics":
            str(SOURCE.resolve()),

        "source_urdf":
            metadata.get("source_urdf"),

        "joint_names":
            metadata["joint_names"],

        "capsule_ids":

            list(metadata["capsule_ids"])

            + ["virtual_tool", "tool_adapter"],

        "capsule_radii_m":

            list(radii)

            + [vt.TOOL_RADIUS, vt.ADAPTER_RADIUS],

        "capsule_count": 9,

        "tcp_length_m":
            vt.TCP_LENGTH,

        "mount_offset_m":
            vt.MOUNT_OFFSET,

        "adapter_radius_m":
            vt.ADAPTER_RADIUS,

        "adapter_local_capsule":
            vt.adapter_local_capsule(),

        "tool_length_m":
            vt.TOOL_LENGTH,

        "tool_radius_m":
            vt.TOOL_RADIUS,

        "tool_axis_flange":
            vt.TOOL_AXIS.tolist(),

        "tool_local_capsule":
            vt.local_capsule(),

        "validation_poses":
            len(results),

        "kinematics_validation_passed":
            passed,

        "max_tcp_error_mm":
            max(
                r["tcp_error_mm"]
                for r in results
            ),

        "max_direction_error":
            max(
                r["direction_error"]
                for r in results
            ),

        "max_jacobian_error":
            max(
                r["jacobian_error"]
                for r in results
            ),

        "home_collision_inspection":
            collision_report,

        "full_collision_validation_passed":
            False,

        "nmpc_integration_validated":
            False
    }

    path = (

        OUTPUT

        / "tool_kinematics_metadata.json"
    )

    path.write_text(

        json.dumps(
            tool_metadata,
            indent=4
        ),

        encoding="utf-8"
    )

    return tool_metadata


# =====================================================
# 11. MAIN
# =====================================================

def main():

    fk, capsule_fk, metadata = (
        load_original_functions()
    )

    functions = build_functions(

        fk,

        capsule_fk
    )

    client = p.connect(
        p.DIRECT
    )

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

        actual_names = [

            p.getJointInfo(
                robot,
                joint
            )[1].decode()

            for joint in joints
        ]

        if actual_names != metadata["joint_names"]:

            raise RuntimeError(

                "Joint order mismatch: "

                f"{actual_names}"
            )

        tool = vt.create_tool(

            robot,

            flange
        )

        results = validate_functions(

            functions,

            capsule_fk,

            robot,

            joints,

            flange,

            tool
        )

        collision_report = (
            inspect_home_collisions(

                robot,

                joints,

                flange,

                tool
            )
        )

        summary = export_functions(

            functions,

            metadata,

            results,

            collision_report
        )

        print("\n===== FINAL RESULTS =====")

        print(

            "Passed poses:",

            sum(r["passed"] for r in results),

            "/", len(results)
        )

        print(

            "Maximum TCP error:",

            summary["max_tcp_error_mm"],

            "mm"
        )

        print(

            "Maximum direction error:",

            summary["max_direction_error"]
        )

        print(

            "Maximum Jacobian error:",

            summary["max_jacobian_error"]
        )

        print(

            "Capsule count:",

            summary["capsule_count"]
        )

        print(

            "TCP Jacobian shape:",

            functions[
                "tcp_jacobian"
            ](HOME).shape
        )

        print(

            "Capsule FK shape:",

            functions[
                "capsule_fk_9"
            ](HOME)[0].shape
        )

        print(
            "Kinematics validation: PASS"
        )

        print("Results:", OUTPUT)

        print(

            "Full tool collision validation "
            "is still pending."
        )

    finally:

        if p.isConnected():

            p.disconnect()


if __name__ == "__main__":

    main()
