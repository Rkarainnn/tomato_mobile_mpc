
import numpy as np
import pybullet as p

# =====================================================
# VIRTUAL END-EFFECTOR PARAMETERS
# =====================================================

TOOL_LENGTH = 0.120
MOUNT_OFFSET = 0.030
TCP_LENGTH = MOUNT_OFFSET + TOOL_LENGTH

ADAPTER_RADIUS = 0.012
TOOL_RADIUS = 0.018

TOOL_CYLINDER_LENGTH = (
    TOOL_LENGTH - 2 * TOOL_RADIUS
)

TOOL_COLOR = [
    0.25, 0.29, 0.33, 1.0
]

# Initial assumption:
# The tool points along the flange local +Z axis.

TOOL_AXIS = np.array([
    0.0, 0.0, 1.0
])


# =====================================================
# 1. LOCAL COLLISION GEOMETRY
# =====================================================

def local_capsule():

    return {
        "id": "virtual_tool",
        "link_name": "flange",
        "coordinate_frame": "flange",

        "endpoint_a_m": (
            TOOL_AXIS * (MOUNT_OFFSET + TOOL_RADIUS)
        ).tolist(),

        "endpoint_b_m": (
            TOOL_AXIS
            * (MOUNT_OFFSET + TOOL_LENGTH - TOOL_RADIUS)
        ).tolist(),

        "radius_m": TOOL_RADIUS
    }


# =====================================================
# 2. FLANGE TRANSFORMATION
# =====================================================

def flange_transform(robot, flange):

    state = p.getLinkState(
        robot,
        flange,
        computeForwardKinematics=True
    )

    position = np.asarray(
        state[4]
    )

    quaternion = state[5]

    rotation = np.asarray(
        p.getMatrixFromQuaternion(
            quaternion
        )
    ).reshape(3, 3)

    return position, rotation, quaternion


# =====================================================
# 3. TCP POSITION
# =====================================================

def tcp_position(robot, flange):

    position, rotation, _ = (
        flange_transform(robot, flange)
    )

    offset = (
        TOOL_AXIS * TCP_LENGTH
    )

    return position + rotation @ offset


# =====================================================
# 4. TCP DIRECTION
# =====================================================

def tcp_direction(robot, flange):

    _, rotation, _ = (
        flange_transform(robot, flange)
    )

    return rotation @ TOOL_AXIS


# =====================================================
# 5. WORLD CAPSULE
# =====================================================

def world_capsule(robot, flange):

    position, rotation, _ = (
        flange_transform(robot, flange)
    )

    capsule = local_capsule()

    a = np.asarray(
        capsule["endpoint_a_m"]
    )

    b = np.asarray(
        capsule["endpoint_b_m"]
    )

    return {
        "id": "virtual_tool",

        "endpoint_a_m": (
            position + rotation @ a
        ).tolist(),

        "endpoint_b_m": (
            position + rotation @ b
        ).tolist(),

        "radius_m": TOOL_RADIUS
    }


# =====================================================
# 6. CREATE TOOL BODY
# =====================================================

def create_tool(robot, flange):

    collision = p.createCollisionShape(
        shapeType=p.GEOM_CAPSULE,

        radius=TOOL_RADIUS,

        height=TOOL_CYLINDER_LENGTH
    )

    visual = p.createVisualShape(
        shapeType=p.GEOM_CAPSULE,

        radius=TOOL_RADIUS,

        length=TOOL_CYLINDER_LENGTH,

        rgbaColor=TOOL_COLOR,

        specularColor=[
            0.25, 0.25, 0.25
        ]
    )

    tool = p.createMultiBody(
        baseMass=0,

        baseCollisionShapeIndex=collision,

        baseVisualShapeIndex=visual,

        basePosition=[0, 0, 0]
    )

    update_tool(
        robot,
        flange,
        tool
    )

    return tool


# =====================================================
# 7. UPDATE TOOL POSE
# =====================================================

def update_tool(
    robot,
    flange,
    tool
):

    position, rotation, quaternion = (
        flange_transform(robot, flange)
    )

    center = (

        position

        + rotation @ (

            TOOL_AXIS
            * (MOUNT_OFFSET + TOOL_LENGTH / 2)
        )
    )

    p.resetBasePositionAndOrientation(
        tool,

        center.tolist(),

        quaternion
    )


# =====================================================
# 8. NUMERICAL TCP JACOBIAN
# =====================================================

def numerical_tcp_jacobian(
    robot,
    joints,
    flange,
    epsilon=1e-5
):

    q = np.asarray([
        p.getJointState(robot, j)[0]
        for j in joints
    ])

    J = np.zeros(
        (3, len(joints))
    )

    try:

        for i, joint in enumerate(joints):

            p.resetJointState(
                robot,
                joint,
                float(q[i]+epsilon)
            )

            plus = tcp_position(
                robot,
                flange
            )

            p.resetJointState(
                robot,
                joint,
                float(q[i]-epsilon)
            )

            minus = tcp_position(
                robot,
                flange
            )

            J[:, i] = (
                plus-minus
            ) / (2*epsilon)

            p.resetJointState(
                robot,
                joint,
                float(q[i])
            )

    finally:

        for j, value in zip(joints, q):

            p.resetJointState(
                robot,
                j,
                float(value)
            )

    return J


# Mounting adapter geometry

ADAPTER_IDS = {}


def adapter_local_capsule():

    # Conservative capsule enclosing the
    # cylindrical adapter.

    return {
        "id": "tool_adapter",
        "link_name": "flange",
        "coordinate_frame": "flange",
        "endpoint_a_m": [0, 0, 0],
        "endpoint_b_m": [
            0, 0, MOUNT_OFFSET
        ],
        "radius_m": ADAPTER_RADIUS
    }


def create_adapter(robot, flange):

    collision = p.createCollisionShape(
        p.GEOM_CYLINDER,
        radius=ADAPTER_RADIUS,
        height=MOUNT_OFFSET
    )

    visual = p.createVisualShape(
        p.GEOM_CYLINDER,
        radius=ADAPTER_RADIUS,
        length=MOUNT_OFFSET,
        rgbaColor=[0.48, 0.52, 0.56, 1]
    )

    adapter = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual
    )

    update_adapter(robot, flange, adapter)

    return adapter


def update_adapter(robot, flange, adapter):

    position, rotation, quaternion = (
        flange_transform(robot, flange)
    )

    center = (
        position
        + rotation @ (
            TOOL_AXIS * MOUNT_OFFSET / 2
        )
    )

    p.resetBasePositionAndOrientation(
        adapter,
        center.tolist(),
        quaternion
    )


_original_create_tool = create_tool
_original_update_tool = update_tool


def create_tool(robot, flange):

    tool = _original_create_tool(
        robot, flange
    )

    adapter = create_adapter(
        robot, flange
    )

    ADAPTER_IDS[tool] = adapter

    return tool


def update_tool(robot, flange, tool):

    _original_update_tool(
        robot, flange, tool
    )

    if tool in ADAPTER_IDS:

        update_adapter(
            robot,
            flange,
            ADAPTER_IDS[tool]
        )
