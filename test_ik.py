
import pybullet as p
import pybullet_data
import numpy as np
import time
from pathlib import Path

# ==========================
# 1. Simulation
# ==========================

p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setTimeStep(1 / 240)

p.loadURDF("plane.urdf")

urdf = (
    Path.home()
    / "tm5_slam/models/tm5-900_fixed.urdf"
)

robot = p.loadURDF(
    str(urdf),
    useFixedBase=True
)

p.resetDebugVisualizerCamera(
    cameraDistance=1.8,
    cameraYaw=45,
    cameraPitch=-25,
    cameraTargetPosition=[0.3, 0, 0.5]
)

# ==========================
# 2. Identify joints
# ==========================

joints = []
lower = []
upper = []
ee = None

for i in range(p.getNumJoints(robot)):

    info = p.getJointInfo(robot, i)

    joint_name = info[1].decode()
    link_name = info[12].decode()

    print(i, joint_name, link_name)

    if info[2] == p.JOINT_REVOLUTE:
        joints.append(i)
        lower.append(info[8])
        upper.append(info[9])

    if link_name.lower() in [
        "flange", "flange_link"
    ]:
        ee = i

if ee is None:
    ee = joints[-1]

print("Arm joints:", joints)
print("End-effector link:", ee)

if len(joints) != 6:
    p.disconnect()
    raise RuntimeError("Expected six arm joints")

# ==========================
# 3. Initial pose
# ==========================

q0 = np.radians([
    0, -45, 90, 0, 45, 0
])

for j, q in zip(joints, q0):
    p.resetJointState(robot, j, q)

# ==========================
# 4. Tomato target
# ==========================

target = np.array([
    0.50, 0.0, 0.50
])

visual = p.createVisualShape(
    p.GEOM_SPHERE,
    radius=0.035,
    rgbaColor=[1, 0.1, 0.1, 1]
)

tomato = p.createMultiBody(
    baseMass=0,
    baseVisualShapeIndex=visual,
    basePosition=target
)

p.addUserDebugText(
    "Tomato target",
    target + [0, 0, 0.08],
    [1, 0, 0],
    1.5
)

# ==========================
# 5. IK
# ==========================

solution = p.calculateInverseKinematics(
    robot,
    ee,
    target.tolist(),
    maxNumIterations=500,
    residualThreshold=1e-5
)

q_target = np.array(solution[:6])

q_target = np.clip(
    q_target,
    lower,
    upper
)

print("Target joint angles:")
print(np.degrees(q_target))

# ==========================
# 6. Smooth motor control
# ==========================

previous = None

try:

    for step in range(1200):

        if not p.isConnected():
            break

        p.setJointMotorControlArray(
            robot,
            joints,
            p.POSITION_CONTROL,
            targetPositions=q_target.tolist(),
            forces=[150] * 6,
            positionGains=[0.03] * 6,
            velocityGains=[1.0] * 6
        )

        p.stepSimulation()

        actual = np.array(
            p.getLinkState(
                robot,
                ee,
                computeForwardKinematics=True
            )[4]
        )

        error = np.linalg.norm(
            target - actual
        )

        if step % 10 == 0:

            if previous is not None:

                p.addUserDebugLine(
                    previous.tolist(),
                    actual.tolist(),
                    [0, 0.5, 1],
                    lineWidth=3
                )

            previous = actual.copy()

        if step % 240 == 0:

            print(
                f"Position: {actual.round(4)} | "
                f"Error: {error*1000:.2f} mm"
            )

        time.sleep(1 / 240)

    if p.isConnected():

        print("Final position:", actual)
        print(f"Final error: {error*1000:.2f} mm")
        print("Simulation finished.")

        # Keep GUI open
        while p.isConnected():
            p.stepSimulation()
            time.sleep(1 / 240)

except KeyboardInterrupt:
    pass

finally:
    if p.isConnected():
        p.disconnect()
