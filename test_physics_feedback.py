import time
from pathlib import Path

import numpy as np
import pybullet as p

import tm5_greenhouse_scene_v11 as scene

DT = 0.1
PHYSICS_DT = 1/240
SUBSTEPS = 24

p.connect(p.DIRECT)

p.setGravity(0,0,-9.81)
p.setTimeStep(PHYSICS_DT)
p.setRealTimeSimulation(0)

scene.scene()

robot,joints,flange = scene.load_robot()

def feedback():

    states = p.getJointStates(
        robot,joints
    )

    q = np.array([
        state[0] for state in states
    ])

    dq = np.array([
        state[1] for state in states
    ])

    return q,dq

q_home,_ = feedback()

p.setJointMotorControlArray(
    robot,
    joints,
    p.POSITION_CONTROL,
    targetPositions=q_home.tolist(),
    forces=[150.0]*6
)

# Initial settling

for _ in range(240):
    p.stepSimulation()

q_start,dq_start = feedback()

print("Initial joint deg:",
      np.round(np.rad2deg(q_start),3))

print("Initial velocity:",
      np.round(dq_start,6))

# Small local joint displacement.
# Initial motor tracking test only.

delta = np.deg2rad([
    2,-2,2,0,0,0
])

duration = 2.0
steps = int(duration/DT)

errors = []
positions = []
velocities = []
commands = []

for k in range(1,steps+1):

    t = k/steps

    progress = (
        10*t**3
        -15*t**4
        +6*t**5
    )

    q_cmd = q_start+progress*delta

    p.setJointMotorControlArray(
        robot,
        joints,
        p.POSITION_CONTROL,
        targetPositions=q_cmd.tolist(),
        forces=[150.0]*6,
        positionGains=[0.1]*6,
        velocityGains=[1.0]*6
    )

    for _ in range(SUBSTEPS):

        p.stepSimulation()

    q,dq = feedback()

    error = np.rad2deg(
        np.abs(q_cmd-q)
    )

    errors.append(error)
    positions.append(q)
    velocities.append(dq)
    commands.append(q_cmd)

    print(
        "Step:",k,
        "| Max error deg:",
        round(error.max(),5),
        "| Max velocity rad/s:",
        round(np.abs(dq).max(),5)
    )

for _ in range(240):
    p.stepSimulation()

q_final,dq_final = feedback()

final_error = np.rad2deg(
    np.abs(q_start+delta-q_final)
)

errors = np.asarray(errors)

print("\n===== PHYSICS FEEDBACK RESULT =====")

print("Mean error deg:",
      errors.mean())

print("Maximum error deg:",
      errors.max())

print("Final error deg:",
      final_error.max())

print("Final velocity rad/s:",
      np.abs(dq_final).max())

out = Path("results/physics_feedback")

out.mkdir(parents=True,exist_ok=True)

np.savez_compressed(
    out/"motor_test.npz",
    q_command=np.asarray(commands),
    q_actual=np.asarray(positions),
    dq_actual=np.asarray(velocities),
    error_deg=errors,
    dt=DT
)

p.disconnect()

print("Output:",out)
