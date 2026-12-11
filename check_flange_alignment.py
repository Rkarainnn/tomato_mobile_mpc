import time
import numpy as np
import pybullet as p
import trimesh

import tm5_greenhouse_scene_v11 as scene
import tm5_greenhouse_scene_v10 as shell
import virtual_tool as vt

p.connect(p.GUI)

p.configureDebugVisualizer(
    p.COV_ENABLE_GUI, 0
)

robot, joints, flange = scene.load_robot()

# Last physical robot link
ee = 6

def pose(link):

    state = p.getLinkState(
        robot, link,
        computeForwardKinematics=True
    )

    pos = np.asarray(state[4])

    rot = np.asarray(
        p.getMatrixFromQuaternion(state[5])
    ).reshape(3, 3)

    return pos, rot

pf, Rf = pose(flange)
pe, Re = pose(ee)

print("\n===== FRAME ALIGNMENT =====")
print("Flange relative to link_6:")
print(np.round(Re.T @ Rf, 6))

# Read actual end-effector shell.
for data in p.getVisualShapeData(robot):

    if data[1] != ee:
        continue

    model = shell.read_visual_mesh(data)

    if model is None:
        continue

    vertices = np.asarray(model.vertices)

    # Transform shell into flange coordinates.
    world = vertices @ Re.T + pe
    local = (world - pf) @ Rf

    model = trimesh.Trimesh(
        vertices=local,
        faces=model.faces,
        process=False
    )

    print("\n===== SHELL BOUNDS (mm) =====")
    print(np.round(model.bounds * 1000, 2))

    print("\n===== AXIS SURFACE TEST =====")

    for i, name in enumerate(["X", "Y", "Z"]):

        for sign in [1, -1]:

            axis = np.eye(3)[i] * sign

            origins = np.array([axis * 0.3])
            directions = np.array([-axis])

            hits, _, _ = model.ray.intersects_location(
                origins,
                directions,
                multiple_hits=False
            )

            label = ("+" if sign > 0 else "-") + name

            if len(hits):

                distance = float(hits[0] @ axis)

                print(
                    label,
                    "surface:",
                    round(distance * 1000, 2),
                    "mm"
                )

            else:
                print(label, "NO SURFACE HIT")

# Display actual flange coordinate axes.
colors = [
    [1, 0, 0],
    [0, 0.8, 0],
    [0, 0.3, 1]
]

for i, name in enumerate(["X", "Y", "Z"]):

    direction = Rf[:, i]

    endpoint = pf + direction * 0.15

    p.addUserDebugLine(
        pf.tolist(),
        endpoint.tolist(),
        colors[i],
        lineWidth=4
    )

    p.addUserDebugText(
        "+" + name,
        endpoint.tolist(),
        colors[i],
        textSize=1.5
    )

# Display original harvesting tool.
tool = vt.create_tool(robot, flange)

p.resetDebugVisualizerCamera(
    cameraDistance=0.50,
    cameraYaw=-145,
    cameraPitch=-15,
    cameraTargetPosition=pf.tolist()
)

print("\nRED   = flange X")
print("GREEN = flange Y")
print("BLUE  = flange Z")
print("BLACK = current harvesting tool")

while p.isConnected():
    time.sleep(0.03)
