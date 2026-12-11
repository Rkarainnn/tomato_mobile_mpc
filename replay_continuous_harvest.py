import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p

import tm5_greenhouse_scene_v11 as scene
import virtual_tool as vt

parser = argparse.ArgumentParser()

parser.add_argument(
    "--speed",type=float,default=1.0
)

parser.add_argument(
    "--direct",action="store_true"
)

parser.add_argument(
    "--preview", action="store_true"
)

args = parser.parse_args()

assert args.speed>0

ROOT = Path(
    "results/active_scan_v11/"
    "scan_20261210_154223"
)

SOURCE = ROOT/"mission_nmpc_execution"

OUT = ROOT/"continuous_harvest_replay"
OUT.mkdir(parents=True,exist_ok=True)

summary = json.loads(
    (SOURCE/"summary.json").read_text()
)

assert summary["status"] == \
    "NMPC_KINEMATIC_MISSION_PASS"

harvest = json.loads(
    (
        ROOT/"harvest_v13_rgbd/"
        "harvest_model.json"
    ).read_text()
)["targets"]

environment = json.loads(
    (
        ROOT/"environment_v13_rgbd/"
        "environment_model.json"
    ).read_text()
)

tomatoes = {
    x["id"]:x
    for x in environment["tomatoes"]
}

data = np.load(
    SOURCE/"controlled_trajectory.npz"
)

trajectory = data["q_rad"]
timestamps = data["time_s"]

events = {}

for event in summary["events"]:

    events.setdefault(
        int(event["sample"]),[]
    ).append(event)

DT = float(timestamps[1]-timestamps[0])

PHYSICS_DT = 1/240
SUBSTEPS = round(DT/PHYSICS_DT)

# ==========================================
# 1. Continuous greenhouse scene
# ==========================================

p.connect(
    p.DIRECT if args.direct else p.GUI,

    options=(
        "--background_color_red=0.90 "
        "--background_color_green=0.92 "
        "--background_color_blue=0.94"
    )
)

p.setGravity(0,0,-9.81)
p.setTimeStep(PHYSICS_DT)
p.setRealTimeSimulation(0)

if not args.direct:

    p.configureDebugVisualizer(
        p.COV_ENABLE_GUI,0
    )

    p.configureDebugVisualizer(
        p.COV_ENABLE_SHADOWS,1
    )

scene.scene()

robot,joints,flange = scene.load_robot()

tool = vt.create_tool(robot,flange)

if not args.direct:

    scene.setup_camera(
        SimpleNamespace(
            yaw=-145,
            pitch=-25,
            distance=1.30
        )
    )



    time.sleep(0.3)

    eye, right, _ = scene.camera_geometry()

    for link in [2, 3]:

        scene.project_logo(
            robot, eye, right,
            preferred_link=link
        )

        scene.project_logo(
            robot, -eye, -right,
            preferred_link=link
        )


basket = scene.BASKET

active = None
released = []

report = []
hud = -1

# ==========================================
# 2. Visualization utilities
# ==========================================

def show_status(message):

    global hud

    print(message,flush=True)

    if args.direct:
        return

    kwargs = {}

    if hud>=0:
        kwargs["replaceItemUniqueId"] = hud

    hud = p.addUserDebugText(
        message,
        [0.15,-0.45,1.30],
        textColorRGB=[0.10,0.15,0.20],
        textSize=1.4,
        lifeTime=0,
        **kwargs
    )


def flange_pose():

    state = p.getLinkState(
        robot,flange,
        computeForwardKinematics=True
    )

    return state[4],state[5]


def relative_pose(parent,child):

    inv = p.invertTransform(
        parent[0],parent[1]
    )

    return p.multiplyTransforms(
        inv[0],inv[1],
        child[0],child[1]
    )


def transform(parent,local):

    return p.multiplyTransforms(
        parent[0],parent[1],
        local[0],local[1]
    )


def set_robot(q):

    # Explicit replay of optimized NMPC states.
    # Not a new physical feedback controller.

    for joint,value in zip(joints,q):

        p.resetJointState(
            robot,joint,float(value)
        )

    p.setJointMotorControlArray(
        robot,joints,
        p.POSITION_CONTROL,
        targetPositions=q.tolist(),
        forces=[150]*6
    )

    vt.update_tool(
        robot,flange,tool
    )


# ==========================================
# 3. Generic virtual harvesting
# ==========================================

def grasp(tid):

    global active

    assert active is None

    model = harvest[tid]

    center = np.asarray(
        model["fruit_center_m"]
    )

    radius = float(
        max(
            tomatoes[tid][
                "fitted_semi_axes_m"
            ]
        )
    )

    ids = []

    for key in [
        "fruit_object_id",
        "calyx_object_id",
        "stem_object_id"
    ]:

        body = int(model[key])

        # Scene ID used only to bind the
        # corresponding simulation object.

        p.getBodyInfo(body)

        ids.append(body)

    registry = scene.OBJECT_REGISTRY

    assert registry[ids[0]]["label"]==1

    parent = flange_pose()

    local_center = relative_pose(
        parent,
        (center.tolist(),[0,0,0,1])
    )

    visuals = []

    for body in ids:

        pose = (
            p.getBasePositionAndOrientation(
                body
            )
        )

        visuals.append((
            body,
            relative_pose(parent,pose)
        ))

    active = {
        "target":tid,
        "radius":radius,
        "local_center":local_center,
        "visuals":visuals
    }

    show_status(
        f"{tid}: GRASP"
    )


def update_carried():

    if active is None:
        return

    parent = flange_pose()

    for body,local in active["visuals"]:

        pos,orn = transform(
            parent,local
        )

        p.resetBasePositionAndOrientation(
            body,pos,orn
        )


# ==========================================
# 4. Simple gravity release
# ==========================================

def release(tid):

    global active

    assert active is not None
    assert active["target"]==tid

    update_carried()

    center,orn = transform(
        flange_pose(),
        active["local_center"]
    )

    radius = active["radius"]

    collision = p.createCollisionShape(
        p.GEOM_SPHERE,
        radius=radius
    )

    # Invisible dynamic sphere.
    # Original tomato appearance follows it.

    proxy = p.createMultiBody(
        baseMass=0.12,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=-1,
        basePosition=center,
        baseOrientation=orn
    )

    # Hide physics collision proxy.
    p.changeVisualShape(
        proxy,
        -1,
        rgbaColor=[0,0,0,0]
    )

    p.changeDynamics(
        proxy,-1,
        lateralFriction=0.6,
        rollingFriction=0.02,
        spinningFriction=0.02,
        restitution=0.02
    )

    parent = (center,orn)

    visuals = []

    for body,_ in active["visuals"]:

        pose = (
            p.getBasePositionAndOrientation(
                body
            )
        )

        visuals.append((
            body,
            relative_pose(parent,pose)
        ))

        # Avoid duplicate collisions
        # from the original visual objects.

        p.setCollisionFilterGroupMask(
            body,-1,0,0
        )

    released.append({
        "target":tid,
        "proxy":proxy,
        "radius":radius,
        "visuals":visuals
    })

    active = None

    show_status(
        f"{tid}: RELEASE"
    )


def update_released():

    for fruit in released:

        parent = (
            p.getBasePositionAndOrientation(
                fruit["proxy"]
            )
        )

        for body,local in fruit["visuals"]:

            pos,orn = transform(
                parent,local
            )

            p.resetBasePositionAndOrientation(
                body,pos,orn
            )


def inside_basket(fruit):

    pos,_ = (
        p.getBasePositionAndOrientation(
            fruit["proxy"]
        )
    )

    pos = np.asarray(pos)

    radius = fruit["radius"]

    xy_inside = np.all(
        np.abs(
            pos[:2]-basket.center[:2]
        )+radius<=0.120+0.003
    )

    z_inside = (
        pos[2]-radius
        >=basket.bottom_z-0.003

        and pos[2]<basket.top_z
    )

    return bool(
        xy_inside and z_inside
    )


# ==========================================
# 5. Continuous simulation
# ==========================================

def physics_step():

    update_carried()

    p.stepSimulation()

    update_released()

    if not args.direct:

        scene.update_robot_logos()

        time.sleep(
            PHYSICS_DT/args.speed
        )


def handle_events(index):

    for event in events.get(index,[]):

        tid = event["target"]

        if event["event"]=="VIRTUAL_GRASP":

            grasp(tid)

        elif event["event"]=="VIRTUAL_RELEASE":

            release(tid)

            # Allow gravity to carry fruit
            # into the basket.
            # No damage or packing optimization.

            fruit = released[-1]

            success = False

            for _ in range(720):

                set_robot(trajectory[index])

                physics_step()

                if inside_basket(fruit):

                    success = True
                    break

            report.append({
                "target":tid,
                "entered_basket":success
            })

            if not success:

                raise RuntimeError(
                    f"{tid} did not enter basket"
                )

            show_status(
                f"COLLECTED: "
                f"{len(released)}/{len(harvest)}"
            )


# ==========================================
# 6. Replay actual NMPC result
# ==========================================


if args.preview:

    print("LOGO PREVIEW MODE")

    set_robot(trajectory[0])

    while p.isConnected():
        scene.update_robot_logos()
        time.sleep(0.03)

    raise SystemExit(0)


status = "RUNNING"

try:

    show_status(
        "CONTINUOUS NMPC HARVEST"
    )

    set_robot(trajectory[0])

    handle_events(0)

    for index in range(
        1,len(trajectory)
    ):

        qa = trajectory[index-1]
        qb = trajectory[index]

        for sub in range(
            1,SUBSTEPS+1
        ):

            fraction = sub/SUBSTEPS

            q = qa+fraction*(qb-qa)

            set_robot(q)
            physics_step()

        handle_events(index)

        if index%50==0:

            print(
                "NMPC sample:",
                index,
                "/",
                len(trajectory)-1,

                "| Collected:",
                len(released),

                flush=True
            )

    # Final Home pose.
    # Keep fruits inside the same scene.

    for _ in range(240):

        set_robot(trajectory[-1])
        physics_step()

    final_inside = sum(
        inside_basket(fruit)
        for fruit in released
    )

    if final_inside==len(harvest):

        status = "CONTINUOUS_REPLAY_PASS"

    else:

        status = "BASKET_VALIDATION_FAILED"

    show_status(
        f"HOME | COLLECTED "
        f"{final_inside}/{len(harvest)}"
    )

except Exception as error:

    status = "STOPPED"

    print(
        "REPLAY STOPPED:",error,
        flush=True
    )

finally:

    result = {
        "status":status,

        "source":
            "optimized_nmpc_trajectory",

        "nmpc_steps":
            len(trajectory)-1,

        "nmpc_motion_time_s":
            float(timestamps[-1]),

        "released_fruits":
            len(released),

        "final_fruits_inside_basket":
            sum(
                inside_basket(fruit)
                for fruit in released
            ),

        "physical_arm_feedback":False,

        "gravity_release":True,

        "targets":report
    }

    (OUT/"summary.json").write_text(
        json.dumps(result,indent=2)
    )

    print(
        "\n===== CONTINUOUS REPLAY RESULT ====="
    )

    for key,value in result.items():

        print(key,":",value)

    print("Output:",OUT)

    if not args.direct:

        print(
            "Close the GUI when finished."
        )

        while p.isConnected():

            time.sleep(0.1)

    else:

        p.disconnect()
