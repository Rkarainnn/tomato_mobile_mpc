import os
import sys
import json
import subprocess
from pathlib import Path

import numpy as np
import cv2
import pybullet as p
import semantic_camera_v11 as sc
import tm5_greenhouse_scene_v10 as shell
import virtual_tool as vt


import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(
    "results/active_scan_v11/"
    "scan_20261210_154223"
)

OUT = ROOT/"research_video"
OUT.mkdir(parents=True,exist_ok=True)

WIDTH = 1920
HEIGHT = 1080
FPS = 15

SCAN_SPEED = 20.0
HARVEST_SPEED = 10.0

VIDEO = OUT/"continuous_harvest_full.mp4"

NAVY = (42,31,23)
WHITE = (245,245,245)

scans = sorted(
    [
        x for x in ROOT.iterdir()
        if x.is_dir()
        and x.name.startswith("S")
        and x.name[1:].isdigit()
        and (x/"scan.npz").exists()
    ],
    key=lambda x:int(x.name[1:])
)

assert len(scans)==13, (
    f"Expected 13 scans, found {len(scans)}"
)

model_file = (
    ROOT/"environment_v13_rgbd/"
    "environment_model.png"
)

model_image = cv2.imread(str(model_file))

assert model_image is not None,model_file

summary = json.loads(
    (
        ROOT/"mission_nmpc_execution/"
        "summary.json"
    ).read_text()
)

assert summary["status"] == \
    "NMPC_KINEMATIC_MISSION_PASS"

# ==========================================
# Video encoder
# ==========================================

frame_count = 0

def text(canvas,message,x,y,size=0.7,
         color=WHITE,thickness=1):

    cv2.putText(
        canvas,message,
        (x,y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,color,thickness,
        cv2.LINE_AA
    )

def fit(canvas,img,x,y,w,h):

    if img is None:
        return

    scale = min(
        w/img.shape[1],
        h/img.shape[0]
    )

    nw = max(1,int(img.shape[1]*scale))
    nh = max(1,int(img.shape[0]*scale))

    resized = cv2.resize(
        img,(nw,nh),
        interpolation=(
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_CUBIC
        )
    )

    px = x+(w-nw)//2
    py = y+(h-nh)//2

    canvas[
        py:py+nh,
        px:px+nw
    ] = resized

def empty_panel(message,w=640,h=240):

    img = np.full(
        (h,w,3),35,dtype=np.uint8
    )

    text(img,message,20,h//2,0.65)

    return img

# ==========================================
# Main simulation camera
# ==========================================

view = p.computeViewMatrixFromYawPitchRoll(
    cameraTargetPosition=[0.40,0.04,0.60],
    distance=1.65,
    yaw=-145,
    pitch=-25,
    roll=0,
    upAxisIndex=2
)

projection = p.computeProjectionMatrixFOV(
    fov=52,
    aspect=1440/1020,
    nearVal=0.05,
    farVal=10
)


def render_scene():

    if demo_robot is not None:

        vt.update_tool(
            demo_robot,
            demo_flange,
            demo_tool
        )


    update_demo_visuals()


    w,h = 1200,850

    image = p.getCameraImage(
        width=w,
        height=h,
        viewMatrix=view,
        projectionMatrix=projection,
        renderer=p.ER_TINY_RENDERER,
        shadow=0,
        lightDirection=[-3,-2,5]
    )

    rgba = np.asarray(
        image[2],dtype=np.uint8
    ).reshape(h,w,4)

    return cv2.cvtColor(
        rgba,cv2.COLOR_RGBA2BGR
    )


# ==========================================
# Semantic cloud visualization
# ==========================================

COLORS = {
    0:"#92979c",
    1:"#e53935",
    2:"#4ca852",
    3:"#388bd1",
    4:"#a38b6d",
    5:"#c2c5ca",
    6:"#e0ae42",
    7:"#9d7acc",
    8:"#ef8b36"
}

NAMES = {
    0:"Unknown",
    1:"Tomato",
    2:"Flexible",
    3:"Rigid",
    4:"Fixture",
    5:"Robot",
    6:"Semi-flexible",
    7:"Tension",
    8:"Attachment"
}

def cloud_image(points,labels):

    rng = np.random.default_rng(42)

    if len(points)>45000:

        ids = rng.choice(
            len(points),45000,
            replace=False
        )

        points = points[ids]
        labels = labels[ids]

    fig = plt.figure(
        figsize=(7.2,3.0),
        dpi=180,
        facecolor="#edf0f4"
    )

    ax = fig.add_subplot(
        111,projection="3d"
    )

    for label in sorted(
        np.unique(labels)
    ):

        label = int(label)

        if label==255:
            continue

        pts = points[labels==label]

        ax.scatter(
            pts[:,0],
            pts[:,1],
            pts[:,2],
            s=0.7,
            color=COLORS.get(
                label,"#999999"
            ),
            label=NAMES.get(
                label,str(label)
            ),
            depthshade=False
        )

    ax.set_xlim(0.25,1.05)
    ax.set_ylim(-0.48,0.48)
    ax.set_zlim(0.10,1.20)

    ax.set_box_aspect(
        [0.8,0.96,1.10]
    )

    ax.view_init(
        elev=18,
        azim=-145
    )

    ax.set_xlabel("X",fontsize=7)
    ax.set_ylabel("Y",fontsize=7)
    ax.set_zlabel("Z",fontsize=7)

    ax.tick_params(labelsize=6)

    ax.legend(
        loc="center left",
        bbox_to_anchor=(0.92,0.5),
        fontsize=6,
        markerscale=5,
        frameon=False
    )

    fig.subplots_adjust(
        left=0,
        right=0.81,
        bottom=0.03,
        top=0.98
    )

    fig.canvas.draw()

    rgba = np.asarray(
        fig.canvas.buffer_rgba()
    ).copy()

    plt.close(fig)

    return cv2.cvtColor(
        rgba,cv2.COLOR_RGBA2BGR
    )

# ==========================================
# Compose four-screen layout
# ==========================================

camera_panel = empty_panel(
    "Waiting for RGB-D acquisition"
)

cloud_panel = empty_panel(
    "Semantic cloud not available"
)

model_panel = empty_panel(
    "Waiting for reconstruction"
)

stage = 0
detail = "Initialization"

def write_frame():

    global frame_count

    canvas = np.full(
        (HEIGHT,WIDTH,3),
        NAVY,dtype=np.uint8
    )

    text(
        canvas,
        "Autonomous Robotic Tomato Harvesting",
        24,42,1.12,thickness=2
    )

    text(
        canvas,
        "NTU LCL | Hikaru",
        1540,42,0.8,
        color=(210,220,235),
        thickness=2
    )

    text(
        canvas,
        "MAIN SIMULATION - TM5-900",
        24,84,0.7
    )

    fit(
        canvas,render_scene(),
        20,98,1200,850
    )

    panels = [
        (
            "01  EYE-IN-HAND CAMERA",
            camera_panel
        ),
        (
            "02  SEMANTIC POINT CLOUD",
            cloud_panel
        ),
        (
            "03  ENVIRONMENT MODEL",
            model_panel
        )
    ]

    for i,(name,image) in enumerate(panels):

        y = 72+i*300

        text(
            canvas,name,
            1244,y+15,0.65
        )

        fit(
            canvas,image,
            1240,y+28,660,263
        )

    text(
        canvas,detail,
        26,985,0.78,
        thickness=2
    )

    stages = [
        "SCANNING",
        "SEMANTIC MAPPING",
        "MODELING",
        "PLANNING",
        "NMPC HARVEST",
        "HOME"
    ]

    for i,name in enumerate(stages):

        x = 25+i*315

        color = (
            (95,190,115)
            if i<stage
            else (225,175,65)
            if i==stage
            else (105,112,125)
        )

        cv2.rectangle(
            canvas,
            (x,1005),
            (x+295,1049),
            color,-1
        )

        text(
            canvas,name,
            x+12,1033,
            0.58,
            color=(20,25,30),
            thickness=2
        )

    display = canvas

    cv2.imshow(
        "Autonomous Harvesting - NTU LCL",
        display
    )

    key = cv2.waitKey(1)&0xff

    if key==27:
        raise KeyboardInterrupt

    # Pace the live animation.
    import time
    pass


    frame_count += 1


def hold(seconds):

    write_frame()

    key = cv2.waitKey(
        max(1,int(seconds*1000))
    ) & 0xff

    if key == 27:
        raise KeyboardInterrupt



def show_scan(folder):

    rgb = cv2.imread(
        str(folder/"rgb.png")
    )

    semantic = cv2.imread(
        str(folder/"semantic.png")
    )

    if rgb is None or semantic is None:

        return (
            rgb if rgb is not None
            else semantic
        )

    rgb = cv2.resize(
        rgb,(320,240)
    )

    semantic = cv2.resize(
        semantic,(320,240)
    )

    image = np.hstack([
        rgb,semantic
    ])

    text(
        image,"RGB",
        10,24,0.6,
        thickness=2
    )

    text(
        image,"Semantic",
        330,24,0.6,
        thickness=2
    )

    return image

# ==========================================
# Insert scan demonstration into replay
# ==========================================


demo_camera = None
camera_bodies = []
demo_robot = None
demo_flange = None
demo_tool = None

def initialize_visuals(g):

    global demo_camera, demo_robot
    global demo_flange, demo_tool

    demo_robot = g["robot"]
    demo_flange = g["flange"]
    demo_tool = g["tool"]

    demo_camera = sc.EyeInHandCamera(
        demo_robot,demo_flange
    )

    # Recover actual display camera geometry.
    matrix = np.asarray(view).reshape(
        4,4,order="F"
    )

    inv = np.linalg.inv(matrix)

    eye = inv[:3,3]
    right = inv[:3,0]

    shell.LOGO_TEXT = "NTU LCL | Hikaru"
    shell.LOGO_OFFSET = 0.0015

    shell.ROBOT_LOGOS.clear()

    for link in [2,3]:

        state = p.getLinkState(
            demo_robot,link,
            computeForwardKinematics=True
        )

        center = np.asarray(state[4])

        for e,r in [
            (eye,right),
            (2*center-eye,-right)
        ]:

            try:

                shell.project_logo(
                    demo_robot,e,r,
                    preferred_link=link
                )

            except Exception as error:

                print("Logo warning:",error)

    print(
        "Surface logos:",
        len(shell.ROBOT_LOGOS)
    )


    update_demo_visuals()


def update_demo_visuals():

    shell.update_robot_logos()

    if demo_robot is None:
        return

    vt.update_tool(
        demo_robot,
        demo_flange,
        demo_tool
    )


def switch_to_harvest_tool(g):

    vt.update_tool(
        g["robot"],
        g["flange"],
        g["tool"]
    )


def scan_sequence(g):

    global camera_panel
    global cloud_panel
    global model_panel
    global stage,detail

    robot = g["robot"]
    joints = g["joints"]

    initialize_visuals(g)

    q_previous = np.array([
        p.getJointState(robot,j)[0]
        for j in joints
    ])

    points = []
    labels = []

    stage = 0

    detail = (
        "Recorded RGB-D viewpoints "
        "| interpolated scan motion"
    )

    hold(1.5)

    for index,folder in enumerate(scans):

        with np.load(
            folder/"scan.npz"
        ) as data:

            q = np.asarray(
                data["q_rad"]
            ).reshape(6)

            pts = np.asarray(
                data["points"]
            ).reshape(-1,3)

            lab = np.asarray(
                data["labels"]
            ).reshape(-1)

        frames = max(
            2,
            int(
                FPS*np.abs(
                    q-q_previous
                ).max()/0.35/SCAN_SPEED
            )
        )

        detail = (
            f"RGB-D scanning: "
            f"view {index+1}/13"
        )

        camera_panel = empty_panel(
            "Moving to next viewpoint"
        )

        for k in range(1,frames+1):

            t = k/frames

            g["set_robot"](
                q_previous+t*(q-q_previous)
            )

            write_frame()

        q_previous = q.copy()


        eye,forward,up = demo_camera.pose()

        with np.load(folder/"scan.npz") as saved:

            error_mm = 1000*np.linalg.norm(
                np.asarray(eye)
                -saved["camera_position"]
            )

            f = np.asarray(forward)
            f0 = saved["camera_forward"]

            angle = np.degrees(np.arccos(
                np.clip(
                    np.dot(f,f0)/
                    (np.linalg.norm(f)
                     *np.linalg.norm(f0)),
                    -1,1
                )
            ))

        print(
            f"{folder.name}: "
            f"Camera error {error_mm:.3f} mm, "
            f"{angle:.3f} deg",
            flush=True
        )

        camera_panel = show_scan(folder)

        points.append(pts)
        labels.append(lab)

        cloud_panel = cloud_image(
            np.concatenate(points),
            np.concatenate(labels)
        )

        detail = (
            f"View {index+1}/13 acquired "
            f"| recorded camera data"
        )

        hold(0.8)

        print(
            "SCAN VIDEO:",
            index+1,"/13",
            flush=True
        )

    stage = 1

    with np.load(
        ROOT/"semantic_map.npz"
    ) as data:

        cloud_panel = cloud_image(
            data["points"],
            data["labels"]
        )

    detail = (
        "Multi-view semantic point cloud "
        "| 13 viewpoints"
    )

    hold(3)

    stage = 2

    model_panel = model_image

    detail = (
        "RGB-D geometry reconstruction "
        "| rigid and flexible obstacles"
    )

    hold(4)

    stage = 3

    detail = (
        "Harvest planning "
        "| four feasible mission paths"
    )

    hold(3)

    # Transition to recorded mission start.
    # This is a presentation transition,
    # not a validated scan-to-home path.

    home = g["trajectory"][0]

    detail = (
        "Transition to harvesting start "
        "| presentation interpolation"
    )

    for t in np.linspace(0,1,45):

        g["set_robot"](
            q_previous+t*(home-q_previous)
        )

        write_frame()

    switch_to_harvest_tool(g)

    stage = 4

    detail = (
        "Optimized NMPC trajectory replay "
        "| recorded scan panels"
    )

# ==========================================
# Harvest capture callbacks
# ==========================================

physical_steps = 0

def capture_harvest(g):

    global physical_steps
    global detail

    physical_steps += 1

    every = max(
        1,
        round(
            240*HARVEST_SPEED/FPS
        )
    )

    if physical_steps%every:
        return

    vt.update_tool(
        g["robot"],
        g["flange"],
        g["tool"]
    )

    g["update_carried"]()

    active = g.get("active")
    released = g.get("released",[])

    current = (
        active["target"]
        if active is not None
        else "-"
    )

    detail = (
        f"NMPC replay | Active: {current}"
        f" | Released: {len(released)}/4"
    )

    write_frame()

def finish_video(g):

    global stage,detail

    stage = 5

    collected = sum(
        g["inside_basket"](fruit)
        for fruit in g["released"]
    )

    detail = (
        f"Mission ended | Collected: "
        f"{collected}/4 "
        "| 901 optimized steps"
    )

    hold(4)

# ==========================================
# Reuse existing successful replay
# ==========================================

source = Path(
    "replay_continuous_harvest.py"
).read_text()

anchor = 'status = "RUNNING"'

assert anchor in source

source = source.replace(
    anchor,
    "scan_sequence(globals())\n\n"
    +anchor,
    1
)

anchor = "    update_released()"

assert anchor in source

source = source.replace(
    anchor,
    anchor+
    "\n    capture_harvest(globals())",
    1
)

anchor = "    else:\n\n        p.disconnect()"

assert anchor in source

source = source.replace(
    anchor,
    "    else:\n\n"
    "        finish_video(globals())\n"
    "        p.disconnect()",
    1
)

sys.argv = [
    "replay_continuous_harvest.py",
    "--direct"
]


cv2.namedWindow(
    "Autonomous Harvesting - NTU LCL",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Autonomous Harvesting - NTU LCL",
    1920,1080
)

namespace = {
    "__name__":"__main__",
    "__file__":
        "replay_continuous_harvest.py",

    "scan_sequence":scan_sequence,
    "capture_harvest":capture_harvest,
    "finish_video":finish_video
}

try:

    exec(
        compile(
            source,
            "research_video_replay",
            "exec"
        ),
        namespace
    )


finally:

    print("DEMO FINISHED")
    print("Press any key to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if p.isConnected():
        p.disconnect()
