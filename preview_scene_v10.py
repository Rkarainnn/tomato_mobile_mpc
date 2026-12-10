import time
import json
import pybullet as p

from types import SimpleNamespace

import tm5_greenhouse_scene_v10 as scene

p.connect(
    p.GUI,
    options=(
        "--background_color_red=0.90 "
        "--background_color_green=0.92 "
        "--background_color_blue=0.94"
    )
)

try:

    p.configureDebugVisualizer(
        p.COV_ENABLE_GUI, 0
    )

    p.configureDebugVisualizer(
        p.COV_ENABLE_SHADOWS, 1
    )

    p.setRealTimeSimulation(0)

    scene.scene()

    robot, joints, flange = scene.load_robot()

    for link in range(-1, p.getNumJoints(robot)):

        p.changeVisualShape(
            robot,
            link,
            rgbaColor=[0.76, 0.78, 0.81, 1],
            specularColor=[0.30, 0.30, 0.30]
        )

    scene.setup_camera(
        SimpleNamespace(
            yaw=-145,
            pitch=-15,
            distance=1.35
        )
    )

    for target in scene.TARGETS:

        x, y, z = target["center"]

        p.addUserDebugText(
            target["name"],
            [x, y, z+0.075],
            textColorRGB=[0.15, 0.15, 0.15],
            textSize=1.4
        )

    print("\n===== V10 SCENE RESULT =====")
    print(json.dumps(scene.SCENE_V10_STATS, indent=2))

    print("Tomatoes:", len(scene.TARGETS))
    print("Leaflets:", len(scene.LEAF_REGIONS))
    print("Rigid segments:", len(scene.RIGID_SEGMENTS))

    while p.isConnected():
        time.sleep(0.1)

finally:

    if p.isConnected():
        p.disconnect()
