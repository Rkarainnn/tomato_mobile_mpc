import time
import json
import argparse

import pybullet as p

from types import SimpleNamespace

import tm5_greenhouse_scene_v11 as scene
import virtual_tool as vt


parser = argparse.ArgumentParser()

parser.add_argument(
    "--semantic",action="store_true"
)

parser.add_argument(
    "--check",action="store_true"
)

args = parser.parse_args()

mode = (
    "semantic"
    if args.semantic
    else "natural"
)

p.connect(
    p.DIRECT if args.check else p.GUI,
    options=(
        "--background_color_red=0.90 "
        "--background_color_green=0.92 "
        "--background_color_blue=0.94"
    )
)

try:

    p.configureDebugVisualizer(
        p.COV_ENABLE_GUI,0
    )

    p.configureDebugVisualizer(
        p.COV_ENABLE_SHADOWS,1
    )

    p.setRealTimeSimulation(0)

    scene.scene()

    robot,joints,flange = (
        scene.load_robot()
    )

    for link in range(
        -1,p.getNumJoints(robot)
    ):

        p.changeVisualShape(
            robot,link,
            rgbaColor=[
                0.76,0.78,0.81,1
            ],
            specularColor=[
                0.30,0.30,0.30
            ]
        )

    scene.register_robot(robot)

    tool = vt.create_tool(
        robot,flange
    )

    scene.register_tool(tool)

    adapter = vt.ADAPTER_IDS[tool]

    scene.register_tool(adapter)

    scene.setup_camera(
        SimpleNamespace(
            yaw=-145,
            pitch=-15,
            distance=1.35
        )
    )

    if not args.check:

        try:

            eye,right,vp = (
                scene.camera_geometry()
            )

            scene.project_logo(
                robot,eye,right
            )

        except Exception as exc:

            print("Logo warning:",exc)

    for target in scene.TARGETS:

        x,y,z = target["center"]

        p.addUserDebugText(
            target["name"],
            [x,y,z+0.075],
            textColorRGB=[0.15,0.15,0.15],
            textSize=1.4
        )

    result = scene.export_registry()

    print("\n===== V11 SEMANTIC SCENE =====")

    for name,count in (
        result["object_counts"].items()
    ):

        print(name,":",count)

    print("\n===== GENERATION STATS =====")

    print(json.dumps(
        result["generation_stats"],
        indent=2
    ))

    print("\n===== FRUIT GEOMETRY CHECK =====")

    print(json.dumps(
        result["fruit_geometry_check"],
        indent=2
    ))

    print("\nTomatoes:",len(scene.TARGETS))

    print(
        "Semi-flexible segments:",
        len(scene.SEMI_FLEXIBLE_SEGMENTS)
    )

    print(
        "Tension segments:",
        len(scene.TENSION_SEGMENTS)
    )

    print(
        "Registry saved:",
        "results/scene_v11/semantic_registry.json"
    )

    assert len(scene.TARGETS)>0

    assert len(
        scene.SEMI_FLEXIBLE_SEGMENTS
    )>0

    if not args.check:

        scene.apply_render_mode(mode)

        print("\n===== KEYBOARD =====")
        print("N : Natural mode")
        print("S : Semantic mode")
        print("Q : Quit")

        while p.isConnected():

            keys = p.getKeyboardEvents()

            if keys.get(
                ord("n"),0
            ) & p.KEY_WAS_TRIGGERED:

                scene.apply_render_mode(
                    "natural"
                )

                print("Natural mode")

            if keys.get(
                ord("s"),0
            ) & p.KEY_WAS_TRIGGERED:

                scene.apply_render_mode(
                    "semantic"
                )

                print("Semantic mode")

            if keys.get(
                ord("q"),0
            ) & p.KEY_WAS_TRIGGERED:

                break

            time.sleep(0.02)

finally:

    if p.isConnected():

        p.disconnect()
