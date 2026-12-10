import json
import argparse
import inspect
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p

import tm5_greenhouse_scene as scene

from harvesting.target_manager import TargetManager
from harvesting.cut_interface import CutInterfaceDetector


parser = argparse.ArgumentParser()

parser.add_argument(
    "--gui",action="store_true"
)

args = parser.parse_args()

manager = TargetManager.from_environment()

detector = CutInterfaceDetector(manager)

results = {}

visualize = []

print("\n===== SCENE GEOMETRY CONSISTENCY =====")

for target_id,target in manager.targets.items():

    center = target.center

    radius = target.radius

    record = detector.matches[
        target_id
    ]["record"]

    excluded = {
        int(record["fruit_id"]),
        int(record["calyx_id"]),
        int(record["stem_id"])
    }

    conflicts = []

    for oid,rod in detector.rods.items():

        if oid in excluded:
            continue

        a = np.asarray(rod["a"])
        b = np.asarray(rod["b"])

        ab = b-a

        length = float(
            np.linalg.norm(ab)
        )

        if length<1e-10:
            continue

        t = np.clip(
            (center-a)@ab/(ab@ab),
            0,1
        )

        closest = a+t*ab

        d = float(
            np.linalg.norm(
                center-closest
            )
        )

        rod_radius = float(
            rod["radius"]
        )

        clearance = (
            d-radius-rod_radius
        )

        if clearance>=0:
            continue

        # Approximate smaller inner envelope.
        # This is a screening test, not mesh proof.

        inner_radius = radius*0.80

        deep = bool(
            d<inner_radius
        )

        row = {
            "rod_id":int(oid),
            "source":rod.get(
                "source","unknown"
            ),
            "rod_length_mm":
                length*1000,
            "rod_radius_mm":
                rod_radius*1000,
            "centerline_distance_mm":
                d*1000,
            "fruit_radius_mm":
                radius*1000,
            "sphere_clearance_mm":
                clearance*1000,
            "closest_point_m":
                closest.tolist(),
            "centerline_fraction":
                float(t),
            "deep_intersection_candidate":
                deep,
            "a_m":a.tolist(),
            "b_m":b.tolist()
        }

        conflicts.append(row)

        if deep:

            visualize.append(
                (target_id,row,center)
            )

    conflicts.sort(
        key=lambda x:
            x["centerline_distance_mm"]
    )

    results[target_id] = {
        "overlap_candidates":
            len(conflicts),
        "deep_candidates":sum(
            x["deep_intersection_candidate"]
            for x in conflicts
        ),
        "conflicts":conflicts
    }

    print("\nTarget:",target_id)

    print(
        "Fruit center:",center.tolist()
    )

    print(
        "Overlap candidates:",
        len(conflicts)
    )

    for row in conflicts[:10]:

        print(
            "Rod:",row["rod_id"],
            "| Source:",row["source"],
            "| Centerline distance:",
            round(
                row["centerline_distance_mm"],3
            ),
            "mm",
            "| Deep intersection:",
            row["deep_intersection_candidate"]
        )


out = Path("results/general_harvest")

out.mkdir(parents=True,exist_ok=True)

(out/"scene_geometry_check.json").write_text(
    json.dumps(results,indent=2)
)

print("\n===== SCENE GEOMETRY SUMMARY =====")

for target_id,row in results.items():

    print(
        target_id,
        "| Overlap candidates:",
        row["overlap_candidates"],
        "| Deep candidates:",
        row["deep_candidates"]
    )


print("\n===== PLANT GENERATION SOURCE =====")

if hasattr(scene,"plant"):

    source,start = inspect.getsourcelines(
        scene.plant
    )

    for i,line in enumerate(source):

        if any(
            key in line for key in [
                "rod(",
                "tie",
                "wire",
                "compound(",
                "attach("
            ]
        ):

            print(
                start+i,
                line.strip()
            )


if args.gui:

    p.connect(
        p.GUI,
        options=(
            "--background_color_red=0.90 "
            "--background_color_green=0.92 "
            "--background_color_blue=0.94"
        )
    )

    try:

        scene.scene()

        scene.setup_camera(
            SimpleNamespace(
                yaw=-145,
                pitch=-15,
                distance=1.35
            )
        )

        p.configureDebugVisualizer(
            p.COV_ENABLE_GUI,0
        )

        p.setRealTimeSimulation(0)

        for target_id,row,center in visualize:

            a = row["a_m"]
            b = row["b_m"]

            closest = row[
                "closest_point_m"
            ]

            # Red line: original rod axis.

            p.addUserDebugLine(
                a,b,
                [1,0,0],
                lineWidth=5
            )

            # Blue line: fruit center to rod.

            p.addUserDebugLine(
                center.tolist(),
                closest,
                [0,0.4,1],
                lineWidth=4
            )

            label_pos = np.asarray(b)+[
                0,0,0.025
            ]

            p.addUserDebugText(
                (
                    target_id+
                    " Rod "+
                    str(row["rod_id"])
                ),
                label_pos.tolist(),
                textColorRGB=[1,0,0],
                textSize=1.5
            )

        print("\n===== GEOMETRY GUI =====")

        print("Red: suspicious rod centerline")
        print("Blue: fruit-to-rod distance")
        print("Close GUI or press Ctrl+C")

        while p.isConnected():

            time.sleep(0.1)

    finally:

        if p.isConnected():
            p.disconnect()
