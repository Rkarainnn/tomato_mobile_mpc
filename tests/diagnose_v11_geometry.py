import json
from pathlib import Path

import numpy as np
import pybullet as p

from scipy.spatial import cKDTree

from harvesting.environment_v11 import EnvironmentV11
from harvesting.payload_v11 import PayloadBuilderV11

import tm5_greenhouse_scene_v11 as scene


ROOT = Path(
    "results/active_scan_v11/"
    "scan_20261210_154223"
)

env = EnvironmentV11(ROOT)
builder = PayloadBuilderV11(env)

OUT = ROOT/"geometry_refinement"
OUT.mkdir(parents=True,exist_ok=True)


def segment_distance(x,a,b):

    x = np.asarray(x)
    a = np.asarray(a)
    b = np.asarray(b)

    ab = b-a

    t = np.clip(
        (x-a)@ab/max(ab@ab,1e-12),
        0,1
    )

    return np.linalg.norm(
        x-a-t[:,None]*ab,
        axis=1
    )


def capsule_distance(a,b,r,c,d,s):

    length = np.linalg.norm(b-a)

    samples = (
        a[None,:]
        +np.linspace(0,1,129)[:,None]
        *(b-a)[None,:]
    )

    distance = segment_distance(
        samples,c,d
    )

    return float(
        distance.min()
        -r-s-length/256
    )


# ==========================================
# 1. UNKNOWN OBJECT GEOMETRY
# ==========================================

unknown_report = []

p.connect(p.DIRECT)

try:

    scene.scene()

    print("\n===== UNKNOWN OBJECT GEOMETRY =====")

    unknown_ids = np.unique(
        env.ids[env.labels==0]
    )

    live = {
        p.getBodyUniqueId(i)
        for i in range(p.getNumBodies())
    }

    for oid in unknown_ids:

        oid = int(oid)

        if oid not in live:

            print("Missing body:",oid)
            continue

        xyz = env.points[
            (env.labels==0)
            &(env.ids==oid)
        ]

        visual = p.getVisualShapeData(oid)

        shapes = []

        for shape in visual:

            shapes.append({
                "geometry_type":int(shape[2]),
                "dimensions":list(shape[3]),
                "local_position":list(shape[5])
            })

        pos,orn = (
            p.getBasePositionAndOrientation(
                oid
            )
        )

        row = {
            "id":oid,
            "points":len(xyz),
            "position_m":list(pos),
            "orientation":list(orn),
            "shapes":shapes,
            "observed_lower_m":
                xyz.min(axis=0).tolist(),
            "observed_upper_m":
                xyz.max(axis=0).tolist()
        }

        unknown_report.append(row)

        print(json.dumps(row,indent=2))

finally:

    p.disconnect()


# ==========================================
# 2. PAYLOAD COLLISION DIAGNOSTIC
# ==========================================

reports = {}

for target_id,target in env.targets.items():

    candidate = (
        ROOT/"extraction_baseline"
        /f"{target_id}_candidate.npz"
    )

    with np.load(candidate) as data:

        q = data["q_rad"]

    payload = builder.build(
        target_id,q
    )

    world = payload.world_parts(
        q,builder.fp,builder.fr
    )

    info = env.interfaces[target_id]

    fruit_points = env.points[
        env.ids==info["fruit_id"]
    ]

    calyx_points = env.points[
        env.ids==info["calyx_id"]
    ]

    stem_points = env.points[
        env.ids==info["stem_id"]
    ]

    payload_points = {
        "fruit":fruit_points,
        "stem":stem_points,
        "calyx":calyx_points
    }

    rows = []

    print("\n===== TARGET",target_id,"=====")

    print("Payload geometry:")

    for name,a,b,r in world:

        print(
            name,
            "| radius:",
            round(r*1000,3),
            "mm | length:",
            round(
                np.linalg.norm(b-a)*1000,3
            ),
            "mm"
        )

    for key in [
        "semi_flexible_capsules",
        "tension_segments"
    ]:

        for item in env.data[key]:

            if item["id"]==info["fixed_branch_id"]:
                continue

            c = np.asarray(item["a_m"])
            d = np.asarray(item["b_m"])

            radius = float(item["radius_m"])

            physical_radius = float(
                item["physical_radius_m"]
            )

            obstacle_points = env.points[
                env.ids==item["object_id"]
            ]

            if not len(obstacle_points):
                continue

            tree = cKDTree(obstacle_points)

            for name,a,b,r in world:

                modeled = capsule_distance(
                    a,b,r,c,d,radius
                )

                if modeled>=0.020:
                    continue

                # Remove only explicit obstacle
                # padding; preserve payload radius.

                unpadded = capsule_distance(
                    a,b,r,
                    c,d,physical_radius
                )

                component = (
                    "calyx"
                    if name.startswith("calyx")
                    else name
                )

                xyz = payload_points[component]

                observed = float(
                    tree.query(xyz,k=1)[0].min()
                )

                rows.append({
                    "payload_part":name,
                    "obstacle":item["id"],
                    "category":item["category"],
                    "subtype":item.get("subtype"),
                    "modeled_clearance_mm":
                        modeled*1000,
                    "physical_obstacle_clearance_mm":
                        unpadded*1000,
                    "observed_point_distance_mm":
                        observed*1000,
                    "payload_radius_mm":
                        float(r*1000),
                    "obstacle_physical_radius_mm":
                        physical_radius*1000,
                    "obstacle_model_radius_mm":
                        radius*1000
                })

    rows.sort(
        key=lambda x:
            x["modeled_clearance_mm"]
    )

    print(
        "\nModeled margin violations:",
        len(rows)
    )

    print(
        "Remaining envelope overlaps "
        "after removing obstacle padding:",
        sum(
            x["physical_obstacle_clearance_mm"]<0
            for x in rows
        )
    )

    print("\nWorst collision pairs:")

    for row in rows[:15]:

        print(
            row["payload_part"],
            row["obstacle"],
            "| Model:",
            round(
                row["modeled_clearance_mm"],3
            ),
            "| Unpadded:",
            round(
                row["physical_obstacle_clearance_mm"],3
            ),
            "| Point distance:",
            round(
                row["observed_point_distance_mm"],3
            ),
            "mm"
        )

    reports[target_id] = rows


(OUT/"diagnosis.json").write_text(
    json.dumps({
        "unknown_objects":unknown_report,
        "payload_obstacle_pairs":reports
    },indent=2)
)

print("\n===== V11 REFINEMENT SUMMARY =====")

for target,rows in reports.items():

    print(
        target,
        "| Margin violations:",len(rows),
        "| Modeled overlaps:",
        sum(
            x["modeled_clearance_mm"]<0
            for x in rows
        ),
        "| Unpadded overlaps:",
        sum(
            x["physical_obstacle_clearance_mm"]<0
            for x in rows
        )
    )

print("Saved:",OUT/"diagnosis.json")
