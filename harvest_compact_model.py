import json
import inspect
from pathlib import Path

import numpy as np
import casadi as ca
import pybullet as p

import tm5_greenhouse_scene as scene
import harvest_object_registry as registry

ROOT = Path("results")
OUT = ROOT/"harvest_compact_model"
OUT.mkdir(parents=True,exist_ok=True)

RODS = {}
MESHES = {}

old_rod = scene.rod
old_mesh = scene.mesh


def tracked_rod(a,b,radius,*args,**kwargs):

    caller = inspect.currentframe().f_back

    body = old_rod(
        a,b,radius,*args,**kwargs
    )

    if body >= 0:

        RODS[body] = {
            "type":"rod",
            "source":caller.f_code.co_name,
            "a":np.asarray(a).tolist(),
            "b":np.asarray(b).tolist(),
            "radius":float(radius)
        }

    return body


def tracked_mesh(vertices,faces,*args,**kwargs):

    caller = inspect.currentframe().f_back

    body = old_mesh(
        vertices,faces,*args,**kwargs
    )

    MESHES[body] = {
        "type":"mesh",
        "source":caller.f_code.co_name
    }

    return body


p.connect(p.DIRECT)

try:

    scene.rod = tracked_rod
    scene.mesh = tracked_mesh

    objects = registry.build_scene()

finally:

    scene.rod = old_rod
    scene.mesh = old_mesh

    p.disconnect()


ownership = json.loads(
    (ROOT/"harvest_object_registry/registry.json")
    .read_text()
)

for name,row in objects.items():

    assert row["movable_ids"] == (
        ownership[name]["movable_ids"]
    ),name


compound = json.loads(
    (ROOT/"harvest_compound_payload/validation.json")
    .read_text()
)

payload = json.loads(
    (ROOT/"harvest_payload/validation.json")
    .read_text()
)

blockers = json.loads(
    (ROOT/"harvest_remaining_blockers/diagnosis.json")
    .read_text()
)

with np.load(
    ROOT/"harvest_object_ownership/"
    "semantic_map_owned.npz"
) as data:

    points = data["points"]
    ids = data["recovered_object_ids"]
    owners = data["movable_owner"]

KIN = ROOT/"tool_kinematics_v2"

fp = ca.Function.load(
    str(KIN/"flange_position.casadi")
)

fr = ca.Function.load(
    str(KIN/"flange_rotation.casadi")
)


def segment_distance(pts,a,b):

    ab = b-a

    t = np.clip(
        (pts-a)@ab
        /max(ab@ab,1e-12),
        0,1
    )

    return np.linalg.norm(
        pts-a-t[...,None]*ab,
        axis=-1
    )


def part(name,a,b,r):

    return {
        "name":name,
        "a_local_m":np.asarray(a).tolist(),
        "b_local_m":np.asarray(b).tolist(),
        "radius_m":float(r)
    }


results = {}

for i,name in enumerate("ABCD",1):

    target = f"T{i}"

    row = ownership[name]

    c = np.asarray(row["center_m"])
    r = float(row["radius_m"])

    q = np.asarray(
        payload[target]["pick_q_rad"]
    )

    pos = np.asarray(fp(q)).reshape(3)
    rot = np.asarray(fr(q)).reshape(3,3)

    def local(pts):
        return (
            np.asarray(pts)-pos
        )@rot

    # Preserve the previous fruit envelope.
    fruit = compound[target]["parts"][0]

    top = c+[0,0,0.85*r]

    calyx_points = points[
        (owners==i)
        & (ids==row["calyx_id"])
    ]

    stem_points = points[
        (owners==i)
        & (ids==row["stem_id"])
    ]

    # Calyx: one conservative sphere.
    calyx_center = top+[0,0,-0.0035]

    vertices = []

    for j in range(6):

        angle = 2*np.pi*j/6

        d = np.array([
            np.cos(angle),
            np.sin(angle),0
        ])

        s = np.array([
            -d[1],d[0],0
        ])

        vertices.extend([
            top,
            top+d*0.35*r+s*0.12*r,
            top+d*0.88*r+[0,0,-0.007],
            top+d*0.35*r-s*0.12*r
        ])

    calyx_geometry = np.vstack([
        vertices,
        calyx_points
    ])

    calyx_radius = np.linalg.norm(
        calyx_geometry-calyx_center,
        axis=1
    ).max()+0.003

    # Stem: one capsule.
    stem_a = top
    stem_b = top+[0,0,0.018]

    stem_radius = 0.0022

    if len(stem_points):

        stem_radius = max(
            stem_radius,
            segment_distance(
                stem_points,
                stem_a,
                stem_b
            ).max()
        )

    stem_radius += 0.003

    parts = [
        fruit,
        part(
            "calyx",
            local(calyx_center),
            local(calyx_center),
            calyx_radius
        ),
        part(
            "stem",
            local(stem_a),
            local(stem_b),
            stem_radius
        )
    ]

    pts = local(points[owners==i])

    covered = np.zeros(
        len(pts),dtype=bool
    )

    for item in parts:

        a = np.asarray(item["a_local_m"])
        b = np.asarray(item["b_local_m"])

        covered |= (
            segment_distance(pts,a,b)
            <= item["radius_m"]+1e-8
        )

    assert covered.all(),target

    # Identify the stationary branch attached
    # to the short fruit stem.
    cut = np.asarray(row["cut_point_m"])

    connected = []

    for body,rod in RODS.items():

        if body in row["movable_ids"]:
            continue

        a = np.asarray(rod["a"])
        b = np.asarray(rod["b"])

        if min(
            np.linalg.norm(a-cut),
            np.linalg.norm(b-cut)
        )<1e-7:

            connected.append(body)

    assert len(connected)==1,(
        target,connected
    )

    classified = {}

    for key,count in (
        blockers[target]["object_counts"].items()
    ):

        if not key.startswith("Body_"):

            classified[key] = {
                "count":count,
                "type":"unresolved"
            }

            continue

        body = int(key.split("_")[-1])

        info = RODS.get(
            body,
            MESHES.get(body,{"type":"unknown"})
        )

        classified[key] = {
            "count":count,
            **info,
            "cut_interface":
                body in connected
        }

    results[target] = {
        "parts":parts,
        "payload_capsules":len(parts),
        "total_capsules":9+len(parts),
        "coverage":float(covered.mean()),
        "cut_interface_ids":connected,
        "blocker_geometry":classified,
        "collision_validated":False
    }

    print("\n",target)

    print("Payload parts:",len(parts))

    print(
        "Coverage:",
        round(covered.mean()*100,3),"%"
    )

    print("Cut interface:",connected)

    print(
        "Calyx radius:",
        round(calyx_radius*1000,2),"mm"
    )

    print(
        "Stem radius:",
        round(stem_radius*1000,2),"mm"
    )

    for key,info in classified.items():

        print(
            key,
            "| Points:",info["count"],
            "| Type:",info["type"],
            "| Source:",info.get("source","N/A"),
            "| Cut:",info.get("cut_interface",False)
        )

(OUT/"model.json").write_text(
    json.dumps(results,indent=2)
)

(OUT/"scene_geometry.json").write_text(
    json.dumps({
        "rods":RODS,
        "meshes":MESHES
    },indent=2)
)

print("\n===== COMPACT MODEL COMPLETE =====")
