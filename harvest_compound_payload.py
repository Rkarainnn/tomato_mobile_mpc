import json
from pathlib import Path
from collections import Counter

import numpy as np
import casadi as ca

import harvest_environment_update as update

ROOT = Path("results")
OUT = ROOT/"harvest_compound_payload"
OUT.mkdir(parents=True,exist_ok=True)

registry = json.loads(
    (ROOT/"harvest_object_registry/registry.json")
    .read_text()
)

payload = json.loads(
    (ROOT/"harvest_payload/validation.json")
    .read_text()
)

KIN = ROOT/"tool_kinematics_v2"

fp = ca.Function.load(
    str(KIN/"flange_position.casadi")
)

fr = ca.Function.load(
    str(KIN/"flange_rotation.casadi")
)

with np.load(
    ROOT/"harvest_object_ownership/"
    "semantic_map_owned.npz"
) as data:

    points = data["points"]
    owners = data["movable_owner"]


def capsule(name,a,b,r):

    return {
        "name":name,
        "a":np.asarray(a,float),
        "b":np.asarray(b,float),
        "radius":float(r)
    }


def point_segment(points,a,b):

    ab = b-a

    t = np.clip(
        (points-a)@ab
        /max(ab@ab,1e-12),
        0,1
    )

    nearest = a+t[...,None]*ab

    return np.linalg.norm(
        points-nearest,axis=-1
    )


def build_payload(target,center,radius):

    number = int(target[1:])
    row = registry["ABCD"[number-1]]

    c = np.asarray(row["center_m"])
    r = float(row["radius_m"])

    assert np.linalg.norm(c-center)<0.015

    # Conservative fruit envelope.
    fruit_r = max(
        radius,
        1.035*r+np.linalg.norm(c-center)
    )

    parts = [
        capsule(
            "fruit",center,center,fruit_r
        )
    ]

    top = c+[0,0,0.85*r]

    # Six calyx lobes.
    for j in range(6):

        angle = 2*np.pi*j/6

        d = np.array([
            np.cos(angle),
            np.sin(angle),0
        ])

        s = np.array([
            -d[1],d[0],0
        ])

        tip = top+d*0.88*r+[0,0,-0.007]

        vertices = np.array([
            top,
            top+d*0.35*r+s*0.12*r,
            tip,
            top+d*0.35*r-s*0.12*r
        ])

        rad = point_segment(
            vertices,top,tip
        ).max()+0.001

        parts.append(
            capsule(
                f"calyx_{j}",
                top,tip,rad
            )
        )

    parts.append(
        capsule(
            "stem",
            top,
            top+[0,0,0.018],
            0.0022
        )
    )

    # Verify coverage of transferred observations.
    pts = points[owners==number]

    covered = np.zeros(
        len(pts),dtype=bool
    )

    for part in parts:

        covered |= (
            point_segment(
                pts,part["a"],part["b"]
            ) <= part["radius"]+1e-8
        )

    missing = pts[~covered]

    # Preserve uncovered observations.
    # Additional spheres represent observed
    # geometry with 3 mm provisional padding.
    for i,pt in enumerate(missing):

        parts.append(
            capsule(
                f"observed_{i}",
                pt,pt,0.003
            )
        )

    return parts,len(pts),len(missing)


def distance_lower_bound(part,item):

    a,b = part["a"],part["b"]
    r = part["radius"]

    samples = np.linspace(a,b,33)

    v = np.asarray(
        item["parameters"]
    ).reshape(-1)

    if item["kind"]=="box":

        delta = np.maximum(
            np.abs(samples-v[:3])-v[3:6],
            0
        )

        d = np.linalg.norm(delta,axis=1)

    elif item["kind"]=="tomato":

        d = (
            np.linalg.norm(
                samples-v[:3],axis=1
            )-v[3]
        )

    elif item["kind"]=="rigid":

        d = point_segment(
            samples,v[:3],v[3:6]
        )-v[6]

    else:
        raise ValueError(item["kind"])

    return float(
        d.min()-r-np.linalg.norm(b-a)/64
    )


results = {}

for target in ["T1","T2","T3","T4"]:

    db,ti,c,r,*_ = (
        update.create_environment(
            target,[target]
        )
    )

    c = np.asarray(c).reshape(3)

    parts,npoints,extra = build_payload(
        target,c,r
    )

    q = np.asarray(
        payload[target]["pick_q_rad"]
    )

    pos = np.asarray(fp(q)).reshape(3)
    rot = np.asarray(fr(q)).reshape(3,3)

    local_parts = []

    blockers = []
    minimum = np.inf

    for part in parts:

        a,b = part["a"],part["b"]
        rad = part["radius"]

        local_parts.append({
            "name":part["name"],
            "a_local_m":
                (rot.T@(a-pos)).tolist(),
            "b_local_m":
                (rot.T@(b-pos)).tolist(),
            "radius_m":rad
        })

        lo = np.minimum(a,b)-rad
        hi = np.maximum(a,b)+rad

        delta = np.maximum(
            np.maximum(
                db.lower-hi,
                lo-db.upper
            ),0
        )

        indices = np.flatnonzero(
            np.linalg.norm(delta,axis=1)
            <=0.030
        )

        for i in indices:

            item = db.items[i]

            d = distance_lower_bound(
                part,item
            )

            minimum = min(minimum,d)

            if d<0.020:

                blockers.append({
                    "part":part["name"],
                    "obstacle":item["id"],
                    "category":item["category"],
                    "distance_mm":d*1000
                })

    blockers.sort(
        key=lambda x:x["distance_mm"]
    )

    results[target] = {
        "parts":local_parts,
        "payload_capsules":len(parts),
        "total_capsules":9+len(parts),
        "transferred_points":npoints,
        "additional_spheres":extra,
        "margin_violations":len(blockers),
        "overlap_lower_bound_pairs":sum(
            x["distance_mm"]<0
            for x in blockers
        ),
        "minimum_evaluated_clearance_mm":
            float(minimum*1000)
            if np.isfinite(minimum)
            else None,
        "categories":dict(Counter(
            x["category"] for x in blockers
        )),
        "blockers":blockers,
        "simulation_geometry_used":True,
        "transfer_path_validated":False
    }

(OUT/"validation.json").write_text(
    json.dumps(results,indent=2)
)

print("\n===== COMPOUND PAYLOAD RESULT =====")

for target,row in results.items():

    print("\n",target)

    print("Capsules:",row["payload_capsules"])
    print("Extra spheres:",row["additional_spheres"])
    print("Margin violations:",row["margin_violations"])
    print("Possible overlaps:",
          row["overlap_lower_bound_pairs"])

    print("Categories:",row["categories"])

    for b in row["blockers"][:5]:

        print(
            b["part"],
            b["obstacle"],
            b["category"],
            round(b["distance_mm"],3),
            "mm"
        )
