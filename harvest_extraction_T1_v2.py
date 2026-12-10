import json
from pathlib import Path
from collections import Counter

import numpy as np
import casadi as ca
import pybullet as p

import nmpc_tcp_v4_fast as m
import nmpc_baseline as baseline
import tm5_greenhouse_scene as scene
import virtual_tool as vt

import harvest_environment_update as update
from harvest_basket import HarvestBasket

R = Path("results")
OUT = R/"harvest_extraction_v2/T1"
OUT.mkdir(parents=True,exist_ok=True)

MARGIN = 0.020
STEP = np.deg2rad(0.5)

def read(path):
    return json.loads((R/path).read_text())

compact = read("harvest_extraction_v2/T1/payload_model.json")
basket_data = read("harvest_basket_v2/basket.json")["selected"]
geometry = read("harvest_compact_model/scene_geometry.json")

cut_id = compact["cut_interface_ids"][0]
rod = geometry["rods"][str(cut_id)]

with np.load(R/"harvest_object_ownership/semantic_map_owned.npz") as data:
    mask = data["labels"] == 0
    points = data["points"][mask]
    ids = data["recovered_object_ids"][mask]
    owners = data["movable_owner"][mask]

db,ti,center,radius,*_ = update.create_environment(
    "T1",["T1"]
)

items = []

# Replace only confirmed cut-branch observations
# with one capsule. Preserve all other observations.

for item in db.items:

    if item["category"] != "unclassified":
        items.append(item)
        continue

    lo = np.asarray(item["lower"])
    hi = np.asarray(item["upper"])

    inside = (
        (points >= lo-1e-9).all(axis=1)
        & (points <= hi+1e-9).all(axis=1)
        & (owners != 1)
    )

    if not np.any(inside & (ids == cut_id)):
        items.append(item)
        continue

    remain = points[inside & (ids != cut_id)]

    if len(remain) == 0:
        continue

    child = dict(item)

    low = np.maximum(
        lo,remain.min(axis=0)-0.008
    )

    high = np.minimum(
        hi,remain.max(axis=0)+0.008
    )

    child["lower"] = low
    child["upper"] = high

    child["parameters"] = np.r_[
        (low+high)/2,(high-low)/2
    ].reshape(
        np.asarray(item["parameters"]).shape
    )

    items.append(child)

a = np.asarray(rod["a"])
b = np.asarray(rod["b"])

def segment_distance(pts,a,b):
    ab = b-a
    t = np.clip(
        (pts-a)@ab/max(ab@ab,1e-12),
        0,1
    )
    return np.linalg.norm(
        pts-a-t[...,None]*ab,axis=-1
    )

rod_points = points[ids == cut_id]

rod_radius = max(
    rod["radius"],
    segment_distance(rod_points,a,b).max()
)+0.008

items.append({
    "id":"CUT_BRANCH",
    "category":"cut_interface",
    "kind":"rigid",
    "parameters":np.r_[a,b,rod_radius],
    "lower":np.minimum(a,b)-rod_radius,
    "upper":np.maximum(a,b)+rod_radius
})

# Add basket walls to the planning model.

tcp,direction,fk,radii,meta = m.load_models()

fp = ca.Function.load(str(
    R/"tool_kinematics_v2/flange_position.casadi"
))

fr = ca.Function.load(str(
    R/"tool_kinematics_v2/flange_rotation.casadi"
))

with np.load(
    R/"nmpc_tcp_complete/T1/rigid_trajectory.npz"
) as data:
    approach = data["q_rad"].copy()

q_pick = approach[-1]

p.connect(p.DIRECT)

try:
    scene.scene()

    robot = p.loadURDF(
        str(scene.URDF),
        useFixedBase=True,
        flags=p.URDF_USE_SELF_COLLISION
    )

    joints,names,lower,upper,vel,links = (
        baseline.get_robot_info(robot)
    )

    flange = links["flange"]

    baseline.set_q(robot,joints,q_pick)

    tool = vt.create_tool(robot,flange)
    adapter = vt.ADAPTER_IDS[tool]

    basket = HarvestBasket(
        basket_data["position_m"],
        basket_data["basket_top_z_m"]
    )

    for i,(c,h) in enumerate(zip(
        basket.local_positions,
        basket.half_extents
    )):

        items.append({
            "id":f"BASKET_{i}",
            "category":"basket",
            "kind":"box",
            "parameters":np.r_[c,h],
            "lower":c-h,
            "upper":c+h
        })

    LO = np.asarray([x["lower"] for x in items])
    HI = np.asarray([x["upper"] for x in items])

    original_db,original_ti,*_ = m.create_environment("T1")

    functions = m.create_pair_functions(fk,radii)

    collision = m.CollisionModel(
        original_db,fk,radii,functions,original_ti
    )

    validator = m.FullValidator(
        robot,joints,flange,tool,adapter,
        links,lower,upper,collision
    )

    def distance(a,b,r,item):

        samples = np.linspace(a,b,33)
        v = np.asarray(item["parameters"]).reshape(-1)

        if item["kind"] == "box":

            d = np.linalg.norm(
                np.maximum(
                    np.abs(samples-v[:3])-v[3:6],0
                ),axis=1
            )

        elif item["kind"] == "tomato":

            d = np.linalg.norm(
                samples-v[:3],axis=1
            )-v[3]

        elif item["kind"] == "rigid":

            d = segment_distance(
                samples,v[:3],v[3:6]
            )-v[6]

        else:
            raise ValueError(item["kind"])

        return float(
            d.min()-r-np.linalg.norm(b-a)/64
        )

    def get_parts(q):

        A,B = fk(q)
        A = np.asarray(A).T
        B = np.asarray(B).T

        parts = [
            (f"robot_{i}",A[i],B[i],float(radii[i]))
            for i in range(9)
        ]

        pos = np.asarray(fp(q)).reshape(3)
        rot = np.asarray(fr(q)).reshape(3,3)

        for part in compact["parts"]:

            a = pos+rot@np.asarray(part["a_local_m"])
            b = pos+rot@np.asarray(part["b_local_m"])

            parts.append((
                part["name"],a,b,part["radius_m"]
            ))

        return parts

    def evaluate(q):

        violations = {}
        cut_distances = {}

        parts = get_parts(q)

        for name,a,b,r in parts:

            low = np.minimum(a,b)-r
            high = np.maximum(a,b)+r

            broad = np.linalg.norm(
                np.maximum(
                    np.maximum(LO-high,low-HI),0
                ),axis=1
            )

            for i in np.flatnonzero(
                (broad <= MARGIN+0.001)
                | np.array([
                    x["id"]=="CUT_BRANCH"
                    for x in items
                ])
            ):

                item = items[i]
                d = distance(a,b,r,item)

                key = name+":"+item["id"]

                if (
                    item["id"]=="CUT_BRANCH"
                    and not name.startswith("robot_")
                ):
                    cut_distances[key] = d

                elif d < MARGIN-1e-6:
                    violations[key] = d

        # Conservative payload versus robot geometry.
        # Tool index 7 is the attachment interface.

        for name,a,b,r in parts[9:]:

            for link,oa,ob,rr in parts[:9]:

                if link == "robot_7":
                    continue

                samples = np.linspace(a,b,33)

                d = (
                    segment_distance(samples,oa,ob).min()
                    -r-rr-np.linalg.norm(b-a)/64
                )

                if d<0.003:
                    violations[name+":"+link] = float(d)

        validator.set_q(q)

        ok,reason = validator.actual_geometry_valid()

        if not ok:
            violations["actual:"+str(reason)] = -1.0

        return violations,cut_distances

    bad,initial_cut = evaluate(q_pick)

    start_details = []

    for key,d in sorted(
        bad.items(),key=lambda x:x[1]
    ):

        start_details.append({
            "pair":key,
            "distance_mm":float(d*1000)
        })

    (OUT/"start_blockers.json").write_text(
        json.dumps(start_details,indent=2)
    )


    print("\n===== EXTRACTION START =====")
    print("Non-interface violations:",len(bad))

    for key,d in sorted(
        bad.items(),key=lambda x:x[1]
    )[:10]:

        print(key,round(d*1000,3),"mm")

    print("Initial cut clearances (mm):")

    for key,d in initial_cut.items():
        print(key,round(d*1000,3))

    # Search the reverse path only when
    # the non-interface start is feasible.

    path = [q_pick.copy()]
    previous_cut = initial_cut.copy()

    status = "START_BLOCKED" if bad else "NOT_EXTRACTED"
    first_failure = list(bad)[:10]

    if not bad:

        for qa,qb in zip(
            approach[::-1][:-1],
            approach[::-1][1:]
        ):

            n = max(1,int(np.ceil(
                np.max(np.abs(qb-qa))/STEP
            )))

            for t in np.linspace(0,1,n+1)[1:]:

                q = qa+t*(qb-qa)

                bad,current = evaluate(q)

                # Existing cut-interface deficit must
                # not increase; restore 20 mm clearance.
                for key,d in current.items():

                    old = previous_cut.get(key,MARGIN)

                    required = min(old,MARGIN)

                    if d < required-1e-6:
                        bad[key] = d

                if bad:

                    status = "REVERSE_PATH_BLOCKED"
                    first_failure = list(bad)[:10]
                    break

                path.append(q.copy())
                previous_cut = current

                if all(
                    d>=MARGIN-1e-6
                    for d in current.values()
                ):

                    status = "EXTRACTION_CANDIDATE"
                    break

            if status != "NOT_EXTRACTED":
                break

    result = {
        "target":"T1",
        "status":status,
        "accepted_samples":len(path),
        "first_failure":first_failure,
        "cut_branch_radius_mm":rod_radius*1000,
        "initial_cut_clearances_mm":{
            k:v*1000 for k,v in initial_cut.items()
        },
        "nmpc_executed":False,
        "physical_contact_validated":False
    }

    if status=="EXTRACTION_CANDIDATE":

        np.savez(
            OUT/"extraction_candidate.npz",
            q_rad=np.asarray(path)
        )

    (OUT/"summary.json").write_text(
        json.dumps(result,indent=2)
    )

    print("\n===== EXTRACTION RESULT =====")
    print(json.dumps(result,indent=2))

finally:
    p.disconnect()
