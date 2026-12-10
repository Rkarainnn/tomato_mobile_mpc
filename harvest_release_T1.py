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

import harvest_local_rod_model as update
from harvest_basket import HarvestBasket

R = Path("results")
OUT = R/"harvest_release/T1"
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

rod_radius = None

for item in db.items:

    item = dict(item)

    if item["id"] == f"LOCAL_ROD_{cut_id}":

        item["id"] = "CUT_BRANCH"
        item["category"] = "cut_interface"

        rod_radius = float(
            np.asarray(
                item["parameters"]
            ).reshape(-1)[6]
        )

    items.append(item)

assert rod_radius is not None

def segment_distance(pts,a,b):

    ab = b-a

    t = np.clip(
        (pts-a)@ab/max(ab@ab,1e-12),
        0,1
    )

    return np.linalg.norm(
        pts-a-t[...,None]*ab,
        axis=-1
    )


# =====================================================
# CUT INTERFACE UNCERTAINTY MODEL
# =====================================================

SCAN = R/"active_scan_v2/scan_20261209_170537"

with np.load(
    SCAN/"tomato_model_13_views/semantic_map.npz"
) as data:

    voxel = float(data["voxel_size"])

indices = [828,885]

assert np.all(owners[indices]==0)
assert np.all(ids[indices]==-1)

expected = np.array([
    [0.508008,-0.199249,0.770166],
    [0.511654,-0.202926,0.770378]
])

assert np.max(
    np.abs(points[indices]-expected)
)<0.00001

keys = np.floor(
    points[indices]/voxel
).astype(np.int64)

evidence = {
    i:set() for i in indices
}

for view in range(13):

    with np.load(
        SCAN/f"S{view}/scan.npz"
    ) as data:

        pts = data["points"]
        raw_ids = data["object_ids"].reshape(-1)
        labels = data["labels"].reshape(-1)

        grid = np.floor(
            pts/voxel
        ).astype(np.int64)

        for i,key in zip(indices,keys):

            mask = (
                (grid==key).all(axis=1)
                & (labels==0)
            )

            evidence[i].update(
                raw_ids[mask].tolist()
            )

registry_data = read(
    "harvest_object_registry/registry.json"
)["A"]

allowed = {
    registry_data["calyx_id"],
    registry_data["stem_id"],
    cut_id
}

cut_point = np.asarray(
    registry_data["cut_point_m"]
)

verified = {}

print("\n===== CUT VOXEL EVIDENCE =====")

for i in indices:

    observed = evidence[i]

    near_cut = (
        np.linalg.norm(
            points[i]-cut_point
        ) <= 0.005
    )

    verified[i] = (
        bool(observed)
        and observed.issubset(allowed)
        and near_cut
    )

    print(
        "Index:",i,
        "| Raw IDs:",sorted(observed),
        "| Interface candidate:",verified[i]
    )

# Rod observations already represented
# by their corresponding capsules.

rod_ids = {cut_id}

for item in items:

    if item["id"].startswith("LOCAL_ROD_"):

        rod_ids.add(
            int(item["id"].split("_")[-1])
        )

isolated = np.zeros(
    len(points),dtype=bool
)

isolated[indices] = True

represented = np.isin(
    ids,list(rod_ids)
)

retained = owners != 1

new_items = []

removed = 0
rebuilt = 0

for item in items:

    if (
        item["category"]!="unclassified"
        or item["kind"]!="box"
    ):

        new_items.append(item)
        continue

    lo = np.asarray(item["lower"])
    hi = np.asarray(item["upper"])

    inside = (
        (points>=lo-1e-9).all(axis=1)
        &
        (points<=hi+1e-9).all(axis=1)
        & retained
    )

    if not np.any(inside & isolated):

        new_items.append(item)
        continue

    remain = points[
        inside
        & ~isolated
        & ~represented
    ]

    if not len(remain):

        removed += 1
        continue

    low = np.maximum(
        lo,remain.min(axis=0)-0.008
    )

    high = np.minimum(
        hi,remain.max(axis=0)+0.008
    )

    assert (
        (remain>=low-1e-9).all()
        and (remain<=high+1e-9).all()
    )

    child = dict(item)

    child["lower"] = low
    child["upper"] = high

    child["parameters"] = np.r_[
        (low+high)/2,
        (high-low)/2
    ].reshape(
        np.asarray(
            item["parameters"]
        ).shape
    )

    new_items.append(child)

    rebuilt += 1

# Preserve both uncertain observations
# as independent sphere obstacles.

for i in indices:

    c = points[i]

    rad = 0.008

    category = (
        "cut_interface"
        if verified[i]
        else "unclassified"
    )

    new_items.append({
        "id":f"CUT_UNCERTAIN_{i}",
        "category":category,
        "kind":"tomato",
        "parameters":np.r_[c,rad],
        "lower":c-rad,
        "upper":c+rad
    })

items = new_items

print("\n===== CUT REGION MODEL =====")
print("Removed duplicate boxes:",removed)
print("Rebuilt mixed boxes:",rebuilt)
print("Preserved uncertain spheres:",len(indices))
print("Interface candidates:",int(sum(verified.values())))
print("Environment obstacles:",len(items))

(OUT/"cut_evidence.json").write_text(
    json.dumps({
        "points":{
            str(i):{
                "xyz_m":points[i].tolist(),
                "raw_ids":sorted(evidence[i]),
                "interface_candidate":bool(verified[i])
            }
            for i in indices
        },
        "removed_boxes":removed,
        "rebuilt_boxes":rebuilt,
        "physical_contact_validated":False
    },indent=2)
)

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
                    x["category"]=="cut_interface"
                    for x in items
                ])
            ):

                item = items[i]
                d = distance(a,b,r,item)

                key = name+":"+item["id"]

                if (
                    item["category"]=="cut_interface"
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


    # =============================================
    # PAYLOAD-AWARE TRANSPORT RRT-CONNECT
    # =============================================

    import time
    from collections import Counter

    nmpc_dir = (
        R/"harvest_extraction_nmpc_v4/T1"
    )

    nmpc_result = json.loads(
        (nmpc_dir/"summary.json").read_text()
    )

    assert (
        nmpc_result["status"]
        =="EXTRACTION_NMPC_SUCCESS"
    )

    with np.load(
        nmpc_dir/"trajectory.npz"
    ) as data:

        q_start = data["q_rad"][-1].copy()

    basket_config = read(
        "harvest_basket_v2/basket.json"
    )["selected"]

    q_goal = np.asarray(
        basket_config["q_rad"],
        dtype=float
    )

    q_start = np.asarray(
        q_start,dtype=float
    ).reshape(6)

    q_goal = q_goal.reshape(6)

    STEP_RRT = 0.20

    CHECK_STEP = np.deg2rad(0.5)
    FINAL_STEP = np.deg2rad(0.25)

    MAX_ITER = 3000
    TIME_LIMIT = 180.0

    rng = np.random.default_rng(42)

    failure_counts = Counter()

    stats = {
        "state_checks":0,
        "edge_checks":0,
        "iterations":0
    }

    def transport_violations(q):

        q = np.asarray(q)

        stats["state_checks"] += 1

        violations = {}

        if not np.isfinite(q).all():

            return {"nonfinite_state":0.0}

        if (
            np.any(q<lower-1e-9)
            or np.any(q>upper+1e-9)
        ):

            return {"joint_limit":0.0}

        regular,interface = evaluate(q)

        violations.update(regular)

        # The extraction stage is finished.
        # All interface obstacles are now hard.

        for name,d in interface.items():

            if d<MARGIN-1e-6:

                violations[name] = float(d)

        return violations

    def state_valid(q):

        violations = transport_violations(q)

        if violations:

            failure_counts.update(
                violations.keys()
            )

            return False

        return True

    def edge_valid(a,b,resolution=CHECK_STEP):

        stats["edge_checks"] += 1

        delta = b-a

        n = max(
            1,int(np.ceil(
                np.max(np.abs(delta))
                /resolution
            ))
        )

        for fraction in np.linspace(
            0,1,n+1
        )[1:]:

            if not state_valid(
                a+fraction*delta
            ):

                return False

        return True

    def print_violations(label,violations):

        print(
            label,
            "| Violations:",
            len(violations)
        )

        for name,value in list(
            violations.items()
        )[:15]:

            print(
                "  ",name,
                "| Distance:",
                round(float(value)*1000,3),
                "mm"
            )


    # ============================================
    # VIRTUAL RELEASE AND BASKET STATE UPDATE
    # ============================================

    transport_dir = R/"harvest_transport_nmpc/T1"

    summary = json.loads(
        (transport_dir/"summary.json").read_text()
    )

    assert summary["status"] == (
        "TRANSPORT_NMPC_SUCCESS"
    )

    with np.load(
        transport_dir/"trajectory.npz"
    ) as data:

        q_final = data["q_rad"][-1].copy()

        u_final = data["u_rad_s"][-1].copy()

    assert np.max(np.abs(u_final)) < 0.01

    assert np.max(
        np.abs(q_final-q_goal)
    ) < 1e-6

    validator.set_q(q_final)

    final_bad = transport_violations(q_final)

    assert not final_bad

    parts = get_parts(q_final)

    arm_parts = parts[:9]
    payload = parts[9:]

    assert len(payload) == 8

    basket_xy = np.asarray(
        basket_config["position_m"]
        if "position_m" in basket_config
        else np.asarray(tcp(q_goal)).reshape(3)
    ).reshape(-1)[:2]

    rim_z = float(basket.top_z)
    bottom_z = float(basket.bottom_z)

    inner_half = 0.125-0.005

    def bounds(parts):

        lows = []
        highs = []

        for name,a,b,r in parts:

            lows.append(
                np.minimum(a,b)-r
            )

            highs.append(
                np.maximum(a,b)+r
            )

        return (
            np.min(lows,axis=0),
            np.max(highs,axis=0)
        )

    low,high = bounds(payload)

    opening_low = basket_xy-inner_half
    opening_high = basket_xy+inner_half

    inside_opening = bool(
        np.all(low[:2]>=opening_low)
        and np.all(high[:2]<=opening_high)
    )

    above_rim = float(low[2]-rim_z)

    print("\n===== RELEASE INITIAL CHECK =====")

    print("Payload parts:",len(payload))

    print("Basket XY:",basket_xy.tolist())

    print("Inside opening:",inside_opening)

    print(
        "Payload bottom above rim:",
        round(above_rim*1000,3),"mm"
    )

    print(
        "Final joint velocity:",
        float(np.max(np.abs(u_final)))
    )

    # Leave 1 mm above basket bottom in
    # this geometric virtual placement test.

    FINAL_BOTTOM_GAP = 0.001

    final_bottom = (
        bottom_z+FINAL_BOTTOM_GAP
    )

    drop_distance = float(
        low[2]-final_bottom
    )

    assert drop_distance>=0

    basket_items = [
        item for item in items
        if "basket" in item["id"].lower()
    ]

    assert len(basket_items)==5, (
        "Basket obstacle IDs:",
        [x["id"] for x in basket_items]
    )

    nonbasket_items = [
        item for item in items
        if "basket" not in item["id"].lower()
    ]

    def shifted_payload(z):

        shift = np.array([0.,0.,-z])

        return [
            (name,a+shift,b+shift,r)
            for name,a,b,r in payload
        ]

    def arm_distance(a,b,r,arm_part):

        name,aa,bb,rr = arm_part

        obstacle = {
            "kind":"rigid",
            "parameters":np.r_[aa,bb,rr]
        }

        return distance(
            a,b,r,obstacle
        )

    # Tool contact is permitted only as a
    # separating release interface.

    tool_part = arm_parts[7]

    previous_tool = {
        name:arm_distance(a,b,r,tool_part)
        for name,a,b,r in payload
    }

    def validate_release(parts,previous_tool):

        low,high = bounds(parts)

        if (
            np.any(low[:2]<opening_low-1e-9)
            or np.any(high[:2]>opening_high+1e-9)
        ):

            return False,"BASKET_WALL",None

        if low[2]<final_bottom-1e-9:

            return False,"BASKET_BOTTOM",None

        tool_clearance = {}

        for name,a,b,r in parts:

            lo = np.minimum(a,b)-r
            hi = np.maximum(a,b)+r

            # All non-basket obstacles retain
            # the original 20 mm margin.

            for item in nonbasket_items:

                broad = np.linalg.norm(
                    np.maximum(
                        np.maximum(
                            np.asarray(
                                item["lower"]
                            )-hi,
                            lo-np.asarray(
                                item["upper"]
                            )
                        ),0
                    )
                )

                if broad>MARGIN+0.001:
                    continue

                d = distance(
                    a,b,r,item
                )

                if d<MARGIN-1e-6:

                    return False,{
                        "pair":name+":"+item["id"],
                        "distance_mm":float(d*1000)
                    },None

            for j,arm_part in enumerate(arm_parts):

                d = arm_distance(
                    a,b,r,arm_part
                )

                if j==7:

                    required = min(
                        previous_tool[name],
                        0.003
                    )

                    if d<required-1e-6:

                        return False,{
                            "pair":name+":TOOL",
                            "distance_mm":float(d*1000),
                            "required_mm":
                                float(required*1000)
                        },None

                    tool_clearance[name] = float(d)

                elif d<0.003-1e-6:

                    return False,{
                        "pair":name+":"+arm_part[0],
                        "distance_mm":float(d*1000)
                    },None

        return True,None,tool_clearance

    # Check the complete vertical release path
    # at a maximum interval of 1 mm.

    n = max(
        1,int(np.ceil(drop_distance/0.001))
    )

    status = "VIRTUAL_RELEASE_SUCCESS"

    failure = None

    checked = 0

    accepted = []

    if not inside_opening or above_rim<0:

        status = "RELEASE_START_BLOCKED"

    else:

        print("\n===== RELEASE SWEEP =====")

        for z in np.linspace(
            0,drop_distance,n+1
        ):

            moved = shifted_payload(z)

            valid,reason,new_tool = (
                validate_release(
                    moved,previous_tool
                )
            )

            checked += 1

            if not valid:

                status = "RELEASE_PATH_BLOCKED"

                failure = {
                    "drop_mm":float(z*1000),
                    "reason":reason
                }

                break

            accepted.append(float(z))

            previous_tool = new_tool

    placed = shifted_payload(drop_distance)

    placed_low,placed_high = bounds(placed)

    if status=="VIRTUAL_RELEASE_SUCCESS":

        if min(previous_tool.values())<0.003:

            status = "TOOL_NOT_SEPARATED"

    released = bool(
        status=="VIRTUAL_RELEASE_SUCCESS"
    )

    fruit_center = next(
        (a+b)/2
        for name,a,b,r in placed
        if name=="fruit"
    )

    print("\n===== VIRTUAL RELEASE RESULT =====")

    result = {
        "target":"T1",
        "status":status,
        "inside_basket_opening":inside_opening,
        "initial_above_rim_mm":above_rim*1000,
        "vertical_release_distance_mm":
            drop_distance*1000,
        "release_samples_checked":checked,
        "final_fruit_center_m":
            fruit_center.tolist() if released else None,
        "final_payload_lower_m":
            placed_low.tolist() if released else None,
        "final_payload_upper_m":
            placed_high.tolist() if released else None,
        "robot_joint_state_rad":q_final.tolist(),
        "robot_moved_during_release":False,
        "fruit_released":released,
        "physical_release_validated":False,
        "failure":failure
    }

    if released:

        # Store the placed object in the
        # robot-base coordinate frame.

        placed_geometry = []

        for name,a,b,r in placed:

            placed_geometry.append({
                "name":name,
                "a_m":a.tolist(),
                "b_m":b.tolist(),
                "radius_m":float(r)
            })

        task_state = {
            "current_state":"NEXT_TARGET",
            "completed_targets":["T1"],
            "remaining_targets":["T2","T3","T4"],
            "attached_payload":None,
            "current_q_rad":q_final.tolist(),
            "basket_contents":[{
                "target":"T1",
                "coordinate_frame":"robot_base",
                "parts":placed_geometry
            }]
        }

        (OUT/"task_state.json").write_text(
            json.dumps(task_state,indent=2)
        )

    np.savez_compressed(
        OUT/"release_path.npz",
        downward_displacement_m=
            np.asarray(accepted),
        q_rad=q_final
    )

    (OUT/"summary.json").write_text(
        json.dumps(result,indent=2)
    )

    print(json.dumps(result,indent=2))

finally:
    p.disconnect()
