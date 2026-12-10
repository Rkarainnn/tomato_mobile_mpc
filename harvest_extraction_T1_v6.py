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
OUT = R/"harvest_extraction_v6/T1"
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


    # =================================================
    # ADAPTIVE PAYLOAD EXTRACTION
    # =================================================

    from scipy.optimize import linprog

    MAX_STEPS = 240
    DIFF = 0.0001
    TOL = 1e-6

    path = [q_pick.copy()]

    first_failure = list(bad)[:10]

    status = (
        "START_BLOCKED"
        if bad else "NOT_EXTRACTED"
    )

    rng = np.random.default_rng(42)

    interface_items = [
        item for item in items
        if item["category"]=="cut_interface"
    ]

    def cut_values(q):

        values = {}

        for name,a,b,r in get_parts(q):

            if name.startswith("robot_"):
                continue

            for item in interface_items:

                key = name+":"+item["id"]

                values[key] = distance(
                    a,b,r,item
                )

        return values

    keys = sorted(initial_cut)

    def cut_vector(q):

        values = cut_values(q)

        return np.asarray([
            values[k] for k in keys
        ])

    def cut_jacobian(q):

        jac = np.zeros(
            (len(keys),len(q))
        )

        for j in range(len(q)):

            dq = np.zeros(len(q))
            dq[j] = DIFF

            jac[:,j] = (
                cut_vector(q+dq)
                -cut_vector(q-dq)
            )/(2*DIFF)

        return jac

    def deficit(d):

        return np.maximum(
            MARGIN-d,0
        )

    def score(d):

        e = deficit(d)

        return float(
            np.sum(e**2)
        )

    def candidate_directions(q,d,jac):

        candidates = []

        active = d < MARGIN-TOL

        # Maximize minimum predicted
        # separation progress.

        A = []
        B = []

        for i in range(len(d)):

            row = np.zeros(len(q)+1)

            row[:-1] = -jac[i]

            if active[i]:

                row[-1] = 1.0
                bound = 0.0

            else:

                bound = d[i]-MARGIN

            A.append(row)
            B.append(bound)

        bounds = [
            (
                max(-STEP,lower[j]-q[j]),
                min(STEP,upper[j]-q[j])
            )
            for j in range(len(q))
        ]

        bounds.append((0,None))

        cost = np.zeros(len(q)+1)
        cost[-1] = -1

        sol = linprog(
            cost,
            A_ub=np.asarray(A),
            b_ub=np.asarray(B),
            bounds=bounds,
            method="highs"
        )

        if sol.success:

            candidates.append(
                sol.x[:-1]
            )

        # Gradient of total squared
        # clearance deficit.

        gradient = jac.T@deficit(d)

        if np.linalg.norm(gradient)>1e-12:

            candidates.append(gradient)

        # Direction toward the original home.

        candidates.append(
            np.asarray(m.HOME)-q
        )

        # Individual joint alternatives.

        for j in range(len(q)):

            v = np.zeros(len(q))
            v[j] = 1.0

            candidates.extend([v,-v])

        # Additional local alternatives.

        for _ in range(128):

            candidates.append(
                rng.normal(size=len(q))
            )

        return candidates

    history = []

    if not bad:

        q = q_pick.copy()

        for iteration in range(MAX_STEPS):

            d = cut_vector(q)

            if np.all(d>=MARGIN-TOL):

                status = "EXTRACTION_CANDIDATE"
                break

            jac = cut_jacobian(q)

            required = np.minimum(
                d,MARGIN
            )

            old_score = score(d)

            feasible_candidates = []

            for v in candidate_directions(
                q,d,jac
            ):

                norm = np.max(np.abs(v))

                if norm<1e-12:
                    continue

                v = v/norm

                for scale in [
                    1.0,0.5,0.25,0.1,0.05,0.025
                ]:

                    delta = STEP*scale*v

                    trial = q+delta

                    if (
                        np.any(trial<lower)
                        or np.any(trial>upper)
                    ):
                        continue

                    trial_d = cut_vector(
                        trial
                    )

                    if np.any(
                        trial_d<required-TOL
                    ):
                        continue

                    value = score(trial_d)

                    if value>=old_score-1e-12:
                        continue

                    feasible_candidates.append((
                        value,
                        trial,
                        trial_d
                    ))

            feasible_candidates.sort(
                key=lambda x:x[0]
            )


            accepted = None

            DENSE_SUBSTEPS = 32
            DENSE_TOL = 1e-8

            rejected_dense = 0
            rejected_collision = 0

            for value,trial,trial_d in (
                feasible_candidates
            ):

                previous_d = d.copy()

                dense_valid = True

                # Fast interface-only screening.
                # Check every intermediate state.

                for fraction in np.linspace(
                    0,1,DENSE_SUBSTEPS+1
                )[1:]:

                    sample = (
                        q+fraction*(trial-q)
                    )

                    sample_d = cut_vector(sample)

                    required_dense = np.minimum(
                        previous_d,MARGIN
                    )

                    if np.any(
                        sample_d
                        <required_dense-DENSE_TOL
                    ):

                        dense_valid = False
                        rejected_dense += 1
                        break

                    previous_d = sample_d

                if not dense_valid:
                    continue

                # Full environment and self-collision
                # validation of the same segment.

                previous_cut = cut_values(q)

                for fraction in np.linspace(
                    0,1,DENSE_SUBSTEPS+1
                )[1:]:

                    sample = (
                        q+fraction*(trial-q)
                    )

                    sample_bad,sample_cut = (
                        evaluate(sample)
                    )

                    if sample_bad:

                        dense_valid = False

                        rejected_collision += 1

                        first_failure = (
                            list(sample_bad)[:10]
                        )

                        break

                    for key,val in sample_cut.items():

                        if val < (
                            min(
                                previous_cut[key],
                                MARGIN
                            )-DENSE_TOL
                        ):

                            dense_valid = False

                            first_failure = [key]

                            break

                    if not dense_valid:
                        break

                    previous_cut = sample_cut

                if not dense_valid:
                    continue

                final_d = np.asarray([
                    previous_cut[k]
                    for k in keys
                ])

                accepted = (
                    trial,final_d
                )

                break

            print(
                "Dense screening:",
                "| Candidates:",
                len(feasible_candidates),
                "| Interface rejected:",
                rejected_dense,
                "| Collision rejected:",
                rejected_collision,
                flush=True
            )

            if accepted is None:

                status = "LOCAL_SEARCH_BLOCKED"
                break

            q,d = accepted

            path.append(q.copy())

            history.append({
                "step":iteration+1,
                "minimum_clearance_mm":
                    float(d.min()*1000),
                "remaining_deficit_mm":
                    float(deficit(d).sum()*1000),
                "active_interface_pairs":
                    int((d<MARGIN-TOL).sum())
            })

            print(
                "Step",iteration+1,
                "| Min:",round(d.min()*1000,3),
                "mm",
                "| Active:",
                int((d<MARGIN-TOL).sum()),
                "| Deficit:",
                round(deficit(d).sum()*1000,3),
                "mm",
                flush=True
            )

            if np.all(d>=MARGIN-TOL):

                status = "EXTRACTION_CANDIDATE"
                break

    if status=="NOT_EXTRACTED":

        status = "MAX_STEPS_REACHED"

    if status=="EXTRACTION_CANDIDATE":

        first_failure = []

    np.savez_compressed(
        OUT/"accepted_path.npz",
        q_rad=np.asarray(path)
    )

    (OUT/"extraction_history.json").write_text(
        json.dumps(history,indent=2)
    )

    final_cut = cut_vector(path[-1])

    print("\\n===== ADAPTIVE EXTRACTION =====")

    print("Status:",status)

    print("Accepted samples:",len(path))

    print(
        "Final minimum clearance:",
        round(final_cut.min()*1000,3),"mm"
    )

    print(
        "Remaining active pairs:",
        int((final_cut<MARGIN-TOL).sum())
    )

    result = {
        "target":"T1",
        "status":status,
        "accepted_samples":len(path),
        "first_failure":first_failure,
        "cut_branch_radius_mm":rod_radius*1000,
        "initial_cut_clearances_mm":{
            k:v*1000 for k,v in initial_cut.items()
        },
        
        "final_minimum_clearance_mm":
            float(final_cut.min()*1000),
        "remaining_interface_pairs":
            int((final_cut<MARGIN-TOL).sum()),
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
