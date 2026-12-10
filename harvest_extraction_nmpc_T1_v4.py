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
OUT = R/"harvest_extraction_nmpc_v4/T1"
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


    # ================================================
    # PAYLOAD EXTRACTION NMPC
    # ================================================

    import time

    DT = 0.1
    N = 3
    MAX_STEPS = 120

    VMAX = np.minimum(
        np.abs(np.asarray(vel)),0.35
    )


    SOLVER_SUBSTEPS = 8
    VALIDATION_SUBSTEPS = 16

    VMAX = np.minimum(
        VMAX,np.deg2rad(0.5)/DT
    )

    print(
        "Extraction velocity limit:",
        VMAX.tolist()
    )

    WQ = 100.0
    WU = 0.05
    WDU = 0.5
    WE = 100.0

    with np.load(
        R/"harvest_extraction_v6/T1/accepted_path.npz"
    ) as data:

        reference = data["q_rad"].copy()

    assert len(reference)>1

    assert np.max(
        np.abs(reference[0]-q_pick)
    )<1e-7

    if bad:
        raise RuntimeError(
            "Initial non-interface state blocked"
        )

    def symbolic_parts(q):

        A,B = fk(q)

        parts = [
            (
                f"robot_{i}",
                A[:,i],
                B[:,i],
                float(radii[i])
            )
            for i in range(9)
        ]

        pos = fp(q)
        rot = fr(q)

        for part in compact["parts"]:

            a = pos+rot@ca.DM(
                part["a_local_m"]
            )

            b = pos+rot@ca.DM(
                part["b_local_m"]
            )

            parts.append((
                part["name"],
                a,b,
                float(part["radius_m"])
            ))

        return parts

    def symbolic_distance(a,b,r,item):

        v = np.asarray(
            item["parameters"]
        ).reshape(-1)

        t = ca.DM(
            np.linspace(0,1,33)
            .reshape(1,33)
        )

        samples = (
            ca.repmat(a,1,33)
            +(b-a)@t
        )

        if item["kind"]=="box":

            center = ca.DM(v[:3])
            half = ca.DM(v[3:6])

            delta = ca.fmax(
                ca.fabs(
                    samples-ca.repmat(center,1,33)
                )-ca.repmat(half,1,33),
                0
            )

            dist = ca.sqrt(
                ca.sum1(delta**2)+1e-12
            )-1e-6

        elif item["kind"]=="tomato":

            center = ca.DM(v[:3])

            delta = (
                samples-ca.repmat(center,1,33)
            )

            dist = ca.sqrt(
                ca.sum1(delta**2)+1e-12
            )-1e-6-v[3]

        elif item["kind"]=="rigid":

            oa = ca.DM(v[:3])
            ob = ca.DM(v[3:6])

            ab = ob-oa

            relative = (
                samples-ca.repmat(oa,1,33)
            )

            t2 = ca.fmin(
                ca.fmax(
                    ab.T@relative
                    /(ca.dot(ab,ab)+1e-12),
                    0
                ),1
            )

            delta = relative-ab@t2

            dist = ca.sqrt(
                ca.sum1(delta**2)+1e-12
            )-1e-6-v[6]

        else:
            raise ValueError(item["kind"])

        length = ca.sqrt(
            ca.sumsqr(b-a)+1e-12
        )

        return (
            ca.mmin(dist)-r-length/64
        )

    # Select nearby obstacle pairs.
    # Mandatory interface pairs always included.

    def select_pairs(states):

        pairs = set()

        for q in states:

            for j,(name,a,b,r) in enumerate(
                get_parts(q)
            ):

                lo = np.minimum(a,b)-r
                hi = np.maximum(a,b)+r

                broad = np.linalg.norm(
                    np.maximum(
                        np.maximum(
                            LO-hi,lo-HI
                        ),0
                    ),axis=1
                )

                for i in np.flatnonzero(
                    broad<0.050
                ):

                    pairs.add((j,int(i)))

                if j>=9:

                    for i,item in enumerate(items):

                        if (
                            item["category"]
                            =="cut_interface"
                        ):

                            pairs.add((j,i))

        return sorted(pairs)

    def build_solver(q0,previous_u,refs,pairs):

        opti = ca.Opti()


        goal = np.asarray(refs[0])

        delta = goal-np.asarray(q0)

        assert np.max(np.abs(delta))>1e-10

        alpha = opti.variable(N)

        opti.subject_to(
            opti.bounded(0,alpha,1)
        )

        # Complete this local segment
        # within the prediction horizon.

        opti.subject_to(
            ca.sum1(alpha)==1
        )

        finish_segment = (
            np.max(np.abs(delta))
            <=np.deg2rad(0.05)
        )

        if finish_segment:

            opti.subject_to(
                alpha[0]==1
            )

        else:

            opti.subject_to(
                alpha[0]>=0.25
            )

        U = (
            ca.DM(delta)
            @ ca.reshape(alpha,1,N)
        )/DT


        Q = [ca.DM(q0)]

        objective = 0

        for k in range(N):

            uk = U[:,k]

            q_next = Q[-1]+DT*uk

            opti.subject_to(
                opti.bounded(
                    -ca.DM(VMAX),
                    uk,
                    ca.DM(VMAX)
                )
            )

            opti.subject_to(
                opti.bounded(
                    ca.DM(lower),
                    q_next,
                    ca.DM(upper)
                )
            )


            states = [
                Q[-1]+
                (q_next-Q[-1])*s/SOLVER_SUBSTEPS

                for s in range(
                    SOLVER_SUBSTEPS+1
                )
            ]

            geometries = [
                symbolic_parts(state)
                for state in states
            ]

            for j,i in pairs:

                item = items[i]

                interface = (
                    j>=9
                    and item["category"]
                    =="cut_interface"
                )

                distances = []

                for geometry in geometries:

                    name,a,b,r = geometry[j]

                    distances.append(
                        symbolic_distance(
                            a,b,r,item
                        )
                    )

                for s in range(
                    1,SOLVER_SUBSTEPS+1
                ):

                    d0 = distances[s-1]
                    d1 = distances[s]

                    if interface:

                        opti.subject_to(
                            d1>=ca.fmin(
                                d0,MARGIN
                            )-1e-7
                        )

                        objective += (
                            WE/SOLVER_SUBSTEPS
                            *ca.fmax(
                                MARGIN-d1,0
                            )**2
                        )

                    else:

                        opti.subject_to(
                            d1>=MARGIN
                        )

            old_u = (
                ca.DM(previous_u)
                if k==0 else U[:,k-1]
            )

            objective += (
                WQ*ca.sumsqr(
                    q_next-ca.DM(refs[k])
                )
                +WU*ca.sumsqr(uk)
                +WDU*ca.sumsqr(uk-old_u)
            )

            Q.append(q_next)

        objective += 200*ca.sumsqr(
            Q[-1]-ca.DM(refs[-1])
        )

        opti.minimize(objective)


        guess = np.full(N,1.0/N)

        if finish_segment:

            guess[:] = 0
            guess[0] = 1

        opti.set_initial(
            alpha,guess
        )

        opti.solver(
            "ipopt",
            {"print_time":False},
            {
                "print_level":0,
                "max_iter":100,
                "max_cpu_time":10.0,
                "tol":1e-6,
                "acceptable_tol":1e-4,
                "hessian_approximation":
                    "limited-memory"
            }
        )

        sol = opti.solve()

        return np.asarray(
            sol.value(U)
        ).reshape(6,N)

    def validate_step(q,u,old_cut):

        q_next = q+DT*u

        if np.any(
            np.abs(u)>VMAX+1e-7
        ):
            return False,None,"velocity"

        n = VALIDATION_SUBSTEPS

        previous = old_cut.copy()

        for t in np.linspace(0,1,n+1)[1:]:

            trial = q+t*(q_next-q)

            violations,cut = evaluate(trial)

            if violations:

                return (
                    False,None,
                    list(violations)[:5]
                )

            for key,d in cut.items():

                required = min(
                    previous[key],MARGIN
                )

                if d<required-1e-6:

                    return (
                        False,None,{
                            "pair":key,
                            "fraction":float(t),
                            "distance_mm":float(d*1000),
                            "required_mm":float(required*1000),
                            "deficit_mm":
                                float((required-d)*1000)
                        }
                    )

            previous = cut

        return True,previous,None


    q = q_pick.copy()

    previous_u = np.zeros(6)
    current_cut = initial_cut.copy()

    trajectory = [q.copy()]
    controls = []
    history = []

    cursor = 1

    status = "MAX_STEPS_REACHED"

    # Verify the V5 reference using the
    # denser external validator first.

    print("\\n===== DENSE REFERENCE CHECK =====")

    reference_valid = True

    check_cut = initial_cut.copy()

    for i in range(1,len(reference)):

        qa = reference[i-1]
        qb = reference[i]

        test_u = (qb-qa)/DT

        valid,next_cut,reason = validate_step(
            qa,test_u,check_cut
        )

        if not valid:

            reference_valid = False

            print(
                "Reference segment:",i,
                "| FAILED:",reason
            )

            break

        check_cut = next_cut

        print(
            "Reference segment:",i,
            "| PASS | Minimum:",
            round(min(check_cut.values())*1000,3),
            "mm"
        )

    if not reference_valid:

        status = "DENSE_REFERENCE_FAILED"

    else:

        print(
            "Dense reference validation: PASS"
        )

        print("\\n===== PATH-CONSTRAINED NMPC =====")

        for step in range(MAX_STEPS):

            goal = reference[cursor]

            delta = goal-q

            # Predict along one local segment.

            refs = np.tile(
                goal,(N,1)
            )

            pairs = select_pairs([
                q,
                q+delta/4,
                q+delta/2,
                q+delta*0.75,
                goal
            ])

            print(
                "Solving step:",step+1,
                "| Segment:",cursor,
                "| Pairs:",len(pairs),
                flush=True
            )

            start_time = time.perf_counter()

            try:

                solution = build_solver(
                    q,
                    previous_u,
                    refs,
                    pairs
                )

            except RuntimeError as exc:

                status = "SOLVER_FAILED"

                print(str(exc)[-1000:])

                break

            solver_ms = (
                time.perf_counter()-start_time
            )*1000

            u = solution[:,0]

            if not np.isfinite(u).all():

                status = "INVALID_CONTROL"

                break

            valid,new_cut,reason = validate_step(
                q,u,current_cut
            )

            if not valid:

                status = "VALIDATION_FAILED"

                print(
                    "Rejected control:",reason
                )

                break

            q = q+DT*u

            current_cut = new_cut

            previous_u = u.copy()

            trajectory.append(q.copy())
            controls.append(u.copy())

            minimum = min(
                current_cut.values()
            )

            active = sum(
                d<MARGIN-1e-6
                for d in current_cut.values()
            )

            error = np.max(
                np.abs(q-goal)
            )

            history.append({
                "step":step+1,
                "segment":cursor,
                "minimum_clearance_mm":
                    float(minimum*1000),
                "active_pairs":int(active),
                "solver_ms":solver_ms,
                "selected_pairs":len(pairs),
                "joint_error_deg":
                    float(np.rad2deg(error))
            })

            print(
                "Step",step+1,
                "| Segment:",cursor,
                "| Min:",round(minimum*1000,3),
                "mm | Active:",active,
                "| Error:",
                round(np.rad2deg(error),6),
                "deg | Solver:",
                round(solver_ms,1),"ms",
                flush=True
            )

            if error<1e-8:

                if cursor<len(reference)-1:

                    cursor += 1

                else:

                    if active!=0:

                        status = (
                            "TERMINAL_MARGIN_FAILED"
                        )

                        break

                    # Explicit stationary hold.
                    # This is not a replayed motion.

                    hold = np.zeros(6)

                    valid,new_cut,reason = (
                        validate_step(
                            q,hold,current_cut
                        )
                    )

                    if not valid:

                        status = (
                            "FINAL_HOLD_FAILED"
                        )

                        break

                    controls.append(hold)
                    trajectory.append(q.copy())

                    current_cut = new_cut

                    status = (
                        "EXTRACTION_NMPC_SUCCESS"
                    )

                    break

    np.savez_compressed(
        OUT/"trajectory.npz",
        q_rad=np.asarray(trajectory),
        u_rad_s=np.asarray(controls),
        time_s=np.arange(
            len(trajectory)
        )*DT
    )

    result = {
        "target":"T1",
        "status":status,
        "steps":len(controls),
        "simulation_time_s":
            len(controls)*DT,
        "final_minimum_clearance_mm":
            float(min(current_cut.values())*1000),
        "remaining_interface_pairs":
            int(sum(
                d<MARGIN-1e-6
                for d in current_cut.values()
            )),
        "mean_solver_ms":
            float(np.mean([
                h["solver_ms"]
                for h in history
            ])) if history else None,
        
        "nmpc_executed":len(history)>0,
        "reference_dense_validated":
            bool(reference_valid),
        "path_constrained":True,
        "optimized_motion_steps":
            len(history),
        "final_joint_velocity_rad_s":
            float(np.max(np.abs(controls[-1])))
            if controls else None,
    
        "physical_contact_validated":False,
        "history":history
    }

    (OUT/"summary.json").write_text(
        json.dumps(result,indent=2)
    )

    print("\n===== EXTRACTION NMPC RESULT =====")

    print(json.dumps({
        k:v for k,v in result.items()
        if k!="history"
    },indent=2))

finally:
    p.disconnect()
