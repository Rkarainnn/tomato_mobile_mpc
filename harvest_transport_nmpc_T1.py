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
OUT = R/"harvest_transport_nmpc/T1"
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


    # =============================================
    # TRANSPORT SHORTCUT AND NMPC
    # =============================================

    DT = 0.1
    N = 5

    VMAX = np.minimum(
        np.abs(np.asarray(vel)).reshape(6),
        0.35
    )

    AMAX = 0.70

    SUBSTEPS = 4

    TOL = 1e-6

    import casadi as ca

    def joint_length(path):

        return float(
            np.linalg.norm(
                np.diff(path,axis=0),
                axis=1
            ).sum()
        )

    def tcp_length(path):

        xyz = np.asarray([
            np.asarray(tcp(q)).reshape(3)
            for q in path
        ])

        return float(
            np.linalg.norm(
                np.diff(xyz,axis=0),
                axis=1
            ).sum()
        )

    raw_dir = R/"harvest_transport_rrt/T1"

    raw_result = json.loads(
        (raw_dir/"summary.json").read_text()
    )

    assert (
        raw_result["status"]
        == "TRANSPORT_PATH_SUCCESS"
    )

    with np.load(
        raw_dir/"path.npz"
    ) as data:

        raw = data["q_rad"].copy()

    assert np.allclose(raw[0],q_start)
    assert np.allclose(raw[-1],q_goal)

    assert state_valid(raw[0])
    assert state_valid(raw[-1])

    # =============================================
    # 1. SHORTCUT PATH SMOOTHING
    # =============================================

    print("\n===== TRANSPORT SHORTCUT =====")

    smooth = [raw[0].copy()]

    i = 0

    while i<len(raw)-1:

        selected = None

        for j in range(
            len(raw)-1,i,-1
        ):

            if edge_valid(
                raw[i],raw[j],FINAL_STEP
            ):

                selected = j
                break

        if selected is None:

            raise RuntimeError(
                "Original path validation failed"
            )

        smooth.append(
            raw[selected].copy()
        )

        i = selected

    smooth = np.asarray(smooth)

    for i in range(1,len(smooth)):

        assert edge_valid(
            smooth[i-1],
            smooth[i],
            FINAL_STEP
        )

    raw_length = joint_length(raw)
    smooth_length = joint_length(smooth)

    print("Raw waypoints:",len(raw))
    print("Smooth waypoints:",len(smooth))

    print(
        "Raw joint length:",
        round(raw_length,6),"rad"
    )

    print(
        "Smooth joint length:",
        round(smooth_length,6),"rad"
    )

    print(
        "Reduction:",
        round(
            100*(1-smooth_length/raw_length),2
        ),"%"
    )

    np.savez_compressed(
        OUT/"smoothed_path.npz",
        q_rad=smooth
    )

    # =============================================
    # 2. QUINTIC TIME PARAMETERIZATION
    # =============================================

    def quintic(x):

        x = np.clip(x,0,1)

        return (
            10*x**3
            -15*x**4
            +6*x**5
        )

    durations = []

    qref = [smooth[0].copy()]

    for i in range(1,len(smooth)):

        delta = smooth[i]-smooth[i-1]

        T = max(
            DT,
            float(
                np.max(
                    1.875*np.abs(delta)/VMAX
                )
            ),
            float(
                np.sqrt(
                    5.773503
                    *np.max(np.abs(delta))
                    /AMAX
                )
            )
        )

        T = np.ceil(T/DT)*DT

        durations.append(float(T))

        steps = int(round(T/DT))

        for k in range(1,steps+1):

            s = quintic(k/steps)

            qref.append(
                smooth[i-1]+s*delta
            )

    qref = np.asarray(qref)

    np.savez_compressed(
        OUT/"nominal_reference.npz",
        q_rad=qref,
        time_s=np.arange(len(qref))*DT
    )

    print("\n===== TIME PARAMETERIZATION =====")

    print("Reference samples:",len(qref))

    print(
        "Nominal duration:",
        round(sum(durations),3),"s"
    )

    # =============================================
    # 3. LOCAL OBSTACLE PAIR SELECTION
    # =============================================

    def select_segment_pairs(qa,qb):

        pairs = set()

        for s in np.linspace(0,1,17):

            q = qa+s*(qb-qa)

            parts = get_parts(q)

            for j,(name,a,b,r) in enumerate(parts):

                lo = np.minimum(a,b)-r
                hi = np.maximum(a,b)+r

                broad = np.linalg.norm(
                    np.maximum(
                        np.maximum(
                            LO-hi,lo-HI
                        ),0
                    ),
                    axis=1
                )

                for k in np.flatnonzero(
                    broad<0.040
                ):

                    pairs.add((j,int(k)))

        return sorted(pairs)

    # =============================================
    # 4. REUSABLE SEGMENT NMPC
    # =============================================

    def build_segment_solver(
        qa,qb,pairs,segment
    ):

        delta = qb-qa

        moving = np.abs(delta)>1e-10

        assert moving.any()

        vmax = float(np.min(
            VMAX[moving]
            /np.abs(delta[moving])
        ))

        amax = float(np.min(
            AMAX/np.abs(delta[moving])
        ))

        # Nonlinear collision function
        # parameterized by path progress.

        z = ca.MX.sym("z")

        qsym = (
            ca.DM(qa)+ca.DM(delta)*z
        )

        parts = symbolic_parts(qsym)

        expressions = []

        for j,k in pairs:

            name,a,b,r = parts[j]

            expressions.append(
                symbolic_distance(
                    a,b,r,items[k]
                )
            )

        D = None

        if expressions:

            D = ca.Function(
                "transport_distance_"+str(segment),
                [z],
                [ca.vertcat(*expressions)]
            )

        opti = ca.Opti()

        S0 = opti.parameter()
        V0 = opti.parameter()

        REF = opti.parameter(N)

        V = opti.variable(N)

        opti.subject_to(
            opti.bounded(0,V,vmax)
        )

        S = [S0]

        cost = 0

        for k in range(N):

            old_v = (
                V0 if k==0
                else V[k-1]
            )

            opti.subject_to(
                opti.bounded(
                    -amax*DT,
                    V[k]-old_v,
                    amax*DT
                )
            )

            s_next = S[-1]+DT*V[k]

            opti.subject_to(
                opti.bounded(0,s_next,1)
            )

            for f in np.linspace(
                0,1,SUBSTEPS+1
            )[1:]:

                zs = (
                    S[-1]
                    +float(f)*(s_next-S[-1])
                )

                if D is not None:

                    opti.subject_to(
                        D(zs)>=MARGIN-1e-7
                    )

            u = ca.DM(delta)*V[k]

            du = (
                ca.DM(delta)
                *(V[k]-old_v)
            )

            cost += (
                40*(s_next-REF[k])**2
                +0.05*ca.sumsqr(u)
                +0.5*ca.sumsqr(du)
            )

            S.append(s_next)

        # Keep a stopping option within the horizon.

        opti.subject_to(V[N-1]==0)

        cost += (
            100*(S[-1]-REF[N-1])**2
            -0.1*S[-1]
        )

        opti.minimize(cost)

        opti.solver(
            "ipopt",
            {"print_time":False},
            {
                "print_level":0,
                "max_iter":100,
                "tol":1e-7,
                "acceptable_tol":1e-5,
                "acceptable_constr_viol_tol":1e-7,
                "hessian_approximation":
                    "limited-memory"
            }
        )

        return (
            opti,S0,V0,REF,V,
            vmax,amax
        )

    # =============================================
    # 5. CLOSED-LOOP TRANSPORT SIMULATION
    # =============================================

    q = q_start.copy()

    previous_u = np.zeros(6)

    trajectory = [q.copy()]
    controls = []

    history = []
    build_times = []

    status = "TRANSPORT_NMPC_SUCCESS"

    failure = None

    completed_segments = 0

    print("\n===== TRANSPORT NMPC =====")

    for i in range(1,len(smooth)):

        qa = q.copy()
        qb = smooth[i].copy()

        delta = qb-qa

        pairs = select_segment_pairs(qa,qb)

        t0 = time.perf_counter()

        solver = build_segment_solver(
            qa,qb,pairs,i
        )

        build_ms = (
            time.perf_counter()-t0
        )*1000

        build_times.append(build_ms)

        (
            opti,S0,V0,REF,V,
            vmax,amax
        ) = solver

        print(
            "\nSegment",i,
            "/",len(smooth)-1,
            "| Pairs:",len(pairs),
            "| Build:",round(build_ms,1),"ms",
            flush=True
        )

        s = 0.0
        v = 0.0

        guess = np.zeros(N)

        T = durations[i-1]

        segment_success = False

        max_steps = (
            int(np.ceil(T/DT))*4+100
        )

        for k in range(max_steps):

            refs = quintic(
                (k+np.arange(1,N+1))
                *DT/T
            )

            opti.set_value(S0,s)
            opti.set_value(V0,v)
            opti.set_value(REF,refs)

            opti.set_initial(V,guess)

            t0 = time.perf_counter()

            try:

                sol = opti.solve()

                plan = np.asarray(
                    sol.value(V)
                ).reshape(N)

            except RuntimeError as exc:

                status = "SOLVER_FAILED"
                failure = str(exc)[-1000:]

                break

            solve_ms = (
                time.perf_counter()-t0
            )*1000

            v_next = float(plan[0])

            s_next = s+DT*v_next

            u = delta*v_next

            q_next = q+DT*u

            accel = (
                u-previous_u
            )/DT

            if (
                not np.isfinite(u).all()
                or v_next < -1e-8
                or s_next > 1+1e-8
                or np.any(
                    np.abs(u)>VMAX+1e-7
                )
                or np.any(
                    np.abs(accel)>AMAX+1e-6
                )
            ):

                status = "CONTROL_LIMIT_FAILED"
                break

            # Independent full collision check.
            # Includes payload, robot and basket.

            t0 = time.perf_counter()

            valid = edge_valid(
                q,q_next,FINAL_STEP
            )

            validation_ms = (
                time.perf_counter()-t0
            )*1000

            if not valid:

                status = "VALIDATION_FAILED"

                failure = {
                    "segment":i,
                    "step":k+1
                }

                break

            q = q_next
            s = s_next
            v = v_next

            previous_u = u.copy()

            trajectory.append(q.copy())
            controls.append(u.copy())

            history.append({
                "step":len(controls),
                "segment":i,
                "progress":float(s),
                "solver_ms":solve_ms,
                "validation_ms":validation_ms,
                "selected_pairs":len(pairs),
                "max_velocity_rad_s":
                    float(np.max(np.abs(u))),
                "max_acceleration_rad_s2":
                    float(np.max(np.abs(accel)))
            })

            guess = np.r_[plan[1:],0]

            if (
                len(controls)%10==0
                or s>=1-1e-7
            ):

                print(
                    "Step:",len(controls),
                    "| Progress:",
                    round(100*s,3),"%",
                    "| Solver:",
                    round(solve_ms,1),"ms",
                    flush=True
                )

            if (
                s>=1-1e-7
                and np.max(
                    np.abs(q-qb)
                )<1e-7
            ):

                # Verified stationary hold between
                # segments; no resetting joint state.

                hold = np.zeros(6)

                if np.any(
                    np.abs(previous_u)/DT
                    >AMAX+1e-6
                ):

                    status = "STOP_LIMIT_FAILED"
                    break

                if not state_valid(q):

                    status = "FINAL_HOLD_FAILED"
                    break

                controls.append(hold)

                trajectory.append(q.copy())

                previous_u = hold

                segment_success = True

                completed_segments += 1

                print(
                    "Segment",i,"COMPLETE"
                )

                break

        if not segment_success:

            if status=="TRANSPORT_NMPC_SUCCESS":

                status = "MAX_STEPS_REACHED"

            break

    # =============================================
    # 6. FINAL VALIDATION AND RESULTS
    # =============================================

    trajectory = np.asarray(trajectory)

    controls = np.asarray(
        controls
    ).reshape(-1,6)

    goal_joint_error = float(
        np.max(np.abs(q-q_goal))
    )

    goal_tcp_error = float(
        np.linalg.norm(
            np.asarray(tcp(q)).reshape(3)
            -np.asarray(tcp(q_goal)).reshape(3)
        )
    )

    final_bad = transport_violations(q)

    final_velocity = float(
        np.max(np.abs(previous_u))
    )

    if status=="TRANSPORT_NMPC_SUCCESS":

        if (
            completed_segments!=len(smooth)-1
            or goal_joint_error>1e-6
            or final_bad
            or final_velocity>0.01
        ):

            status = "FINAL_GOAL_FAILED"

    np.savez_compressed(
        OUT/"trajectory.npz",
        q_rad=trajectory,
        u_rad_s=controls,
        time_s=np.arange(
            len(trajectory)
        )*DT
    )

    result = {
        "target":"T1",
        "status":status,
        "raw_waypoints":len(raw),
        "smooth_waypoints":len(smooth),
        "raw_joint_length_rad":raw_length,
        "smooth_joint_length_rad":smooth_length,
        "executed_joint_length_rad":
            joint_length(trajectory),
        "executed_tcp_length_m":
            tcp_length(trajectory),
        "nominal_duration_s":
            float(sum(durations)),
        "simulation_time_s":
            len(controls)*DT,
        "optimized_motion_steps":len(history),
        "completed_segments":
            completed_segments,
        "total_segments":len(smooth)-1,
        "goal_joint_error_rad":
            goal_joint_error,
        "goal_tcp_error_mm":
            goal_tcp_error*1000,
        "final_velocity_rad_s":
            final_velocity,
        "final_violations":len(final_bad),
        "mean_solver_ms":float(np.mean([
            h["solver_ms"] for h in history
        ])) if history else None,
        "mean_validation_ms":float(np.mean([
            h["validation_ms"] for h in history
        ])) if history else None,
        "mean_segment_build_ms":
            float(np.mean(build_times))
            if build_times else None,
        "nmpc_executed":bool(history),
        "path_constrained":True,
        "physical_contact_validated":False,
        "fruit_released":False,
        "failure":failure
    }

    (OUT/"summary.json").write_text(
        json.dumps(result,indent=2)
    )

    (OUT/"history.json").write_text(
        json.dumps(history,indent=2)
    )

    print("\n===== TRANSPORT NMPC RESULT =====")

    print(json.dumps(result,indent=2))

finally:
    p.disconnect()
