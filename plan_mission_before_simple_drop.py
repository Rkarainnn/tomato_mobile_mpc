import os
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p

from scipy.optimize import least_squares

import nmpc_tcp as m
import nmpc_baseline as baseline

from harvesting.environment_v14 import EnvironmentV14
from harvesting.payload_v13 import PayloadBuilderV13

os.environ["CUT_ALPHA"] = "0.6"

from harvesting.adaptive_cut_v17 import (
    AdaptiveEnvironmentV17,
    AdaptivePayloadV17
)

from harvesting.collision import (
    GeneralCollision,
    capsule_distance
)

from harvesting.collision_v15 import (
    SemanticCollisionV15
)

from harvesting.environment import (
    box_item,
    capsule_item
)


ROOT = Path(
    "results/active_scan_v11/"
    "scan_20261210_154223"
)

PLAN = ROOT/"planning_v17_rgbd"

OUT = ROOT/"mission_rgbd"

OUT.mkdir(parents=True,exist_ok=True)

saved = json.loads(
    (PLAN/"summary.json").read_text()
)

assert all(
    row["status"]=="PICK_AND_EXTRACTION_CANDIDATE"
    for row in saved.values()
)

env14 = EnvironmentV14(ROOT)
builder14 = PayloadBuilderV13(env14)

env17 = AdaptiveEnvironmentV17(ROOT)
builder17 = AdaptivePayloadV17(env17)

tcp,direction,fk,radii,meta = m.load_models()

HOME = np.deg2rad([
    0,-45,90,0,45,0
])

rng = np.random.default_rng(42)

# Known task fixture specification.
# Not inferred plant geometry.

BASKET_CENTER = np.array([
    0.30,0.45
])

BASKET_TOP = 0.28
BASKET_BOTTOM = 0.16
BASKET_SIZE = 0.25
BASKET_WALL = 0.005

HARD_MARGIN = 0.020

# Explicit planning parameters.

RRT_STEP = 0.20
RRT_TIMEOUT = 60.0

p.connect(p.DIRECT)

robot = p.loadURDF(
    str(
        Path.home()
        /"tm5_slam/models/tm5-900_fixed.urdf"
    ),
    useFixedBase=True,
    flags=p.URDF_USE_SELF_COLLISION
)

joints,names,lower,upper,velocity,links = (
    baseline.get_robot_info(robot)
)

picked = []
placed = []

mission = []

# ==========================================
# 1. Environment utilities
# ==========================================

def database(items):

    return SimpleNamespace(
        items=items,
        lower=np.asarray([
            x["lower"] for x in items
        ]),
        upper=np.asarray([
            x["upper"] for x in items
        ])
    )


def basket_geometry():

    x,y = BASKET_CENTER

    h = BASKET_SIZE/2
    w = BASKET_WALL

    boxes = [
        (
            "bottom",
            [x-h,y-h,BASKET_BOTTOM-w],
            [x+h,y+h,BASKET_BOTTOM]
        ),
        (
            "left",
            [x-h,y-h,BASKET_BOTTOM],
            [x-h+w,y+h,BASKET_TOP]
        ),
        (
            "right",
            [x+h-w,y-h,BASKET_BOTTOM],
            [x+h,y+h,BASKET_TOP]
        ),
        (
            "front",
            [x-h,y-h,BASKET_BOTTOM],
            [x+h,y-h+w,BASKET_TOP]
        ),
        (
            "back",
            [x-h,y+h-w,BASKET_BOTTOM],
            [x+h,y+h,BASKET_TOP]
        )
    ]

    items = []

    for name,lo,hi in boxes:

        item = box_item(
            "BASKET_"+name,
            np.asarray(lo),
            np.asarray(hi)
        )

        item["category"] = "hard"

        items.append(item)

    return items


def add_task_geometry(db):

    return database(
        list(db.items)
        +basket_geometry()
        +list(placed)
    )


# ==========================================
# 2. Robot self-collision validation
# ==========================================

reported_self_pairs = set()

def self_valid(q):

    if (
        np.any(q<lower)
        or np.any(q>upper)
    ):
        return False

    for joint,value in zip(joints,q):

        p.resetJointState(
            robot,joint,float(value)
        )

    p.performCollisionDetection()

    for contact in p.getContactPoints(
        robot,robot
    ):

        a = contact[3]
        b = contact[4]

        if abs(a-b)<=1:
            continue

        if contact[8]<0:

            pair = (
                p.getJointInfo(robot,a)[12].decode()
                if a>=0 else "base",
                p.getJointInfo(robot,b)[12].decode()
                if b>=0 else "base"
            )

            if pair not in reported_self_pairs:

                reported_self_pairs.add(pair)

                print(
                    "SELF COLLISION:",
                    pair,
                    "| Distance mm:",
                    round(contact[8]*1000,3),
                    flush=True
                )

            return False

    return True


# ==========================================
# 3. Motion validation and RRT-Connect
# ==========================================


def ellipsoid_signed_distance(xyz,center,axes):

    from scipy.optimize import brentq

    xyz = np.asarray(xyz,float)
    center = np.asarray(center,float)
    axes = np.asarray(axes,float)

    a2 = axes**2
    output = []

    for point in xyz:

        y = point-center

        normalized = np.sum(
            y*y/a2
        )

        if normalized <= 1.0:

            # Interior point: conservative
            # negative distance estimate.

            output.append(
                -axes.min()
                *(1-np.sqrt(normalized))
            )

            continue

        def equation(lam):

            return np.sum(
                a2*y*y/(a2+lam)**2
            )-1.0

        upper = float(
            np.linalg.norm(y)
            *axes.max()
            +a2.max()
        )

        while equation(upper)>0:

            upper *= 2

        lam = brentq(
            equation,0.0,upper,
            xtol=1e-14
        )

        nearest = (
            a2*y/(a2+lam)
        )

        output.append(
            np.linalg.norm(
                y-nearest
            )
        )

    return np.asarray(output)


def make_validator(
    collision,
    target=None,
    builder=None
):

    cache = {}

    def valid(q):

        q = np.asarray(q)

        key = tuple(
            np.round(q,7)
        )

        if key in cache:
            return cache[key]

        bad,cut = collision.evaluate(q)

        # Permit the tool to approach the
        # intended fruit, using its fitted
        # ellipsoid instead of its larger sphere.

        if target is not None:

            pair = "robot_7:"+target["id"]

            if pair in bad:

                A,B = builder.fk(q)

                A = np.asarray(A)
                B = np.asarray(B)

                a = A[:,7]
                b = B[:,7]

                samples = (
                    a[None,:]
                    +np.linspace(0,1,65)[:,None]
                    *(b-a)[None,:]
                )

                c = np.asarray(
                    target["center_m"]
                )

                axes = np.asarray(
                    target["semi_axes_m"]
                )


                distances = ellipsoid_signed_distance(
                    samples,c,axes
                )

                clearance = (
                    distances.min()
                    -float(radii[7])
                    -np.linalg.norm(b-a)/128
                )

                if clearance>=0:

                    bad.pop(pair,None)


        # Task-aware approach clearance.
        # Only the tool may approach the active
        # fruit and its associated attachments.

        if target is not None:

            target_id = target["id"]

            info = builder.env.harvest[
                "targets"
            ][target_id]

            attachment_ids = {
                info["stem_object_id"],
                info["calyx_object_id"]
            }

            for pair,d in list(bad.items()):

                if ":" not in pair:
                    continue

                name,oid = pair.split(":",1)

                if name != "robot_7":
                    continue

                # Target fruit:
                # retain nonpenetration.

                if oid == target_id:

                    if d >= 0.0:
                        bad.pop(pair,None)

                    continue

                # Associated attachment:
                # retain 3 mm clearance.

                for row in builder.env.data[
                    "attachment_objects"
                ]:

                    if row["id"] != oid:
                        continue

                    if (
                        row["object_id"] in attachment_ids
                        and d >= 0.003
                    ):

                        bad.pop(pair,None)

                    break

        result = (
            not bad
            and all(
                x>=HARD_MARGIN-1e-7
                for x in cut.values()
            )
            and self_valid(q)
        )

        cache[key] = result

        return result

    return valid


def edge_valid(a,b,valid,step_deg=0.5):

    n = max(
        1,
        int(np.ceil(
            np.max(np.abs(b-a))
            /np.deg2rad(step_deg)
        ))
    )

    return all(
        valid(a+t*(b-a))
        for t in np.linspace(0,1,n+1)
    )


def rrt_connect(start,goal,valid):

    start = np.asarray(start,float)
    goal = np.asarray(goal,float)

    if not valid(start):

        print("RRT: START_BLOCKED")
        return None

    if not valid(goal):

        print("RRT: GOAL_BLOCKED")
        return None

    if edge_valid(start,goal,valid):

        return np.asarray([
            start,goal
        ])

    begin = time.perf_counter()

    Ta = [(start,-1)]
    Tb = [(goal,-1)]

    swapped = False

    lo = np.maximum(
        lower,
        np.minimum(start,goal)-0.8
    )

    hi = np.minimum(
        upper,
        np.maximum(start,goal)+0.8
    )

    def extend(tree,target):

        nodes = np.asarray([
            row[0] for row in tree
        ])

        i = int(np.argmin(
            np.linalg.norm(
                nodes-target,axis=1
            )
        ))

        q = nodes[i]
        dq = target-q

        distance = np.linalg.norm(dq)

        if distance<1e-9:
            return i,True

        new = q+dq*min(
            1,RRT_STEP/distance
        )

        if not edge_valid(
            q,new,valid
        ):
            return None,False

        tree.append((new,i))

        return (
            len(tree)-1,
            distance<=RRT_STEP
        )

    def trace(tree,i):

        output = []

        while i>=0:

            output.append(tree[i][0])
            i = tree[i][1]

        return output[::-1]

    for iteration in range(3000):

        if (
            time.perf_counter()-begin
            >RRT_TIMEOUT
        ):
            break

        if rng.random()<0.15:

            sample = Tb[0][0]

        elif rng.random()<0.85:

            sample = rng.uniform(lo,hi)

        else:

            sample = rng.uniform(
                lower,upper
            )

        ia,_ = extend(Ta,sample)

        if ia is not None:

            target = Ta[ia][0]

            for _ in range(100):

                ib,reached = extend(
                    Tb,target
                )

                if ib is None:
                    break

                if reached:

                    a = trace(Ta,ia)
                    b = trace(Tb,ib)

                    path = a+b[-2::-1]

                    if swapped:
                        path = path[::-1]

                    path = np.asarray(path)

                    assert np.allclose(
                        path[0],start
                    )

                    assert np.allclose(
                        path[-1],goal
                    )

                    print(
                        "RRT success:",
                        len(path),"waypoints",
                        "| iterations:",iteration+1
                    )

                    return path

        Ta,Tb = Tb,Ta
        swapped = not swapped

    return None


def finalize_path(path,valid):

    path = list(
        np.asarray(path,float)
    )

    # Collision-checked shortcut smoothing.

    for _ in range(50):

        if len(path)<=2:
            break

        i,j = sorted(
            rng.choice(
                len(path),2,
                replace=False
            )
        )

        if j<=i+1:
            continue

        if edge_valid(
            path[i],path[j],valid,
            step_deg=0.25
        ):

            path = (
                path[:i+1]+path[j:]
            )

    # Dense final validation.

    for a,b in zip(
        path[:-1],path[1:]
    ):

        if not edge_valid(
            a,b,valid,
            step_deg=0.25
        ):

            return None

    return np.asarray(path)


# ==========================================
# 4. Find basket placement pose
# ==========================================


def placement_candidates(payload,builder,q_start):

    fruit = next(
        part for part in payload.parts
        if part.name=="fruit"
    )

    local = np.asarray(fruit.a_local)


    # Adaptive basket packing.
    # Independent of target ID and fruit count.

    inner_half = (
        BASKET_SIZE/2-BASKET_WALL
    )

    usable_half = (
        inner_half-fruit.radius-0.002
    )

    if usable_half<=0:

        print("Payload exceeds basket opening")
        return

    occupied = []

    for item in placed:

        if not item["id"].endswith("_fruit"):
            continue

        params = np.asarray(
            item["parameters"],float
        ).reshape(-1)

        center = (
            params[:3]+params[3:6]
        )/2

        radius = float(params[6])

        occupied.append(
            (center,radius)
        )

    # Generate candidates from usable space.

    grid_step = 0.010

    count = max(
        3,
        int(np.ceil(
            2*usable_half/grid_step
        ))+1
    )

    axis_grid = np.linspace(
        -usable_half,
        usable_half,
        count
    )

    candidates = []

    for x in axis_grid:

        for y in axis_grid:

            offset = np.array([x,y])

            xy = BASKET_CENTER+offset

            wall_gap = (
                inner_half
                -np.max(np.abs(offset))
                -fruit.radius
            )

            if occupied:

                fruit_gap = min(
                    np.linalg.norm(xy-c[:2])
                    -fruit.radius-r
                    for c,r in occupied
                )

            else:

                fruit_gap = 1.0

            # Rank by estimated horizontal clearance.
            # Exact 3-D checks remain mandatory.

            score = min(
                fruit_gap-0.020,
                wall_gap
            )

            candidates.append(
                (score,offset,fruit_gap)
            )

    candidates.sort(
        key=lambda row:row[0],
        reverse=True
    )

    offsets = []

    # Keep spatially diverse candidates first.

    for score,offset,gap in candidates:

        if any(
            np.linalg.norm(offset-old)<0.025
            for old in offsets
        ):
            continue

        offsets.append(offset)

    # Remaining grid positions are fallback candidates.

    for score,offset,gap in candidates:

        if any(
            np.linalg.norm(offset-old)<1e-8
            for old in offsets
        ):
            continue

        offsets.append(offset)

    print(
        "Adaptive packing:",
        "| Existing fruits:",len(occupied),
        "| Candidate slots:",len(offsets),
        "| Best horizontal fruit gap mm:",
        round(candidates[0][2]*1000,3)
        if occupied else "empty basket",
        flush=True
    )

    for center,radius in occupied:

        print(
            "Occupied slot:",
            np.round(center,4).tolist(),
            "| Radius mm:",
            round(radius*1000,3)
        )

    directions = [
        np.array([0,0,-1.0]),
        np.array([0.25,0,-1.0]),
        np.array([-0.25,0,-1.0]),
        np.array([0,0.25,-1.0]),
        np.array([0,-0.25,-1.0])
    ]

    seen = []

    for offset in offsets:

        for height in [0.045,0.075,0.105]:

            desired = np.r_[
                BASKET_CENTER+offset,
                BASKET_TOP+fruit.radius+height
            ]

            for axis in directions:

                axis = axis/np.linalg.norm(axis)

                def residual(q):

                    pos = np.asarray(
                        builder.fp(q)
                    ).reshape(3)

                    rot = np.asarray(
                        builder.fr(q)
                    ).reshape(3,3)

                    center = pos+rot@local

                    d = np.asarray(
                        direction(q)
                    ).reshape(3)

                    return np.r_[
                        center-desired,
                        0.12*(d-axis),
                        0.0002*(q-q_start)
                    ]

                seeds = [
                    q_start,HOME,current
                ]

                seeds.extend([
                    np.clip(
                        HOME+rng.uniform(
                            -1.5,1.5,size=6
                        ),
                        lower+1e-6,
                        upper-1e-6
                    )
                    for _ in range(2)
                ])

                for seed in seeds:

                    result = least_squares(
                        residual,
                        np.clip(
                            seed,
                            lower+1e-6,
                            upper-1e-6
                        ),
                        bounds=(lower,upper),
                        max_nfev=120
                    )

                    q = result.x

                    error = residual(q)

                    if np.linalg.norm(error[:3])>0.003:
                        continue

                    if np.linalg.norm(error[3:6])>0.010:
                        continue

                    if any(
                        np.max(np.abs(q-old))
                        <np.deg2rad(1)
                        for old in seen
                    ):
                        continue

                    seen.append(q.copy())

                    yield q


def release_payload(
    payload,builder,q,db
):

    world = payload.world_parts(
        q,builder.fp,builder.fr
    )

    bottom = min(
        min(a[2],b[2])-r
        for name,a,b,r in world
    )

    drop = bottom-BASKET_BOTTOM-0.001

    if drop<=0:
        return None

    inner = (
        BASKET_SIZE/2-BASKET_WALL
    )

    # Verify that the complete payload
    # fits through the basket opening.

    for name,a,b,r in world:

        lo = np.minimum(a,b)-r
        hi = np.maximum(a,b)+r

        if np.any(
            lo[:2]
            <BASKET_CENTER-inner
        ):
            return None

        if np.any(
            hi[:2]
            >BASKET_CENTER+inner
        ):
            return None

    A,B = builder.fk(q)

    A = np.asarray(A)
    B = np.asarray(B)

    robot_parts = []

    for j in range(9):

        item = capsule_item(
            f"RELEASE_ROBOT_{j}",
            "robot",
            A[:,j],
            B[:,j],
            float(radii[j])
        )

        robot_parts.append(item)

    initial_tool = {}

    for name,a,b,r in world:

        initial_tool[name] = (
            capsule_distance(
                a,b,r,robot_parts[7]
            )
        )

    steps = int(
        np.ceil(drop/0.001)
    )

    for dz in np.linspace(
        0,drop,steps+1
    ):

        shift = np.array([0,0,dz])

        for name,a,b,r in world:

            aa = a-shift
            bb = b-shift

            lo = np.minimum(aa,bb)-r
            hi = np.maximum(aa,bb)+r

            gap = np.linalg.norm(
                np.maximum(
                    np.maximum(
                        db.lower-hi,
                        lo-db.upper
                    ),0
                ),
                axis=1
            )

            for i in np.flatnonzero(
                gap<0.021
            ):

                item = db.items[i]

                threshold = (
                    0.0
                    if item["id"].startswith(
                        "BASKET_"
                    )
                    else HARD_MARGIN
                )

                if capsule_distance(
                    aa,bb,r,item
                )<threshold-1e-7:

                    return None

            for j,item in enumerate(
                robot_parts
            ):

                d = capsule_distance(
                    aa,bb,r,item
                )

                required = (
                    min(
                        initial_tool[name],
                        0.003
                    )
                    if j==7
                    else 0.003
                )

                if d<required-1e-7:
                    return None

                if j==7:

                    initial_tool[name] = max(
                        initial_tool[name],
                        min(d,0.003)
                    )

    final = []

    shift = np.array([0,0,drop])

    for name,a,b,r in world:

        item = capsule_item(
            payload.target_id+"_"+name,
            "placed_fruit",
            a-shift,
            b-shift,
            r
        )

        final.append(item)

    return drop,final


# ==========================================
# 6. Continuous mission planning
# ==========================================

current = HOME.copy()

print("\n===== CONTINUOUS HARVEST MISSION =====")

for tid in saved:

    print("\nTarget:",tid,flush=True)

    selected = saved[tid]["selected"]

    alpha = float(
        selected.get(
            "cut_alpha",
            saved[tid].get("cut_alpha",1.0)
        )
    )

    # Preserve each successful model version.

    if alpha<1:

        env = env17
        builder = builder17

        # Earlier complete-stem harvests
        # must not leave artificial stem remnants.

        for old in picked:

            old_alpha = float(
                saved[old]["selected"].get(
                    "cut_alpha",
                    saved[old].get(
                        "cut_alpha",1.0
                    )
                )
            )

            if old_alpha>=1:

                env.remaining_stems.pop(
                    old,None
                )

    else:

        env = env14
        builder = builder14

    with np.load(
        PLAN/f"{tid}_extraction.npz"
    ) as data:

        extraction = data["q_rad"]

    repaired_file = OUT/f"{tid}_repaired_extraction.npz"

    if repaired_file.exists():

        with np.load(repaired_file) as data:

            extraction = data["q_rad"].copy()

        print("REUSE REPAIRED EXTRACTION:",tid)

    q_pick = extraction[0]
    q_exit = extraction[-1]

    payload = builder.build(
        tid,q_pick
    )


    # Resume from completed mission candidates.

    cached = OUT/f"{tid}_mission.npz"
    summary_file = OUT/"summary.json"

    if cached.exists() and summary_file.exists():

        previous_rows = json.loads(
            summary_file.read_text()
        )

        previous = next(
            (
                row for row in previous_rows
                if row["target"]==tid
                and row["status"]==
                "MISSION_PATH_CANDIDATE"
            ),
            None
        )

        if previous is not None:

            with np.load(cached) as data:

                old_approach = data[
                    "approach_q_rad"
                ]

                old_transport = data[
                    "transport_q_rad"
                ]

                drop = float(
                    data["release_drop_m"]
                )

            assert np.allclose(
                old_approach[0],current
            )

            current = old_transport[-1].copy()

            world = payload.world_parts(
                current,
                builder.fp,
                builder.fr
            )

            shift = np.array([
                0,0,drop
            ])

            for name,a,b,r in world:

                placed.append(
                    capsule_item(
                        tid+"_"+name,
                        "placed_fruit",
                        a-shift,
                        b-shift,
                        r
                    )
                )

            picked.append(tid)

            mission.append(previous)

            print(
                "REUSE COMPLETED MISSION:",
                tid
            )

            continue

    # --------------------------------------
    # A. Approach with target still present
    # --------------------------------------

    pre_db = add_task_geometry(
        env.build(picked=picked)
    )

    pre_collision = GeneralCollision(
        pre_db,builder,radii,
        lower,upper,
        payload=None
    )

    pre_valid = make_validator(
        pre_collision,
        target=env.targets[tid],
        builder=builder
    )


    # Automatically repair a blocked grasp pose.

    if not pre_valid(q_pick):

        from harvesting.extraction import ExtractionPlanner
        from harvesting.extraction_lp import LPExtractionPlanner

        original_q = q_pick.copy()

        original_tcp = np.asarray(
            tcp(original_q)
        ).reshape(3)

        original_direction = np.asarray(
            direction(original_q)
        ).reshape(3)

        original_direction /= np.linalg.norm(
            original_direction
        )

        strategy = selected.get(
            "strategy","RIGID"
        )

        repaired = False


        from scipy.spatial.transform import Rotation

        trials = [
            (0,0,offset)
            for offset in [2,4,6,8,10]
        ]

        trials += [
            (yaw,pitch,offset)
            for yaw,pitch in [
                (0,-10),(0,10),
                (-10,0),(10,0),
                (0,-20),(0,20),
                (-20,0),(20,0),
                (-15,-15),(15,-15)
            ]
            for offset in [2,5]
        ]

        target_info = env.targets[tid]

        center = np.asarray(
            target_info["center_m"]
        )

        axes = np.asarray(
            target_info["semi_axes_m"]
        )

        for yaw,pitch,offset_mm in trials:

            rotation = Rotation.from_euler(
                "zy",[yaw,pitch],degrees=True
            )

            trial_direction = rotation.apply(
                original_direction
            )

            surface_radius = 1.0/np.sqrt(
                np.sum(
                    (trial_direction/axes)**2
                )
            )


            desired = (
                center
                -trial_direction*(
                    surface_radius
                    +offset_mm/1000
                )
            )

            def residual(q):

                position = np.asarray(
                    tcp(q)
                ).reshape(3)

                axis = np.asarray(
                    direction(q)
                ).reshape(3)

                return np.r_[
                    position-desired,
                    0.12*(axis-trial_direction),
                    0.0002*(q-original_q)
                ]

            seeds = [
                original_q.copy(),
                current.copy(),
                HOME.copy()
            ]

            # Search alternative shoulder,
            # elbow and wrist configurations.

            for j in [0,1,2,3,4,5]:

                for sign in [-1,1]:

                    seed = original_q.copy()
                    seed[j] += sign*np.pi/2

                    seeds.append(
                        np.clip(
                            seed,
                            lower+1e-6,
                            upper-1e-6
                        )
                    )

            for _ in range(12):

                seeds.append(
                    rng.uniform(
                        lower+1e-6,
                        upper-1e-6
                    )
                )

            trial = None
            seen = []

            for seed in seeds:

                sol = least_squares(
                    residual,
                    np.clip(
                        seed,
                        lower+1e-6,
                        upper-1e-6
                    ),
                    bounds=(lower,upper),
                    max_nfev=150,
                    ftol=1e-9,
                    xtol=1e-9,
                    gtol=1e-9
                )

                candidate = sol.x

                if np.linalg.norm(
                    residual(candidate)[:3]
                )>0.001:
                    continue

                actual_direction = np.asarray(
                    direction(candidate)
                ).reshape(3)

                angle = np.arccos(
                    np.clip(
                        np.dot(
                            actual_direction,
                            trial_direction
                        )
                        /np.linalg.norm(actual_direction),
                        -1,1
                    )
                )

                if angle>np.deg2rad(5):
                    continue

                if any(
                    np.max(np.abs(candidate-q))
                    <np.deg2rad(0.5)
                    for q in seen
                ):
                    continue

                seen.append(candidate.copy())

                if not self_valid(candidate):
                    continue

                print(
                    "SELF-FREE IK FOUND",
                    "| Configuration:",len(seen),
                    flush=True
                )

                if not pre_valid(candidate):
                    continue

                trial = candidate.copy()

                break

            if trial is None:
                print("No valid IK configuration")
                continue

            error = np.linalg.norm(
                residual(trial)[:3]
            )

            if error>0.001:
                continue

            print(
                "Grasp repair:",
                tid,
                "| Offset mm:",offset_mm,
                "| IK error mm:",
                round(error*1000,3),
                flush=True
            )

            if not pre_valid(trial):

                bad,cut = pre_collision.evaluate(trial)

                print(
                    "Approach rejected:",
                    "yaw",yaw,
                    "pitch",pitch,
                    "offset",offset_mm,
                    "self_valid",self_valid(trial)
                )

                print(
                    "Blockers:",
                    [
                        (k,round(v*1000,3))
                        for k,v in sorted(
                            bad.items(),
                            key=lambda x:x[1]
                        )[:5]
                    ],
                    flush=True
                )

                continue

            trial_payload = builder.build(
                tid,trial
            )

            trial_db = add_task_geometry(
                env.build(
                    picked=picked+[tid],
                    active_cut=tid
                )
            )

            if strategy=="RIGID":

                trial_collision = GeneralCollision(
                    trial_db,builder,radii,
                    lower,upper,
                    payload=trial_payload
                )

            else:

                trial_collision = SemanticCollisionV15(
                    trial_db,builder,radii,
                    lower,upper,
                    payload=trial_payload,
                    initial_q=trial,
                    strategy=strategy
                )

            bad,cut = trial_collision.evaluate(
                trial
            )

            if bad:

                print(
                    "Payload rejected:",
                    [
                        (k,round(v*1000,3))
                        for k,v in sorted(
                            bad.items(),
                            key=lambda x:x[1]
                        )[:5]
                    ],
                    flush=True
                )

                continue

            if strategy=="RIGID":

                planner = ExtractionPlanner(
                    trial_collision
                )

            else:

                planner = LPExtractionPlanner(
                    trial_collision,
                    lower,upper
                )

            path,report = planner.plan(trial)

            print(
                "Repair extraction:",report,
                flush=True
            )

            if report["status"]!=(
                "EXTRACTION_CANDIDATE"
            ):
                continue

            if not all(
                self_valid(q) for q in path
            ):
                continue

            q_pick = trial.copy()
            q_exit = path[-1].copy()

            payload = trial_payload
            extraction = np.asarray(path)

            np.savez_compressed(
                OUT/f"{tid}_repaired_extraction.npz",
                q_rad=extraction,
                offset_mm=offset_mm
            )

            repaired = True

            print(
                "GRASP REPAIR PASS:",
                tid,
                "| Offset mm:",offset_mm,
                flush=True
            )

            break

        if not repaired:

            print(
                "GRASP REPAIR BLOCKED:",
                tid,
                flush=True
            )

            break

    approach = rrt_connect(
        current,q_pick,pre_valid
    )

    if approach is not None:

        approach = finalize_path(
            approach,pre_valid
        )

    if approach is None:

        bad,_ = pre_collision.evaluate(
            q_pick
        )

        print(
            "Approach blocked:",
            sorted(
                bad.items(),
                key=lambda x:x[1]
            )[:10]
        )

        break

    print(
        "APPROACH PASS",
        len(approach),
        "waypoints"
    )

    # --------------------------------------
    # B. Revalidate extraction
    # --------------------------------------

    post_db = add_task_geometry(
        env.build(
            picked=picked+[tid],
            active_cut=tid
        )
    )

    strategy = selected.get(
        "strategy","RIGID"
    )

    if strategy=="RIGID":

        extraction_collision = (
            GeneralCollision(
                post_db,builder,radii,
                lower,upper,
                payload=payload
            )
        )

    else:

        extraction_collision = (
            SemanticCollisionV15(
                post_db,builder,radii,
                lower,upper,
                payload=payload,
                initial_q=q_pick,
                strategy=strategy
            )
        )

    bad,initial = (
        extraction_collision.evaluate(
            q_pick
        )
    )

    extraction_ok = (
        not bad
        and self_valid(q_pick)
    )

    previous = initial.copy()

    flexible = getattr(
        extraction_collision,
        "escape_pairs",{}
    )

    for qa,qb in zip(
        extraction[:-1],
        extraction[1:]
    ):

        n = max(
            4,
            int(np.ceil(
                np.max(np.abs(qb-qa))
                /np.deg2rad(0.1)
            ))
        )

        for t in np.linspace(
            0,1,n+1
        )[1:]:

            q = qa+t*(qb-qa)

            bad,values = (
                extraction_collision.evaluate(q)
            )

            if bad or not self_valid(q):

                extraction_ok = False
                break

            for key,d in values.items():

                if key in flexible:

                    floor = flexible[key][
                        "minimum_clearance"
                    ]

                else:

                    floor = min(
                        previous[key],
                        HARD_MARGIN
                    )

                if d<floor-1e-7:

                    extraction_ok = False
                    break

            previous = values

            if not extraction_ok:
                break

        if not extraction_ok:
            break

    if any(
        d<HARD_MARGIN-1e-7
        for d in previous.values()
    ):

        extraction_ok = False

    if not extraction_ok:

        print("EXTRACTION REVALIDATION FAILED")
        break

    print("EXTRACTION PASS")

    # --------------------------------------
    # C. Transport with attached payload
    # --------------------------------------

    transport_db = add_task_geometry(
        env.build(
            picked=picked+[tid]
        )
    )

    transport_collision = (
        GeneralCollision(
            transport_db,builder,radii,
            lower,upper,
            payload=payload
        )
    )

    transport_valid = make_validator(
        transport_collision
    )

    transport = None
    release = None

    if not transport_valid(q_exit):

        bad,cut = transport_collision.evaluate(q_exit)

        print(
            "TRANSPORT START BLOCKED:",
            sorted(
                bad.items(),
                key=lambda x:x[1]
            )[:10]
        )

        print("Self valid:",self_valid(q_exit))
        print("Cut constraints:",cut)

        break

    statistics = {
        "placement_pose":0,
        "collision_rejected":0,
        "release_rejected":0,
        "rrt_rejected":0
    }

    for q_place in placement_candidates(
        payload,builder,q_exit
    ):

        statistics["placement_pose"] += 1

        if not transport_valid(q_place):

            statistics["collision_rejected"] += 1

            if statistics["collision_rejected"] <= 3:

                bad,_ = transport_collision.evaluate(q_place)

                print(
                    "Placement collision:",
                    sorted(
                        bad.items(),
                        key=lambda x:x[1]
                    )[:5]
                )

            continue

        proposed_release = release_payload(
            payload,builder,
            q_place,transport_db
        )

        if proposed_release is None:

            statistics["release_rejected"] += 1

            if statistics["release_rejected"] <= 3:

                print("Basket release rejected")

            continue

        print("PLACEMENT AND RELEASE POSE PASS")

        path = rrt_connect(
            q_exit,q_place,
            transport_valid
        )

        if path is None:

            statistics["rrt_rejected"] += 1

            continue

        path = finalize_path(
            path,transport_valid
        )

        if path is None:
            continue

        transport = path
        release = proposed_release

        break

    if transport is None:

        print("TRANSPORT OR RELEASE BLOCKED")
        print("Statistics:",statistics)
        break

    drop,new_objects = release

    print(
        "TRANSPORT PASS",
        len(transport),
        "waypoints"
    )

    print(
        "VIRTUAL RELEASE PASS",
        round(drop*1000,3),
        "mm"
    )

    # --------------------------------------
    # D. Save continuous mission state
    # --------------------------------------

    np.savez_compressed(
        OUT/f"{tid}_mission.npz",
        approach_q_rad=approach,
        extraction_q_rad=extraction,
        transport_q_rad=transport,
        release_drop_m=drop
    )

    current = transport[-1].copy()

    picked.append(tid)
    placed.extend(new_objects)

    row = {
        "target":tid,
        "status":"MISSION_PATH_CANDIDATE",
        "cut_alpha":alpha,
        "strategy":strategy,
        "approach_waypoints":len(approach),
        "extraction_waypoints":len(extraction),
        "transport_waypoints":len(transport),
        "release_drop_mm":drop*1000,
        "nmpc_executed":False
    }

    mission.append(row)

    (OUT/"summary.json").write_text(
        json.dumps(mission,indent=2)
    )

    print("TARGET PATH COMPLETE:",tid)


# ==========================================
# 7. Return home
# ==========================================

if len(picked)==len(saved):

    db = add_task_geometry(
        env17.build(picked=picked)
    )

    collision = GeneralCollision(
        db,builder17,radii,
        lower,upper,
        payload=None
    )

    valid = make_validator(collision)

    path = rrt_connect(
        current,HOME,valid
    )

    if path is not None:

        path = finalize_path(
            path,valid
        )

    if path is not None:

        np.savez_compressed(
            OUT/"return_home.npz",
            q_rad=path
        )

        print("RETURN HOME PASS")

    else:

        print("RETURN HOME BLOCKED")


print("\n===== MISSION PLANNING RESULT =====")

for row in mission:

    print(
        row["target"],
        row["status"]
    )

print(
    "Completed mission candidates:",
    len(mission),"/",len(saved)
)

print("NMPC executed: False")

print("Output:",OUT)

p.disconnect()
