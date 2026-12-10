import json
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pybullet as p

from scipy.optimize import least_squares

import nmpc_tcp as m
import nmpc_baseline as baseline

from harvesting.adaptive_cut_v17 import AdaptiveEnvironmentV17 as EnvironmentV13
from harvesting.adaptive_cut_v17 import AdaptivePayloadV17 as PayloadBuilderV13
from harvesting.collision import GeneralCollision
from harvesting.collision_v15 import SemanticCollisionV15 as SemanticCollision
from harvesting.extraction_lp import LPExtractionPlanner


ROOT = Path(
    "results/active_scan_v11/"
    "scan_20261210_154223"
)

OUT = ROOT/"planning_v17_rgbd"

OUT.mkdir(parents=True,exist_ok=True)

env = EnvironmentV13(ROOT)
builder = PayloadBuilderV13(env)

tcp,direction,fk,radii,meta = m.load_models()

HOME = np.deg2rad([
    0,-45,90,0,45,0
])

# Robot model is known.
# Environment geometry is not imported.

p.connect(p.DIRECT)

try:

    robot = p.loadURDF(
        str(
            Path.home()
            /"tm5_slam/models/tm5-900_fixed.urdf"
        ),
        useFixedBase=True
    )

    joints,names,lower,upper,vel,links = (
        baseline.get_robot_info(robot)
    )

finally:

    p.disconnect()


rng = np.random.default_rng(42)

results = json.loads(
    (OUT/"summary.json").read_text()
)

def tcp_position(q):

    return np.asarray(
        tcp(q)
    ).reshape(3)


def tcp_direction(q):

    return np.asarray(
        direction(q)
    ).reshape(3)


def approach_direction(yaw,elevation):

    y = np.deg2rad(yaw)
    e = np.deg2rad(elevation)

    return np.array([
        np.cos(e)*np.cos(y),
        np.cos(e)*np.sin(y),
        np.sin(e)
    ])


print("\n===== V13 AUTONOMOUS HARVEST SEARCH =====")

for tid,target in env.targets.items():

    if tid in results:

        if results[tid]["status"] == (
            "PICK_AND_EXTRACTION_CANDIDATE"
        ):

            print(
                "Reuse completed candidate:",
                tid
            )

            continue


    start = time.perf_counter()

    print("\nTarget:",tid)

    harvest = env.harvest["targets"][tid]

    if harvest["status"]!="INTERFACE_CANDIDATE":

        results[tid] = {
            "status":"INTERFACE_UNRESOLVED"
        }

        continue

    center = np.asarray(target["center_m"])

    axes = np.asarray(
        target["semi_axes_m"]
    )

    db = env.build(
        picked=[tid],
        active_cut=tid
    )

    candidates = []
    evaluated_q = []
    payload_blocked = False
    early_selected = None

    rejected = Counter()

    best_blocked = None

    seeds = [
        np.clip(HOME,lower,upper)
    ]

    for _ in range(5):

        seeds.append(
            np.clip(
                HOME+rng.uniform(
                    -1,1,size=6
                ),
                lower+1e-6,
                upper-1e-6
            )
        )


    previous = results.get(tid,{})
    old = previous.get("best_blocked")

    if old is not None:

        q_old = np.asarray(
            old["q_rad"],float
        )

        seeds.insert(
            0,
            np.clip(
                q_old,
                lower+1e-6,
                upper-1e-6
            )
        )

        for _ in range(4):

            seeds.append(
                np.clip(
                    q_old+rng.uniform(
                        -0.6,0.6,size=6
                    ),
                    lower+1e-6,
                    upper-1e-6
                )
            )

    for _ in range(3):

        seeds.append(
            rng.uniform(
                lower+1e-6,
                upper-1e-6
            )
        )

    for yaw in [
        0,-65,65,-75,75,-45,45,-30,30,-90,90
    ]:

        for elevation in [
            40,25,55,10,0,-20,-40
        ]:

            d = approach_direction(
                yaw,elevation
            )

            # Directional ellipsoid radius.

            rr = 1.0/np.sqrt(
                np.sum((d/axes)**2)
            )

            goal = center-(rr+0.002)*d

            def residual(q):

                pe = (
                    tcp_position(q)-goal
                )

                de = (
                    tcp_direction(q)-d
                )

                return np.r_[
                    pe,
                    0.12*de,
                    0.0002*(q-HOME)
                ]

            for seed in seeds:

                sol = least_squares(
                    residual,
                    seed,
                    bounds=(lower,upper),
                    max_nfev=150,
                    ftol=1e-7,
                    xtol=1e-7,
                    gtol=1e-7
                )

                q = sol.x

                if any(
                    np.max(np.abs(q-old))
                    <np.deg2rad(0.5)
                    for old in evaluated_q
                ):
                    continue

                evaluated_q.append(q.copy())


                pe = np.linalg.norm(
                    tcp_position(q)-goal
                )

                angle = np.degrees(
                    np.arccos(
                        np.clip(
                            tcp_direction(q)@d,
                            -1,1
                        )
                    )
                )

                if pe>0.003 or angle>5:

                    rejected["ik"] += 1
                    continue

                payload = builder.build(
                    tid,q
                )

                collision = GeneralCollision(
                    db,builder,radii,
                    lower,upper,
                    payload=payload
                )


                strategy = "RIGID"

                bad,cut = collision.evaluate(q)

                if bad:

                    for mode in [
                        "FLEXIBLE",
                        "HYBRID"
                    ]:

                        trial = SemanticCollision(
                            db,builder,radii,
                            lower,upper,
                            payload=payload,
                            initial_q=q,
                            strategy=mode
                        )

                        trial_bad,trial_cut = (
                            trial.evaluate(q)
                        )

                        if len(trial_bad)<len(bad):

                            collision = trial
                            bad = trial_bad
                            cut = trial_cut
                            strategy = mode

                        if not bad:
                            break



                row = {
                    "q_rad":q.tolist(),
                    "cut_alpha":0.6,
                    "strategy":strategy,
                    "yaw_deg":yaw,
                    "elevation_deg":elevation,
                    "tcp_error_mm":float(pe*1000),
                    "angle_error_deg":float(angle),
                    "initial_violations":len(bad),
                    "blockers":{
                        k:float(v*1000)
                        for k,v in bad.items()
                    }
                }


                # Payload/environment collision
                # at the grasp pose is invariant
                # to flange IK configuration.

                payload_names = {
                    part.name
                    for part in payload.parts
                }

                environment_ids = {
                    item["id"]
                    for item in db.items
                }

                invariant = {}

                for pair,value in bad.items():

                    if ":" not in pair:
                        continue

                    name,oid = pair.split(":",1)

                    if (
                        name in payload_names
                        and oid in environment_ids
                    ):

                        invariant[pair] = value

                if invariant:

                    payload_blocked = True

                    best_blocked = row

                    print(
                        "Invariant payload blockers:",
                        len(invariant)
                    )

                    for pair,value in sorted(
                        invariant.items(),
                        key=lambda x:x[1]
                    )[:10]:

                        print(
                            pair,
                            round(value*1000,3),
                            "mm"
                        )

                    break

                if bad:

                    rejected["collision"] += 1

                    if (
                        best_blocked is None
                        or len(bad)<
                        best_blocked["initial_violations"]
                    ):

                        best_blocked = row

                    continue

                candidates.append(row)

                # Attempt extraction immediately
                # after a feasible pick candidate.

                if len(candidates) <= 8:

                    print(
                        "Trying extraction:",
                        tid,yaw,elevation
                    )

                    planner = LPExtractionPlanner(collision, lower, upper)

                    path,report = planner.plan(q)
                    print("Extraction report:", report, flush=True)

                    if report["status"] == "EXTRACTION_CANDIDATE":

                        early_selected = {
                            **row,
                            "extraction":report
                        }

                        np.savez_compressed(
                            OUT/f"{tid}_extraction.npz",
                            q_rad=path
                        )

                        print(
                            "Extraction candidate found"
                        )

                        break


                print(
                    "Feasible candidate:",
                    yaw,elevation,
                    "| Error mm:",
                    round(pe*1000,3)
                )

            if early_selected is not None or payload_blocked:
                break

        if early_selected is not None or payload_blocked:
            break

    candidates.sort(
        key=lambda row:
            np.linalg.norm(
                np.asarray(row["q_rad"])
                -HOME
            )
    )

    selected = early_selected

    for candidate in (
        candidates[8:12]
        if selected is None else []
    ):

        q = np.asarray(
            candidate["q_rad"]
        )

        payload = builder.build(
            tid,q
        )

        collision = GeneralCollision(
            db,builder,radii,
            lower,upper,
            payload=payload
        )


        if candidate.get("strategy","RIGID")!="RIGID":

            collision = SemanticCollision(
                db,builder,radii,
                lower,upper,
                payload=payload,
                initial_q=q,
                strategy=candidate["strategy"]
            )

        planner = LPExtractionPlanner(collision, lower, upper)

        path,report = planner.plan(q)
        print("Extraction report:", report, flush=True)

        if report["status"]!="EXTRACTION_CANDIDATE":
            continue

        selected = {
            **candidate,
            "extraction":report
        }

        np.savez_compressed(
            OUT/f"{tid}_extraction.npz",
            q_rad=path
        )

        break

    result = {
        "status":(
            "PICK_AND_EXTRACTION_CANDIDATE"
            if selected is not None
            else "BLOCKED"
        ),
        "feasible_pick_candidates":
            len(candidates),
        "selected":selected,
        "best_blocked":best_blocked,
        "rejected":dict(rejected),
        "runtime_s":
            time.perf_counter()-start,
        "ground_truth_environment_used":False,
        "joint_limits_validated":True,
        "approach_path_validated":False,
        "urdf_motion_collision_validated":False,
        "nmpc_executed":False
    }

    results[tid] = result

    (OUT/"summary.json").write_text(
        json.dumps(results,indent=2)
    )

    print(
        "\nStatus:",result["status"]
    )

    print(
        "Feasible candidates:",
        len(candidates)
    )

    if selected is None and best_blocked:

        print(
            "Minimum violations:",
            best_blocked["initial_violations"]
        )

        for pair,value in sorted(
            best_blocked["blockers"].items(),
            key=lambda x:x[1]
        )[:10]:

            print(
                pair,
                round(value,3),"mm"
            )

print("\n===== V17 HARVEST PLANNING RESULT =====")

for tid,row in results.items():

    print(
        tid,
        "|",row["status"],
        "| Candidates:",
        row.get("feasible_pick_candidates",0)
    )

print("Output:",OUT)
