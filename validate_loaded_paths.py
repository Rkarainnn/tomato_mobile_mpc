import json
from pathlib import Path
from collections import Counter

import numpy as np
import pybullet as p

import nmpc_tcp_v4_fast as m
import nmpc_baseline as baseline
import tm5_greenhouse_scene as scene
import virtual_tool as vt

import local_geometry_refinement as local
import collision_driven_refinement as refined

from harvest_basket import HarvestBasket
from harvest_payload import HarvestPayload

ROOT = Path("results")

SOURCES = {
    "T1": ROOT/"nmpc_tcp_complete/T1",
    "T2": ROOT/"nmpc_tracking_v2/T2/RIGID_SOFT",
    "T3": ROOT/"collision_refined_nmpc_tracking_comparison/T3/RIGID_SOFT",
    "T4": ROOT/"collision_refined_nmpc_tracking_comparison/T4/RIGID_SOFT"
}

payload_data = json.loads(
    (ROOT/"harvest_payload/validation.json").read_text()
)

basket_data = json.loads(
    (ROOT/"harvest_basket/basket.json").read_text()
)["selected"]

q_place = np.asarray(basket_data["q_rad"])

tcp,direction,fk,radii,meta = m.load_models()

functions = m.create_pair_functions(fk,radii)

MARGIN = 0.020
SELF_MARGIN = 0.003
STEP = np.deg2rad(0.5)


def sample_path(path):

    path = np.asarray(path)

    samples = [path[0]]

    for a,b in zip(path[:-1],path[1:]):

        n = max(1,int(np.ceil(
            np.max(np.abs(b-a))/STEP
        )))

        for t in np.linspace(0,1,n+1)[1:]:
            samples.append(a+t*(b-a))

    return np.asarray(samples)


def sphere_distance(center,radius,item):

    v = np.asarray(
        item["parameters"]
    ).reshape(-1)

    if item["kind"] == "box":

        delta = np.maximum(
            np.abs(center-v[:3])-v[3:6],
            0
        )

        return np.linalg.norm(delta)-radius

    if item["kind"] == "tomato":

        return (
            np.linalg.norm(center-v[:3])
            -radius-v[3]
        )

    if item["kind"] == "rigid":

        a,b = v[:3],v[3:6]

        ab = b-a

        t = np.clip(
            np.dot(center-a,ab)
            /max(np.dot(ab,ab),1e-12),
            0,1
        )

        nearest = a+t*ab

        return (
            np.linalg.norm(center-nearest)
            -radius-v[6]
        )

    raise ValueError(item["kind"])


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

    baseline.set_q(robot,joints,m.HOME.copy())

    tool = vt.create_tool(robot,flange)
    adapter = vt.ADAPTER_IDS[tool]

    basket = HarvestBasket(
        basket_data["position_m"],
        basket_data["basket_top_z_m"]
    )

    def set_q(q):

        baseline.set_q(robot,joints,q)

        vt.update_tool(
            robot,flange,tool
        )

        p.performCollisionDetection()

    results = {}

    output = ROOT/"harvest_loaded_paths"
    output.mkdir(parents=True,exist_ok=True)

    for target,source in SOURCES.items():

        print("\n===== LOADED PATH",target,"=====")

        assert payload_data[target]["status"]=="PASS"

        model = (
            local if target in ["T1","T2"]
            else refined
        )

        db,ti,center,radius,*_ = (
            model.create_environment(target)
        )

        collision = m.CollisionModel(
            db,fk,radii,functions,ti
        )

        validator = m.FullValidator(
            robot,joints,flange,
            tool,adapter,
            links,lower,upper,
            collision
        )

        with np.load(
            source/"rigid_trajectory.npz"
        ) as data:

            approach = data["q_rad"].copy()

        q_pick = approach[-1]

        set_q(q_pick)

        payload = HarvestPayload(radius)
        payload.attach(robot,flange,center)

        # Candidate path only:
        # reverse approach, then Home to placement
        waypoints = np.vstack([
            approach[::-1],
            q_place
        ])

        samples = sample_path(waypoints)

        blockers = Counter()
        failed_samples = 0
        first_failure = None

        min_payload_clearance = np.inf

        for index,q in enumerate(samples):

            validator.set_q(q)
            payload.update()
            p.performCollisionDetection()

            reasons = []

            # Existing robot collision model.
            # The picked fruit no longer occupies
            # its original position.
            violations,_ = collision.evaluate(q)

            for link,obs in violations:

                if obs == ti:
                    continue

                item = db.items[obs]

                reasons.append(
                    "robot_map:"
                    +item["category"]
                    +":"+item["id"]
                )

            ok,reason = validator.actual_geometry_valid()

            if not ok:
                reasons.append(
                    "robot_actual:"+str(reason)
                )

            # Payload vs observed semantic environment
            c,r,_ = payload.world_geometry()

            delta = np.maximum(
                np.maximum(
                    db.lower-c,
                    c-db.upper
                ),
                0
            )

            broad = np.linalg.norm(
                delta,axis=1
            )-r

            indices = np.flatnonzero(
                broad <= MARGIN+0.01
            )

            for obs in indices:

                if obs == ti:
                    continue

                item = db.items[obs]

                d = sphere_distance(c,r,item)

                min_payload_clearance = min(
                    min_payload_clearance,d
                )

                if d < MARGIN-1e-6:

                    reasons.append(
                        "payload_map:"
                        +item["category"]
                        +":"+item["id"]
                    )

            # Payload vs actual rigid scene and basket
            hard = list(scene.HARD_IDS)+basket.ids

            if payload.check_obstacles(
                hard,margin=MARGIN
            ):

                reasons.append(
                    "payload_actual_collision"
                )

            # Intentional attachment interface:
            # tool is excluded, robot and adapter are not.
            if payload.check_obstacles(
                [robot,adapter],
                margin=SELF_MARGIN
            ):

                reasons.append(
                    "payload_self_collision"
                )

            # Robot/tool/adapter vs basket
            for wall in basket.ids:

                for body in [robot,tool,adapter]:

                    contacts = p.getClosestPoints(
                        body,wall,
                        distance=MARGIN
                    )

                    if any(
                        x[8]<MARGIN-1e-6
                        for x in contacts
                    ):

                        reasons.append(
                            "robot_basket_collision"
                        )

            if reasons:

                failed_samples += 1
                blockers.update(set(reasons))

                if first_failure is None:

                    first_failure = {
                        "sample":index,
                        "q_rad":q.tolist(),
                        "reasons":sorted(set(reasons))
                    }

        passed = failed_samples==0

        record = {
            "status":"PASS" if passed else "FAIL",
            "samples":len(samples),
            "failed_samples":failed_samples,
            "first_failure":first_failure,
            "top_blockers":blockers.most_common(10),
            "min_evaluated_payload_clearance_mm":
                float(min_payload_clearance*1000)
                if np.isfinite(min_payload_clearance)
                else None,
            "sampled_validation_only":True,
            "nmpc_executed":False
        }

        results[target] = record

        if passed:

            np.savez(
                output/f"{target}_candidate.npz",
                q_rad=waypoints
            )

        print(
            target,
            "|",record["status"],
            "| Samples:",len(samples),
            "| Failed:",failed_samples
        )

        payload.remove()

    (output/"validation.json").write_text(
        json.dumps(results,indent=2)
    )

    print("\n===== FINAL LOADED PATH VALIDATION =====")

    for target,r in results.items():

        print(
            target,
            "|",r["status"],
            "| Samples:",r["samples"],
            "| Failed:",r["failed_samples"]
        )

        if r["first_failure"]:

            print(
                "First failure:",
                r["first_failure"]["sample"]
            )

            print(
                "Top blockers:",
                r["top_blockers"][:5]
            )

finally:

    p.disconnect()
