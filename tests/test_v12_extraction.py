import json
import time
from pathlib import Path
from collections import Counter

import numpy as np

import nmpc_tcp as m

from harvesting.environment_v12 import EnvironmentV12 as EnvironmentV11
from harvesting.payload_v12 import PayloadBuilderV12 as PayloadBuilderV11
from harvesting.collision import GeneralCollision
from harvesting.extraction import ExtractionPlanner
from harvesting.target_manager import TargetManager


ROOT = Path(
    "results/active_scan_v11/"
    "scan_20261210_154223"
)

OUT = ROOT/"extraction_v12"
OUT.mkdir(parents=True,exist_ok=True)

env = EnvironmentV11(ROOT)

builder = PayloadBuilderV11(env)

old_manager = TargetManager.from_environment()

reference = json.loads(
    Path(
        "results/harvest_payload/validation.json"
    ).read_text()
)

tcp,direction,fk,radii,meta = m.load_models()

results = {}

print("\n===== V11 CUT ASSOCIATION =====")

for target,info in env.interfaces.items():

    print(target,info)

print("\n===== V11 UNKNOWN AUDIT =====")

unknown_ids,counts = np.unique(
    env.ids[env.labels==0],
    return_counts=True
)

order = np.argsort(counts)[::-1]

for i in order[:15]:

    oid = int(unknown_ids[i])

    print(
        "Object:",oid,
        "| Points:",int(counts[i]),
        "| Registry:",
        env.registry.get(oid,{})
    )

print("\n===== V11 EXTRACTION BASELINE =====")

for target_id,target in env.targets.items():

    print("\nTarget:",target_id)

    start = time.perf_counter()

    center = np.asarray(target["center_m"])

    old_target = min(
        old_manager.targets.values(),
        key=lambda t:np.linalg.norm(
            t.center-center
        )
    )

    assert np.linalg.norm(
        old_target.center-center
    )<0.005

    q = np.asarray(
        reference[
            old_target.target_id
        ]["pick_q_rad"]
    ).reshape(6)

    db = env.build(
        picked=[target_id],
        active_cut=target_id
    )

    payload = builder.build(
        target_id,q
    )

    collision = GeneralCollision(
        db,builder,radii,
        np.full(6,-np.inf),
        np.full(6,np.inf),
        payload=payload
    )

    bad,cut = collision.evaluate(q)

    items = {
        x["id"]:x for x in db.items
    }

    categories = Counter()

    print("Payload parts:",len(payload.parts))
    print("Environment models:",len(db.items))
    print("Initial violations:",len(bad))
    print("Cut pairs:",len(cut))

    for pair,d in sorted(
        bad.items(),
        key=lambda x:x[1]
    ):

        oid = pair.split(":",1)[1]

        category = items.get(
            oid,{}
        ).get("category","self_collision")

        categories[category] += 1

    print("Violation categories:",dict(categories))

    for pair,d in sorted(
        bad.items(),
        key=lambda x:x[1]
    )[:15]:

        print(
            pair,
            "|",round(d*1000,3),"mm"
        )

    # Geometry-only initial feasibility.
    # Full motion validation follows later.

    result = {
        "target":target_id,
        "payload_parts":len(payload.parts),
        "environment_models":len(db.items),
        "initial_violations":len(bad),
        "violation_categories":dict(categories),
        "cut_pairs":len(cut),
        "status":(
            "INITIAL_GEOMETRY_PASS"
            if not bad
            else "START_BLOCKED"
        ),
        "blockers":{
            pair:float(d*1000)
            for pair,d in bad.items()
        },
        "joint_limits_validated":False,
        "urdf_collision_validated":False,
        "nmpc_executed":False,
        "physical_contact_validated":False,
        "test_time_s":
            time.perf_counter()-start
    }


    if not bad:

        print("Starting extraction planning")

        planner = ExtractionPlanner(collision)

        extraction = planner.plan(q)

        print("Extraction result:")
        print(extraction)

        (OUT/f"{target_id}_extraction.txt").write_text(
            str(extraction)
        )

    results[target_id] = result

    np.savez_compressed(
        OUT/f"{target_id}_candidate.npz",
        q_rad=q
    )

    print("Status:",result["status"])

(OUT/"summary.json").write_text(
    json.dumps(results,indent=2)
)

print("\n===== V12 BASELINE RESULT =====")

for target,row in results.items():

    print(
        target,
        "|",row["status"],
        "| Violations:",
        row["initial_violations"],
        "| Categories:",
        row["violation_categories"]
    )
