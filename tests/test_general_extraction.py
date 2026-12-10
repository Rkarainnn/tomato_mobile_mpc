import json
import time
from pathlib import Path

import numpy as np
import pybullet as p

import nmpc_tcp as m
import nmpc_baseline as baseline
import tm5_greenhouse_scene as scene
import virtual_tool as vt

from harvest_basket import HarvestBasket

from harvesting.target_manager import TargetManager
from harvesting.cut_interface import CutInterfaceDetector
from harvesting.environment import HarvestEnvironment
from harvesting.payload import PayloadBuilder
from harvesting.collision import GeneralCollision
from harvesting.extraction import ExtractionPlanner


R = Path("results")

OUT = R/"general_harvest"/"extraction"

OUT.mkdir(parents=True,exist_ok=True)

manager = TargetManager.from_environment()

detector = CutInterfaceDetector(manager)

environment = HarvestEnvironment(
    manager,detector
)

builder = PayloadBuilder(
    manager,detector
)

tcp,direction,fk,radii,meta = m.load_models()

p.connect(p.DIRECT)

results = {}

try:

    scene.scene()

    robot = p.loadURDF(
        str(scene.URDF),
        useFixedBase=True,
        flags=p.URDF_USE_SELF_COLLISION
    )

    (
        joints,names,lower,
        upper,vel,links
    ) = baseline.get_robot_info(robot)

    flange = links["flange"]

    baseline.set_q(
        robot,joints,
        np.asarray(m.HOME)
    )

    tool = vt.create_tool(
        robot,flange
    )

    adapter = vt.ADAPTER_IDS[tool]

    config = json.loads(
        (
            R/"harvest_basket_v2"
            /"basket.json"
        ).read_text()
    )["selected"]

    basket = HarvestBasket(
        [0.30,0.45],
        0.28
    )

    basket_items = []

    for i,body in enumerate(basket.ids):

        lo,hi = p.getAABB(body)

        lo = np.asarray(lo)
        hi = np.asarray(hi)

        basket_items.append({
            "id":f"BASKET_{i}",
            "category":"basket",
            "kind":"box",
            "parameters":np.r_[
                (lo+hi)/2,
                (hi-lo)/2
            ],
            "lower":lo,
            "upper":hi
        })

    print(
        "\n===== GENERAL EXTRACTION TEST ====="
    )

    for target in sorted(manager.targets):

        print(
            "\n=============================="
        )

        print("Target:",target)

        print(
            "=============================="
        )

        t0 = time.perf_counter()

        q_pick = builder.reference_pick_q(
            target
        )

        payload,_ = builder.build(
            target,q_pick
        )

        db,report = environment.build(
            picked_targets=[target],
            active_cut=target
        )

        db.items.extend(basket_items)

        db.lower = np.asarray([
            item["lower"]
            for item in db.items
        ])

        db.upper = np.asarray([
            item["upper"]
            for item in db.items
        ])

        (
            original_db,ti,
            center,radius,goal,desired
        ) = m.create_environment(target)

        functions = m.create_pair_functions(
            fk,radii
        )

        original_collision = m.CollisionModel(
            original_db,
            fk,radii,
            functions,ti
        )

        validator = m.FullValidator(
            robot,joints,flange,
            tool,adapter,
            links,lower,upper,
            original_collision
        )

        collision = GeneralCollision(
            db,builder,radii,
            lower,upper,
            payload=payload,
            actual_validator=validator
        )

        planner = ExtractionPlanner(
            collision
        )

        path,result = planner.plan(
            q_pick
        )

        result.update({
            "target":target,
            "environment_obstacles":
                len(db.items),
            "payload_capsules":
                len(payload.parts),
            "planning_time_s":
                time.perf_counter()-t0,
            "nmpc_executed":False
        })

        output = OUT/target

        output.mkdir(
            parents=True,exist_ok=True
        )

        np.savez_compressed(
            output/"path.npz",
            q_rad=path
        )

        (
            output/"summary.json"
        ).write_text(
            json.dumps(result,indent=2)
        )

        results[target] = result

        print("\nTarget result:")

        print(json.dumps({
            k:v for k,v in result.items()
            if k!="history"
        },indent=2))

finally:

    p.disconnect()


passed = sum(
    row["status"]=="EXTRACTION_CANDIDATE"
    for row in results.values()
)

summary = {
    "total_targets":len(results),
    "passed_targets":passed,
    "all_targets_passed":
        passed==len(results),
    "targets":results,
    "nmpc_executed":False
}

(OUT/"summary.json").write_text(
    json.dumps(summary,indent=2)
)

print(
    "\n===== GENERAL EXTRACTION RESULT ====="
)

for target,row in results.items():

    print(
        target,
        "|",row["status"],
        "| Final clearance:",
        row.get(
            "final_minimum_clearance_mm"
        ),
        "mm"
    )

print(
    "Passed targets:",
    passed,"/",len(results)
)
