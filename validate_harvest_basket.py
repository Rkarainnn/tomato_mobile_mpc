import json
from pathlib import Path

import numpy as np
import pybullet as p

import tm5_greenhouse_scene as scene
import virtual_tool as vt
import nmpc_baseline as baseline
import nmpc_tcp_v4_fast as m

from harvest_basket import HarvestBasket

source = Path("results/placement_pose/placement.json")

data = json.loads(source.read_text())

candidates = data["candidates"]

assert candidates, "No feasible placement poses"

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
    home = m.HOME.copy()

    baseline.set_q(robot,joints,home)

    tool = vt.create_tool(robot,flange)
    adapter = vt.ADAPTER_IDS[tool]

    db, *_ = m.create_environment("T1")

    def set_q(q):

        baseline.set_q(robot,joints,q)
        vt.update_tool(robot,flange,tool)
        p.performCollisionDetection()

    def valid_basket(basket,q):

        set_q(q)

        for wall in basket.ids:

            for body in [robot,tool,adapter]:

                contacts = p.getClosestPoints(
                    body,wall,distance=0.02
                )

                if contacts:
                    return False

        return True

    accepted = []

    print("\n===== BASKET VALIDATION =====")

    for row in candidates:

        pos = np.asarray(row["position_m"])
        q = np.asarray(row["q_rad"])

        basket = HarvestBasket(
            center=pos,
            top_z=pos[2]-0.10
        )

        scene_ok = True
        map_ok = True

        for wall in basket.ids:

            for obstacle in scene.HARD_IDS:

                if p.getClosestPoints(
                    wall, obstacle, distance=0.0
                ):

                    scene_ok = False
                    break

        # Conservative basket vs environment AABB test
        for center,half in zip(
            basket.local_positions,
            basket.half_extents
        ):

            low = center-half
            high = center+half

            overlap = (
                (db.lower <= high).all(axis=1)
                &
                (db.upper >= low).all(axis=1)
            )

            if overlap.any():
                map_ok = False
                break

        home_ok = valid_basket(basket,home)
        goal_ok = valid_basket(basket,q)

        valid = (
            scene_ok and map_ok
            and home_ok and goal_ok
        )

        print(
            np.round(pos,3),
            "| Scene:",scene_ok,
            "| Map:",map_ok,
            "| Home:",home_ok,
            "| Placement:",goal_ok,
            "|", "PASS" if valid else "FAIL"
        )

        if valid:

            record = dict(row)

            record.update({
                "basket_center_xy_m":
                    pos[:2].tolist(),
                "basket_top_z_m":
                    basket.top_z,
                "basket_bottom_z_m":
                    basket.bottom_z,
                "basket_size_m":
                    [0.25,0.25,0.12]
            })

            accepted.append(record)

        basket.remove()

    accepted.sort(
        key=lambda r:r["joint_distance_rad"]
    )

    output = Path("results/harvest_basket")
    output.mkdir(parents=True,exist_ok=True)

    summary = {
        "coordinate_frame":"robot_base",
        "tested_poses":len(candidates),
        "feasible_poses":len(accepted),
        "selected":accepted[0] if accepted else None,
        "payload_validated":False,
        "transfer_path_validated":False
    }

    (output/"basket.json").write_text(
        json.dumps(summary,indent=2)
    )

    print("\n===== FINAL BASKET RESULT =====")
    print(json.dumps(summary,indent=2))

finally:

    p.disconnect()
