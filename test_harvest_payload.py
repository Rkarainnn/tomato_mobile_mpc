import json
from pathlib import Path

import numpy as np
import pybullet as p
import casadi as ca

import nmpc_tcp_v4_fast as m
import nmpc_baseline as baseline
import tm5_greenhouse_scene as scene
import virtual_tool as vt

from harvest_basket import HarvestBasket
from harvest_payload import HarvestPayload
from harvest_payload_kinematics import (
    payload_fk,
    flange_position,
    flange_rotation
)

ROOT = Path("results")

sources = {
    "T1":
        ROOT/"nmpc_tcp_complete/T1",
    "T2":
        ROOT/"nmpc_tracking_v2/T2/RIGID_SOFT",
    "T3":
        ROOT/"collision_refined_nmpc_tracking_comparison/T3/RIGID_SOFT",
    "T4":
        ROOT/"collision_refined_nmpc_tracking_comparison/T4/RIGID_SOFT"
}

basket_data = json.loads(
    (ROOT/"harvest_basket/basket.json").read_text()
)["selected"]

q_place = np.asarray(basket_data["q_rad"])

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
        vt.update_tool(robot,flange,tool)
        p.performCollisionDetection()

    results = {}

    for target,source in sources.items():

        summary = json.loads(
            (source/"rigid_summary.json").read_text()
        )

        assert summary["status"]=="GOAL_REACHED"

        with np.load(
            source/"rigid_trajectory.npz"
        ) as data:

            q_pick = data["q_rad"][-1].copy()

        db,ti,center,radius,*_ = (
            m.create_environment(target)
        )

        set_q(q_pick)

        payload = HarvestPayload(radius)
        payload.attach(robot,flange,center)

        local = np.asarray(
            payload.relative_pos
        )

        max_error = 0.

        for q in [q_pick,m.HOME.copy(),q_place]:

            set_q(q)
            payload.update()

            actual,_,_ = payload.world_geometry()

            symbolic = np.asarray(
                payload_fk(q,local)
            ).reshape(3)

            error = np.linalg.norm(
                actual-symbolic
            )

            max_error = max(max_error,error)

        place_center,_,_ = (
            payload.world_geometry()
        )

        obstacles = (
            list(scene.HARD_IDS)
            +list(basket.ids)
        )

        violations = payload.check_obstacles(
            obstacles,margin=0.02
        )

        # Check payload against robot and adapter.
        # Tool contact is intentional at the
        # virtual attachment interface.
        self_violations = payload.check_obstacles(
            [robot,adapter],margin=0.003
        )

        xy = np.asarray(
            basket_data["basket_center_xy_m"]
        )

        inside_opening = bool(
            np.all(
                np.abs(place_center[:2]-xy)
                +radius <= 0.12
            )
        )

        above_rim = float(
            place_center[2]-radius
            -basket.top_z
        )

        passed = (
            max_error < 1e-5
            and not violations
            and not self_violations
            and inside_opening
            and above_rim >= 0.02
        )

        results[target] = {
            "status":"PASS" if passed else "FAIL",
            "radius_mm":float(radius*1000),
            "local_center_m":local.tolist(),
            "pick_q_rad":q_pick.tolist(),
            "placement_q_rad":q_place.tolist(),
            "symbolic_error_mm":max_error*1000,
            "placement_center_m":
                place_center.tolist(),
            "above_rim_mm":above_rim*1000,
            "inside_opening":inside_opening,
            "obstacle_violations":violations,
            "self_violations":self_violations,
            "transfer_path_validated":False,
            "semantic_payload_collision_validated":False
        }

        payload.remove()

    output = ROOT/"harvest_payload"
    output.mkdir(parents=True,exist_ok=True)

    (output/"validation.json").write_text(
        json.dumps(results,indent=2)
    )

    print("\n===== FINAL PAYLOAD VALIDATION =====")

    for target,r in results.items():

        print(
            target,
            "|",r["status"],
            "| Radius:",
            round(r["radius_mm"],2),"mm",
            "| FK error:",
            round(r["symbolic_error_mm"],6),"mm",
            "| Above rim:",
            round(r["above_rim_mm"],2),"mm",
            "| Scene violations:",
            len(r["obstacle_violations"]),
            "| Self violations:",
            len(r["self_violations"])
        )

finally:

    p.disconnect()
