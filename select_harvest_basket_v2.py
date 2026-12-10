import json
from pathlib import Path
import numpy as np
import pybullet as p
import casadi as ca

import tm5_greenhouse_scene as scene
import nmpc_baseline as baseline
import nmpc_tcp_v4_fast as m
import virtual_tool as vt

from harvest_basket import HarvestBasket

R = Path("results")

def read(path):
    return json.loads((R/path).read_text())

placement = read("placement_pose/placement.json")
payload = read("harvest_payload/validation.json")
compact = read("harvest_compact_model/model.json")

kin = R/"tool_kinematics_v2"

fp = ca.Function.load(str(kin/"flange_position.casadi"))
fr = ca.Function.load(str(kin/"flange_rotation.casadi"))

p.connect(p.DIRECT)

try:
    scene.scene()

    robot = p.loadURDF(
        str(scene.URDF),
        useFixedBase=True,
        flags=p.URDF_USE_SELF_COLLISION
    )

    joints,names,lower,upper,vel,links = baseline.get_robot_info(robot)

    flange = links["flange"]
    baseline.set_q(robot,joints,m.HOME)

    tool = vt.create_tool(robot,flange)
    adapter = vt.ADAPTER_IDS[tool]

    db,*_ = m.create_environment("T1")

    poses = [m.HOME] + [
        np.asarray(x["pick_q_rad"])
        for x in payload.values()
    ]

    def robot_clear(basket,q):
        baseline.set_q(robot,joints,q)
        vt.update_tool(robot,flange,tool)
        p.performCollisionDetection()

        return all(
            not p.getClosestPoints(body,wall,0.02)
            for body in [robot,tool,adapter]
            for wall in basket.ids
        )

    def payload_clear(basket,q,parts):
        pos = np.asarray(fp(q)).reshape(3)
        rot = np.asarray(fr(q)).reshape(3,3)

        for part in parts:
            a = pos+rot@np.asarray(part["a_local_m"])
            b = pos+rot@np.asarray(part["b_local_m"])
            r = part["radius_m"]

            if min(a[2],b[2])-r < basket.top_z+0.02:
                return False

            xy = basket.center[:2]

            if np.any(
                np.maximum(
                    np.abs(a[:2]-xy),
                    np.abs(b[:2]-xy)
                )+r > 0.12
            ):
                return False

        return True

    accepted = []

    for row in placement["candidates"]:

        q = np.asarray(row["q_rad"])
        pos = np.asarray(row["position_m"])

        for offset in [0.10,0.12,0.14]:

            basket = HarvestBasket(pos,pos[2]-offset)

            try:
                scene_ok = all(
                    not p.getClosestPoints(w,o,0)
                    for w in basket.ids
                    for o in scene.HARD_IDS
                )

                if not scene_ok:
                    continue

                map_ok = True

                for c,h in zip(
                    basket.local_positions,
                    basket.half_extents
                ):
                    overlap = (
                        (db.lower<=c+h).all(axis=1)
                        & (db.upper>=c-h).all(axis=1)
                    )

                    if overlap.any():
                        map_ok = False
                        break

                if not map_ok:
                    continue

                if not all(
                    robot_clear(basket,x)
                    for x in poses+[q]
                ):
                    continue

                if not all(
                    payload_clear(basket,q,x["parts"])
                    for x in compact.values()
                ):
                    continue

                record = dict(row)

                record.update({
                    "basket_top_z_m":basket.top_z,
                    "basket_bottom_z_m":basket.bottom_z,
                    "basket_center_xy_m":pos[:2].tolist(),
                    "basket_size_m":[0.25,0.25,0.12],
                    "rim_offset_m":offset,
                    "score":float(
                        np.linalg.norm(q-m.HOME)+2*offset
                    )
                })

                accepted.append(record)

            finally:
                basket.remove()

    accepted.sort(key=lambda x:x["score"])

    out = R/"harvest_basket_v2"
    out.mkdir(parents=True,exist_ok=True)

    result = {
        "feasible":len(accepted),
        "selected":accepted[0] if accepted else None,
        "candidate_paths_validated":False
    }

    (out/"basket.json").write_text(
        json.dumps(result,indent=2)
    )

    print("\n===== BASKET V2 RESULT =====")
    print(json.dumps(result,indent=2))

finally:
    p.disconnect()
