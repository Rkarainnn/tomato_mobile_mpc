import json
from pathlib import Path
from itertools import product

import numpy as np
import pybullet as p
from scipy.optimize import least_squares

import nmpc_tcp_v4_fast as m
import nmpc_baseline as baseline
import tm5_greenhouse_scene as scene
import virtual_tool as vt

import local_geometry_refinement as local
import collision_driven_refinement as refined

tcp, direction, fk, radii, meta = m.load_models()

functions = m.create_pair_functions(fk,radii)

desired = np.array([0.,0.,-1.])

def vec(x):
    return np.asarray(x).reshape(-1)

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

    lower = np.asarray(lower)
    upper = np.asarray(upper)

    flange = links["flange"]

    home = m.HOME.copy()

    baseline.set_q(robot,joints,home)

    tool = vt.create_tool(robot,flange)
    adapter = vt.ADAPTER_IDS[tool]

    validators = []

    for target in ["T1","T2","T3","T4"]:

        model = (
            local if target in ["T1","T2"]
            else refined
        )

        db,ti,*_ = model.create_environment(target)

        collision = m.CollisionModel(
            db,fk,radii,functions,ti
        )

        validator = m.FullValidator(
            robot,joints,flange,
            tool,adapter,
            links,lower,upper,
            collision
        )

        validators.append(
            (target,collision,validator)
        )

    rng = np.random.default_rng(42)

    seeds = [home]

    for _ in range(5):
        seeds.append(
            np.clip(
                home+rng.uniform(-1.5,1.5,6),
                lower+1e-6,
                upper-1e-6
            )
        )

    def residual(q,target):

        return np.r_[
            vec(tcp(q))-target,
            0.3*(vec(direction(q))-desired)
        ]

    candidates = []

    positions = list(product(
        [0.20,0.30,0.40],
        [-0.45,0.45],
        [0.40,0.50,0.60]
    ))

    print("\n===== PLACEMENT SEARCH =====")

    for xyz in positions:

        target = np.asarray(xyz)

        for seed in seeds:

            result = least_squares(
                residual,
                seed,
                args=(target,),
                bounds=(lower,upper),
                max_nfev=250,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9
            )

            q = result.x

            error = np.linalg.norm(
                vec(tcp(q))-target
            )

            angle = np.degrees(np.arccos(
                np.clip(
                    vec(direction(q))@desired,
                    -1,1
                )
            ))

            if error>0.001 or angle>1:
                continue

            valid = True

            for tid,collision,validator in validators:

                violations,_ = collision.evaluate(q)

                validator.set_q(q)

                ok,reason = (
                    validator.actual_geometry_valid()
                )

                if violations or not ok:
                    valid = False
                    break

            if not valid:
                continue

            score = np.linalg.norm(q-home)

            candidates.append({
                "position_m":target.tolist(),
                "direction":desired.tolist(),
                "q_rad":q.tolist(),
                "position_error_mm":error*1000,
                "direction_error_deg":float(angle),
                "joint_distance_rad":float(score)
            })

            print(
                "PASS",xyz,
                "| Error:",round(error*1000,4),
                "mm"
            )

    candidates.sort(
        key=lambda r:r["joint_distance_rad"]
    )

    output = Path("results/placement_pose")
    output.mkdir(parents=True,exist_ok=True)

    summary = {
        "tested_positions":len(positions),
        "feasible_poses":len(candidates),
        "selected":candidates[0] if candidates else None,
        "candidates":candidates,
        "basket_geometry_validated":False,
        "payload_validated":False,
        "transfer_path_validated":False
    }

    (output/"placement.json").write_text(
        json.dumps(summary,indent=2)
    )

    print("\n===== PLACEMENT RESULT =====")
    print("Feasible poses:",len(candidates))
    print(json.dumps(summary["selected"],indent=2))

finally:
    p.disconnect()
