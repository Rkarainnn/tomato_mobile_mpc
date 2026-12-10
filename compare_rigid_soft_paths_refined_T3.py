import json
from pathlib import Path

import numpy as np
import pybullet as p

import nmpc_tcp_v4_fast as m
import nmpc_baseline as baseline
import collision_driven_refinement as ref
import symbolic_collision as sc
import tm5_greenhouse_scene as scene
import virtual_tool as vt

TARGET = "T3"
TOOL = 7
MAX_OVERLAP = 0.030
MAX_FORCE = 0.8

MODES = [
    "RIGID",
    "SOFT_CLEARANCE",
    "RIGID_SOFT"
]

source = Path(
    "results/goal_collision_refined/T3/comparison.json"
)

data = json.loads(source.read_text())

tcp, direction, fk, radii, meta = m.load_models()

db, ti, center, radius, _, _ = (
    ref.create_environment(TARGET)
)

models = sc.load_environment()["soft"]

centers = np.array([
    x["center_m"] for x in models
])

stiffness = {}

for i, item in enumerate(db.items):

    if item["category"] != "soft":
        continue

    c = np.asarray(
        item["parameters"]
    ).reshape(-1)[:3]

    errors = np.linalg.norm(centers-c, axis=1)
    j = int(np.argmin(errors))

    assert errors[j] < 1e-7
    assert np.count_nonzero(errors < 1e-7) == 1

    k = float(models[j]["stiffness_N_per_m"])

    assert np.isfinite(k) and k > 0

    stiffness[i] = k

assert len(stiffness) == len(models)


class MixedCollision(m.CollisionModel):

    mode = "RIGID"

    def margin(self, link, obstacle, solver=False):

        if (
            link == TOOL
            and obstacle in stiffness
        ):

            if self.mode == "SOFT_CLEARANCE":

                return 0.001 if solver else 0.0

            if self.mode == "RIGID_SOFT":

                allowed = min(
                    MAX_OVERLAP,
                    MAX_FORCE/stiffness[obstacle]
                )

                return -allowed + (
                    0.001 if solver else 0.0
                )

        return super().margin(
            link, obstacle, solver=solver
        )


functions = m.create_pair_functions(fk, radii)

collision = MixedCollision(
    db, fk, radii, functions, ti
)

p.connect(p.DIRECT)

try:

    scene.scene()

    robot = p.loadURDF(
        str(scene.URDF),
        useFixedBase=True,
        flags=p.URDF_USE_SELF_COLLISION
    )

    joints, names, lower, upper, vel, links = (
        baseline.get_robot_info(robot)
    )

    assert list(names) == meta["joint_names"]

    flange = links["flange"]

    baseline.set_q(robot, joints, m.HOME)

    tool = vt.create_tool(robot, flange)
    adapter = vt.ADAPTER_IDS[tool]

    validator = m.FullValidator(
        robot, joints, flange,
        tool, adapter, links,
        np.asarray(lower),
        np.asarray(upper),
        collision
    )

    candidates = data["modes"][
        "RIGID_SOFT"
    ]["ranked_candidates"]

    results = {mode: [] for mode in MODES}

    print("\n===== T3 PATH COMPARISON =====")

    for rank, row in enumerate(candidates, 1):

        q = np.asarray(row["q_rad"])

        trajectory = np.vstack([m.HOME, q])

        print(
            f"\nCandidate {rank} | "
            f"Yaw {row['yaw_deg']} | "
            f"Elevation {row['elevation_deg']}"
        )

        for mode in MODES:

            collision.mode = mode

            valid, violations, reason = (
                validator.validate_prediction(
                    trajectory
                )
            )

            details = []

            for link, obs in sorted(violations):

                item = db.items[obs]

                details.append({
                    "capsule": int(link),
                    "obstacle": item["id"],
                    "category": item["category"]
                })

            result = {
                "rank": rank,
                "candidate": row,
                "path_valid": bool(valid),
                "reason": str(reason),
                "violations": details
            }

            results[mode].append(result)

            print(
                f"  {mode:16s} | "
                f"{'PASS' if valid else 'FAIL'} | "
                f"{reason}",
                flush=True
            )

    print("\n===== PATH COMPARISON SUMMARY =====")

    summary = {}

    for mode in MODES:

        passed = [
            r for r in results[mode]
            if r["path_valid"]
        ]

        summary[mode] = {
            "tested": len(candidates),
            "feasible_paths": len(passed),
            "best": passed[0] if passed else None,
            "results": results[mode]
        }

        print(
            mode,
            "| Valid paths:",
            len(passed),
            "/",
            len(candidates)
        )

    output = Path(
        "results/collision_refined_rigid_soft_path_comparison/T3"
    )

    output.mkdir(parents=True, exist_ok=True)

    path = output / "path_comparison.json"

    path.write_text(json.dumps({
        "target_id": TARGET,
        "path_type": "joint_space_linear",
        "sampled_validation_only": True,
        "physical_force_validated": False,
        "modes": summary
    }, indent=2))

    print("\nSaved:", path)
    print("PATH COMPARISON COMPLETE")

finally:
    p.disconnect()
