import argparse
import json
from pathlib import Path

import numpy as np
import pybullet as p

import nmpc_tcp as m
import nmpc_baseline as baseline
import local_geometry_refinement as refinement
import tm5_greenhouse_scene as scene
import virtual_tool as vt


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="T1")
    args = parser.parse_args()

    source = Path(
        f"results/tcp_approach_search_refined/"
        f"{args.target}/approach_search.json"
    )

    data = json.loads(source.read_text())
    candidates = data["ranked_candidates"]

    if not candidates:
        raise RuntimeError("No feasible goal candidates.")

    tcp, direction, capsule_fk, radii, meta = (
        m.load_models()
    )

    (
        database, target_index,
        center, radius, _, _
    ) = refinement.create_environment(args.target)

    collision = m.CollisionModel(
        database,
        capsule_fk,
        radii,
        m.create_pair_functions(capsule_fk, radii),
        target_index
    )

    p.connect(p.DIRECT)

    try:

        scene.scene()

        robot = p.loadURDF(
            str(scene.URDF),
            useFixedBase=True,
            flags=p.URDF_USE_SELF_COLLISION
        )

        (
            joints, names, lower, upper,
            velocity, links
        ) = baseline.get_robot_info(robot)

        if list(names) != meta["joint_names"]:
            raise RuntimeError("Joint order mismatch.")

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

        validator.set_q(m.HOME)

        print("\n===== APPROACH PATH VALIDATION =====")

        results = []
        selected = None

        for rank, row in enumerate(
            candidates, start=1
        ):

            q_goal = np.asarray(
                row["best"]["q_rad"]
            )

            trajectory = np.vstack([
                m.HOME,
                q_goal
            ])

            valid, violations, reason = (
                validator.validate_prediction(
                    trajectory
                )
            )

            print(
                f"Rank {rank:02d} | "
                f"Yaw {row['yaw_deg']:+d} | "
                f"Elevation {row['elevation_deg']:+d} | "
                f"{'PASS' if valid else 'FAIL'} | "
                f"{reason}",
                flush=True
            )

            details = []

            for link, obstacle in sorted(violations):

                item = database.items[obstacle]

                details.append({
                    "capsule": int(link),
                    "obstacle": item["id"],
                    "category": item["category"]
                })

                print(
                    "  Capsule:", link,
                    "| Obstacle:", item["id"],
                    "| Category:", item["category"]
                )

            result = {
                "rank": rank,
                "candidate": row,
                "path_valid": bool(valid),
                "reason": str(reason),
                "violations": details
            }

            results.append(result)

            if valid:
                selected = result
                break

        output = Path(
            f"results/tcp_validated_approach/"
            f"{args.target}"
        )

        output.mkdir(parents=True, exist_ok=True)

        summary = {
            "target_id": args.target,
            "selected": selected,
            "results": results,
            "path_type": "joint_space_linear",
            "sampled_validation_only": True,
            "physical_contact_validated": False
        }

        path = output / "validated_approach.json"

        path.write_text(
            json.dumps(summary, indent=2)
        )

        print("\n===== FINAL RESULTS =====")

        if selected:

            row = selected["candidate"]

            print("Path validation: PASS")
            print("Selected rank:", selected["rank"])
            print("Yaw:", row["yaw_deg"])
            print("Elevation:", row["elevation_deg"])
            print("TCP target:", row["target_m"])

            print(
                "Goal joints (deg):",
                np.rad2deg(row["best"]["q_rad"])
            )

        else:

            print("Path validation: NOT FOUND")
            print("Nonlinear path planning required.")

        print("Saved:", path)

    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
