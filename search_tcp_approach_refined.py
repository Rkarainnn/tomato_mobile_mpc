import argparse
import json
from pathlib import Path

import numpy as np
import pybullet as p
from scipy.optimize import least_squares

import nmpc_tcp as m
import local_geometry_refinement as refinement
import nmpc_baseline as baseline
import tm5_greenhouse_scene as scene
import virtual_tool as vt


def vec(x):
    return np.asarray(x, dtype=float).reshape(-1)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="T1")
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()

    tcp, direction, capsule_fk, radii, meta = (
        m.load_models()
    )

    (
        database,
        target_index,
        center,
        radius,
        _,
        _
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

        lower = np.asarray(lower)
        upper = np.asarray(upper)

        flange = links["flange"]

        baseline.set_q(robot, joints, m.HOME)

        tool = vt.create_tool(robot, flange)
        adapter = vt.ADAPTER_IDS[tool]

        validator = m.FullValidator(
            robot, joints, flange,
            tool, adapter, links,
            lower, upper, collision
        )

        rng = np.random.default_rng(42)

        seeds = [m.HOME.copy()]

        old = Path(
            f"results/tcp_goal_check/{args.target}/"
            "goal_check.json"
        )

        if old.exists():
            previous = json.loads(old.read_text())

            for stage in previous.values():
                if stage["best"]:
                    seeds.append(
                        np.asarray(
                            stage["best"]["q_rad"]
                        )
                    )

        for _ in range(args.seeds):
            seeds.append(
                m.HOME + rng.uniform(
                    -1.5, 1.5, size=6
                )
            )

        yaw_list = [0, -30, 30, -60, 60, -90, 90]
        elevation_list = [0, -30, 30, -45, 45]

        results = []

        print("\n===== APPROACH SEARCH =====")

        for yaw in yaw_list:

            for elevation in elevation_list:

                theta = np.radians(yaw)
                phi = np.radians(elevation)

                desired = np.array([
                    np.cos(phi)*np.cos(theta),
                    np.cos(phi)*np.sin(theta),
                    np.sin(phi)
                ])

                target = center - (
                    radius + m.TARGET_GAP
                ) * desired

                def residual(q):

                    return np.r_[
                        vec(tcp(q))-target,
                        0.2*(vec(direction(q))-desired)
                    ]

                feasible = []

                for seed in seeds:

                    seed = np.clip(
                        seed,
                        lower+1e-7,
                        upper-1e-7
                    )

                    solution = least_squares(
                        residual,
                        seed,
                        bounds=(lower, upper),
                        max_nfev=200,
                        ftol=1e-9,
                        xtol=1e-9,
                        gtol=1e-9
                    )

                    q = solution.x

                    error = np.linalg.norm(
                        vec(tcp(q))-target
                    )

                    angle = np.degrees(
                        np.arccos(
                            np.clip(
                                np.dot(
                                    vec(direction(q)),
                                    desired
                                ),
                                -1, 1
                            )
                        )
                    )

                    if error > 0.001 or angle > 1:
                        continue

                    validator.set_q(q)

                    valid, reason = (
                        validator.actual_geometry_valid()
                    )

                    violations, gap = collision.evaluate(q)

                    if not valid or violations:
                        continue

                    if not 0.001 <= gap <= 0.003:
                        continue

                    joint_distance = np.linalg.norm(
                        q-m.HOME
                    )

                    feasible.append({
                        "q_rad": q.tolist(),
                        "position_error_mm": float(
                            error*1000
                        ),
                        "direction_error_deg": float(angle),
                        "fruit_gap_mm": float(gap*1000),
                        "joint_distance_rad": float(
                            joint_distance
                        )
                    })

                best = None

                if feasible:
                    best = min(
                        feasible,
                        key=lambda x:
                            x["joint_distance_rad"]
                    )

                row = {
                    "yaw_deg": yaw,
                    "elevation_deg": elevation,
                    "direction": desired.tolist(),
                    "target_m": target.tolist(),
                    "feasible_count": len(feasible),
                    "best": best
                }

                results.append(row)

                print(
                    f"Yaw {yaw:+4d} | "
                    f"Elevation {elevation:+4d} | "
                    f"Candidates {len(feasible):2d} | "
                    f"{'PASS' if best else 'FAIL'}",
                    flush=True
                )

        passed = [
            row for row in results
            if row["best"] is not None
        ]

        passed.sort(
            key=lambda row:
                row["best"]["joint_distance_rad"]
        )

        output = Path(
            f"results/tcp_approach_search_refined/{args.target}"
        )

        output.mkdir(
            parents=True,
            exist_ok=True
        )

        summary = {
            "target_id": args.target,
            "tested_directions": len(results),
            "feasible_directions": len(passed),
            "best": passed[0] if passed else None,
            "ranked_candidates": passed,
            "all_results": results,
            "path_validation_passed": False
        }

        path = output / "approach_search.json"

        path.write_text(
            json.dumps(summary, indent=2)
        )

        print("\n===== FINAL SUMMARY =====")

        print("Directions tested:", len(results))
        print("Feasible directions:", len(passed))

        print("\n===== TOP 5 APPROACHES =====")

        for i, row in enumerate(passed[:5]):

            print(
                f"Rank {i+1} | "
                f"Yaw {row['yaw_deg']} | "
                f"Elevation {row['elevation_deg']} | "
                f"Joint distance "
                f"{row['best']['joint_distance_rad']:.4f}"
            )

        if passed:

            print("\nBest direction:",
                  passed[0]["direction"])

            print("Best TCP target:",
                  passed[0]["target_m"])

        else:

            print("No feasible approach found.")

        print("Saved:", path)

    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
