
import argparse
import json
from pathlib import Path

import numpy as np
import pybullet as p
from scipy.optimize import least_squares

import nmpc_tcp as tcpmod
import nmpc_baseline as baseline
import tm5_greenhouse_scene as scene
import virtual_tool as vt


def vec(x):
    return np.asarray(x, dtype=float).reshape(-1)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--target", default="T1")
    parser.add_argument("--seeds", type=int, default=30)

    args = parser.parse_args()

    tcp, direction, capsule_fk, radii, meta = (
        tcpmod.load_models()
    )

    (
        database,
        target_index,
        center,
        radius,
        final_target,
        desired
    ) = tcpmod.create_environment(args.target)

    functions = tcpmod.create_pair_functions(
        capsule_fk, radii
    )

    collision = tcpmod.CollisionModel(
        database,
        capsule_fk,
        radii,
        functions,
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
            joints,
            names,
            lower,
            upper,
            velocity,
            links
        ) = baseline.get_robot_info(robot)

        if list(names) != meta["joint_names"]:
            raise RuntimeError("Joint order mismatch.")

        lower = np.asarray(lower)
        upper = np.asarray(upper)

        flange = links["flange"]

        baseline.set_q(
            robot, joints, tcpmod.HOME
        )

        tool = vt.create_tool(robot, flange)

        adapter = vt.ADAPTER_IDS[tool]

        validator = tcpmod.FullValidator(
            robot,
            joints,
            flange,
            tool,
            adapter,
            links,
            lower,
            upper,
            collision
        )

        rng = np.random.default_rng(42)

        seeds = [tcpmod.HOME.copy()]

        previous_path = Path(
            f"results/nmpc_tcp/{args.target}/"
            "rigid_trajectory.npz"
        )

        if previous_path.exists():

            with np.load(previous_path) as data:

                seeds.append(
                    data["q_rad"][-1].copy()
                )

        for _ in range(args.seeds):

            seeds.append(
                tcpmod.HOME
                + rng.uniform(
                    -1.2, 1.2, size=6
                )
            )

        targets = [
            ("PRE_APPROACH", 0.100),
            ("NEAR_SURFACE", 0.040),
            ("FINAL", 0.000)
        ]

        summary = {}

        previous_best = tcpmod.HOME.copy()

        for stage, offset in targets:

            target = (
                final_target
                - offset * desired
            )

            print("\n===== ", stage, " =====")
            print("TCP target:", target)

            feasible = []
            rejected = []

            def residual(q):

                pos_error = (
                    vec(tcp(q)) - target
                )

                axis_error = (
                    vec(direction(q)) - desired
                )

                return np.r_[
                    pos_error,
                    0.2 * axis_error
                ]

            for i, seed in enumerate(
                [previous_best] + seeds
            ):

                seed = np.clip(
                    seed,
                    lower + 1e-7,
                    upper - 1e-7
                )

                result = least_squares(
                    residual,
                    seed,
                    bounds=(lower, upper),
                    max_nfev=300,
                    ftol=1e-10,
                    xtol=1e-10,
                    gtol=1e-10
                )

                q = result.x

                error = np.linalg.norm(
                    vec(tcp(q)) - target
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

                if error > 0.001 or angle > 1.0:
                    continue

                validator.set_q(q)

                valid, reason = (
                    validator.actual_geometry_valid()
                )

                violations, gap = (
                    collision.evaluate(q)
                )

                row = {
                    "q_rad": q.tolist(),
                    "position_error_mm": float(
                        error * 1000
                    ),
                    "direction_error_deg": float(angle),
                    "fruit_gap_mm": float(gap * 1000),
                    "actual_geometry_valid": bool(valid),
                    "reason": str(reason),
                    "violations": [
                        {
                            "capsule": int(link),
                            "obstacle": database.items[
                                obstacle
                            ]["id"],
                            "category": database.items[
                                obstacle
                            ]["category"]
                        }
                        for link, obstacle in sorted(
                            violations
                        )
                    ]
                }

                passed = (
                    valid and not violations
                )

                if stage == "FINAL":

                    passed = (
                        passed
                        and 0.001 <= gap <= 0.003
                    )

                if passed:

                    feasible.append(row)

                    print(
                        f"Seed {i:02d} | PASS | "
                        f"Error: {error*1000:.4f} mm | "
                        f"Angle: {angle:.4f} deg"
                    )

                else:

                    rejected.append(row)

                    print(
                        f"Seed {i:02d} | REJECT | "
                        f"{reason} | "
                        f"Map violations: {len(violations)}"
                    )

            best = None

            if feasible:

                best = min(
                    feasible,
                    key=lambda row: np.linalg.norm(
                        np.asarray(row["q_rad"])
                        - previous_best
                    )
                )

                previous_best = np.asarray(
                    best["q_rad"]
                )

            print("Feasible configurations:", len(feasible))
            print("Rejected configurations:", len(rejected))

            if best is None:

                print("STAGE RESULT: NO FEASIBLE POSE FOUND")

            else:

                print("STAGE RESULT: PASS")
                print(
                    "Best q (deg):",
                    np.rad2deg(best["q_rad"])
                )

            summary[stage] = {
                "target_m": target.tolist(),
                "feasible_count": len(feasible),
                "best": best,
                "rejected": rejected
            }

        output = Path(
            f"results/tcp_goal_check/{args.target}"
        )

        output.mkdir(
            parents=True, exist_ok=True
        )

        path = output / "goal_check.json"

        path.write_text(
            json.dumps(summary, indent=2)
        )

        print("\n===== FINAL SUMMARY =====")

        for stage, row in summary.items():

            print(
                stage,
                "|",
                "PASS" if row["best"] else "NOT FOUND",
                "| Candidates:",
                row["feasible_count"]
            )

        print("Saved:", path)

    finally:

        p.disconnect()


if __name__ == "__main__":
    main()
