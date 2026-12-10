import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np
import casadi as ca
import pybullet as p
from scipy.optimize import least_squares

import nmpc_tcp_v4_fast as m
import nmpc_baseline as baseline
import symbolic_collision as sc
import collision_driven_refinement as ref
import tm5_greenhouse_scene as scene
import virtual_tool as vt

MAX_OVERLAP = 0.030
MAX_FORCE = 0.8
TOOL = 7

MODES = [
    "RIGID",
    "SOFT_CLEARANCE",
    "RIGID_SOFT"
]

def vec(x):
    return np.asarray(x, dtype=float).reshape(-1)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="T2")
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    tcp, direction, fk, radii, meta = m.load_models()

    db, ti, center, radius, _, _ = (
        ref.create_environment(args.target)
    )

    functions = m.create_pair_functions(fk, radii)

    collision = m.CollisionModel(
        db, fk, radii, functions, ti
    )

    # Match leaf stiffness to collision objects
    models = sc.load_environment()["soft"]

    centers = np.array([
        x["center_m"] for x in models
    ])

    stiffness = {}
    matched = set()

    for i, item in enumerate(db.items):

        if item["category"] != "soft":
            continue

        c = vec(item["parameters"])[:3]
        errors = np.linalg.norm(centers-c, axis=1)
        j = int(np.argmin(errors))

        assert errors[j] < 1e-7
        assert np.count_nonzero(errors < 1e-7) == 1
        assert j not in matched

        matched.add(j)

        k = float(models[j]["stiffness_N_per_m"])

        assert np.isfinite(k) and k > 0

        stiffness[i] = k

    assert len(stiffness) == len(models)

    print("Leaf regions:", len(stiffness))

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

        for _ in range(args.seeds):
            seeds.append(
                m.HOME + rng.uniform(-1.5, 1.5, 6)
            )

        seeds = [
            np.clip(s, lower+1e-7, upper-1e-7)
            for s in seeds
        ]

        results = {mode: [] for mode in MODES}
        blocked = Counter()
        statistics = []
        rejected = []

        print("\n===== "+args.target+" DIAGNOSIS =====")

        if args.target == "T3":
            yaws = list(range(-80,-39,5))
            elevations = list(range(25,76,5))
        elif args.target == "T4":
            yaws = list(range(40,81,5))
            elevations = list(range(35,76,5))
        else:
            raise ValueError("Use T3 or T4")

        diagnosis = json.loads(
            (Path("results/goal_collision_diagnosis")
             /args.target/"comparison.json").read_text()
        )

        previous = [
            r for r in diagnosis["rejected_candidates"]
            if r["stage"] == "environment"
        ]

        previous.sort(key=lambda r:(
            r["blocker_count"],
            r["max_deficit_mm"]
        ))

        best_seeds = []

        for row in previous:

            q0 = np.asarray(row["q_rad"])

            if any(
                np.linalg.norm(q0-s)<0.05
                for s in best_seeds
            ):
                continue

            best_seeds.append(q0)

            if len(best_seeds)>=4:
                break

        assert best_seeds

        seeds = best_seeds + [m.HOME.copy()]

        seeds = [
            np.clip(s,lower+1e-7,upper-1e-7)
            for s in seeds
        ]

        print("Local IK seeds:",len(seeds))
        print("Directions:",len(yaws)*len(elevations))

        for yaw in yaws:

            for elev in elevations:

                a = np.radians(yaw)
                b = np.radians(elev)

                desired = np.array([
                    np.cos(b)*np.cos(a),
                    np.cos(b)*np.sin(a),
                    np.sin(b)
                ])

                target = center - (
                    radius+m.TARGET_GAP
                )*desired

                counts = {
                    mode: 0 for mode in MODES
                }

                def residual(q):
                    return np.r_[
                        vec(tcp(q))-target,
                        0.2*(vec(direction(q))-desired)
                    ]

                for seed in seeds:

                    sol = least_squares(
                        residual,
                        seed,
                        bounds=(lower, upper),
                        max_nfev=150,
                        ftol=1e-8,
                        xtol=1e-8,
                        gtol=1e-8
                    )

                    q = sol.x

                    error = np.linalg.norm(
                        vec(tcp(q))-target
                    )

                    angle = np.degrees(
                        np.arccos(np.clip(
                            np.dot(
                                vec(direction(q)),
                                desired
                            ), -1, 1
                        ))
                    )

                    if error > 0.001 or angle > 1:
                        blocked["IK"] += 1
                        continue

                    validator.set_q(q)

                    ok, reason = (
                        validator.actual_geometry_valid()
                    )

                    if not ok:
                        rejected.append({
                            "yaw_deg": yaw,
                            "elevation_deg": elev,
                            "q_rad": q.tolist(),
                            "reason": str(reason),
                            "stage": "actual_geometry"
                        })
                        blocked["Actual geometry"] += 1
                        continue

                    violations, gap = collision.evaluate(q)

                    if not 0.001 <= gap <= 0.003:
                        blocked["Target gap"] += 1
                        continue

                    rigid_ok = not violations
                    clearance_ok = True
                    soft_ok = True

                    A, B = collision.geometry(q)

                    contacts = []
                    details = []

                    for link, obs in violations:

                        item = db.items[obs]

                        details.append({
                            "capsule": int(link),
                            "obstacle": item["id"],
                            "category": item["category"]
                        })

                        # Only tool-leaf contact is allowed
                        if (
                            link != TOOL
                            or obs not in stiffness
                        ):

                            clearance_ok = False
                            soft_ok = False

                            blocked[item["category"]] += 1
                            continue

                        d = float(functions["box"](
                            ca.DM(A[:,link]),
                            ca.DM(B[:,link]),
                            float(radii[link]),
                            ca.DM(vec(item["parameters"]))
                        ))

                        overlap = max(0.0, -d)
                        force = stiffness[obs]*overlap

                        if d < 0:
                            clearance_ok = False

                        if (
                            overlap > MAX_OVERLAP
                            or force > MAX_FORCE
                        ):
                            soft_ok = False

                        if overlap > 0:

                            contacts.append({
                                "id": item["id"],
                                "overlap_mm": overlap*1000,
                                "force_proxy_N": force
                            })

                    joint_distance = float(
                        np.linalg.norm(q-m.HOME)
                    )

                    force_cost = sum(
                        x["force_proxy_N"]**2
                        for x in contacts
                    )

                    row = {
                        "yaw_deg": yaw,
                        "elevation_deg": elev,
                        "direction": desired.tolist(),
                        "target_m": target.tolist(),
                        "q_rad": q.tolist(),
                        "position_error_mm": error*1000,
                        "direction_error_deg": angle,
                        "fruit_gap_mm": float(gap)*1000,
                        "joint_distance_rad": joint_distance,
                        "contact_pairs": len(contacts),
                        "max_overlap_mm": max(
                            [x["overlap_mm"] for x in contacts],
                            default=0.0
                        ),
                        "max_force_proxy_N": max(
                            [x["force_proxy_N"] for x in contacts],
                            default=0.0
                        ),
                        "force_cost": force_cost,
                        "score": joint_distance+10*force_cost,
                        "contacts": contacts,
                        "violations": details
                    }

                    blockers = []

                    for link,obs in violations:

                        item = db.items[obs]

                        distance = float(
                            functions[item["kind"]](
                                ca.DM(A[:,link]),
                                ca.DM(B[:,link]),
                                float(radii[link]),
                                ca.DM(vec(item["parameters"]))
                            )
                        )

                        required = collision.margin(link,obs)

                        if link == TOOL and obs in stiffness:
                            required = -min(
                                MAX_OVERLAP,
                                MAX_FORCE/stiffness[obs]
                            )

                        deficit = max(
                            0.0, required-distance
                        )

                        if deficit <= 1e-6:
                            continue

                        blockers.append({
                            "capsule": int(link),
                            "obstacle": item["id"],
                            "category": item["category"],
                            "distance_mm": distance*1000,
                            "required_mm": required*1000,
                            "deficit_mm": deficit*1000,
                            "parameters": vec(
                                item["parameters"]
                            ).tolist()
                        })

                    rejected.append({
                        "yaw_deg": yaw,
                        "elevation_deg": elev,
                        "q_rad": q.tolist(),
                        "target_m": target.tolist(),
                        "direction": desired.tolist(),
                        "stage": "environment",
                        "blocker_count": len(blockers),
                        "max_deficit_mm": max(
                            [x["deficit_mm"] for x in blockers],
                            default=0.0
                        ),
                        "blockers": blockers
                    })

                    flags = {
                        "RIGID": rigid_ok,
                        "SOFT_CLEARANCE": clearance_ok,
                        "RIGID_SOFT": soft_ok
                    }

                    for mode, passed in flags.items():

                        if passed:
                            results[mode].append(row)
                            counts[mode] += 1

                statistics.append({
                    "yaw_deg": yaw,
                    "elevation_deg": elev,
                    **counts
                })

                print(
                    f"Yaw {yaw:+4d} | Elev {elev:+4d} | "
                    f"Rigid {counts['RIGID']:2d} | "
                    f"Clear {counts['SOFT_CLEARANCE']:2d} | "
                    f"Soft {counts['RIGID_SOFT']:2d}",
                    flush=True
                )

        summary = {}

        print("\n===== FINAL COMPARISON =====")

        for mode in MODES:

            rows = sorted(
                results[mode],
                key=lambda x: x["score"]
            )

            dirs = {
                (x["yaw_deg"], x["elevation_deg"])
                for x in rows
            }

            contact_rows = [
                x for x in rows
                if x["contact_pairs"] > 0
            ]

            summary[mode] = {
                "feasible_poses": len(rows),
                "feasible_directions": len(dirs),
                "contact_poses": len(contact_rows),
                "best": rows[0] if rows else None,
                "best_contact": (
                    contact_rows[0]
                    if contact_rows else None
                ),
                "ranked_candidates": rows
            }

            print(
                mode,
                "| Directions:", len(dirs),
                "| Poses:", len(rows),
                "| Contact poses:", len(contact_rows)
            )

            if rows:

                best = rows[0]

                print(
                    "  Best yaw:", best["yaw_deg"],
                    "| Elev:", best["elevation_deg"],
                    "| Force:", best["max_force_proxy_N"],
                    "N"
                )

        print("\n===== BLOCKED CATEGORIES =====")

        for key, count in blocked.most_common():
            print(key, ":", count)

        output = Path(
            "results/goal_collision_refined"
        ) / args.target

        output.mkdir(parents=True, exist_ok=True)

        data = {
            "target_id": args.target,
            "rejected_candidates": rejected,
            "directions_tested": len(yaws)*len(elevations),
            "modes": summary,
            "direction_statistics": statistics,
            "blocked_categories": dict(blocked),
            "tool_only_contact": True,
            "path_validated": False,
            "physical_force_validated": False
        }

        path = output / "comparison.json"

        path.write_text(json.dumps(data, indent=2))

        print("\nSaved:", path)
        print("COMPARISON COMPLETE")

    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
