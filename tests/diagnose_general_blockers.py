import json
from pathlib import Path
from collections import Counter

import numpy as np

import nmpc_tcp as m

from harvesting.target_manager import TargetManager
from harvesting.cut_interface import CutInterfaceDetector
from harvesting.environment import HarvestEnvironment
from harvesting.environment import segment_distance
from harvesting.payload import PayloadBuilder
from harvesting.collision import GeneralCollision
from harvesting.collision import capsule_distance
from harvesting.config import CONFIG


manager = TargetManager.from_environment()

detector = CutInterfaceDetector(manager)

environment = HarvestEnvironment(
    manager, detector
)

builder = PayloadBuilder(
    manager, detector
)

tcp, direction, fk, radii, meta = (
    m.load_models()
)

results = {}

print("\n===== GENERAL BLOCKER DIAGNOSIS =====")

for target in sorted(manager.targets):

    q = builder.reference_pick_q(target)

    payload, _ = builder.build(target, q)

    db, _ = environment.build(
        picked_targets=[target],
        active_cut=target
    )

    # Geometry diagnosis only.
    # Joint limits and actual URDF checks
    # remain in the full extraction test.

    collision = GeneralCollision(
        db,
        builder,
        radii,
        np.full(6, -np.inf),
        np.full(6, np.inf),
        payload=payload
    )

    bad, cut = collision.evaluate(q)

    parts = {
        row[0]:row
        for row in collision.parts(q)
    }

    items = {
        item["id"]:item
        for item in db.items
    }

    rows = []

    categories = Counter()

    print("\n================================")
    print("Target:", target)
    print("Geometry violations:", len(bad))
    print("================================")

    for pair, distance in sorted(
        bad.items(),
        key=lambda row:row[1]
    ):

        part_name, obstacle_id = pair.split(
            ":", 1
        )

        item = items.get(obstacle_id)

        row = {
            "pair":pair,
            "distance_mm":float(distance*1000)
        }

        if item is None:

            categories["self_collision"] += 1

            row["category"] = "self_collision"

            rows.append(row)

            continue

        category = item["category"]

        _, a, b, radius = parts[part_name]

        row["category"] = category

        categories[category] += 1

        if obstacle_id.startswith(
            "LOCAL_ROD_"
        ):

            oid = int(
                obstacle_id.split("_")[-1]
            )

            rod = detector.rods[oid]

            ra = np.asarray(rod["a"])
            rb = np.asarray(rod["b"])

            raw_radius = float(
                rod["radius"]
            )

            modeled_radius = float(
                item["parameters"][-1]
            )

            raw_item = {
                "kind":"rigid",
                "parameters":np.r_[
                    ra, rb, raw_radius
                ]
            }

            raw_distance = capsule_distance(
                a, b, radius, raw_item
            )

            points = detector.points[
                detector.ids == oid
            ]

            if len(points):

                residual = segment_distance(
                    points, ra, rb
                )

                max_residual = float(
                    residual.max()
                )

                p95_residual = float(
                    np.percentile(residual,95)
                )

                payload_dist = segment_distance(
                    points, a, b
                ) - radius

                overlap_points = int(
                    (payload_dist < 0).sum()
                )

            else:

                max_residual = None
                p95_residual = None
                overlap_points = 0

            row.update({
                "rod_id":oid,
                "source":rod.get(
                    "source","unknown"
                ),
                "rod_length_mm":float(
                    np.linalg.norm(
                        rb-ra
                    )*1000
                ),
                "raw_radius_mm":
                    raw_radius*1000,
                "modeled_radius_mm":
                    modeled_radius*1000,
                "radius_increase_mm":
                    (modeled_radius-raw_radius)*1000,
                "raw_clearance_mm":
                    raw_distance*1000,
                "observed_points":
                    len(points),
                "max_residual_mm":
                    None if max_residual is None
                    else max_residual*1000,
                "p95_residual_mm":
                    None if p95_residual is None
                    else p95_residual*1000,
                "points_inside_payload":
                    overlap_points,
                "rod_a_m":ra.tolist(),
                "rod_b_m":rb.tolist()
            })

        elif item["kind"] == "box":

            lo = np.asarray(item["lower"])
            hi = np.asarray(item["upper"])

            row["box_size_mm"] = (
                (hi-lo)*1000
            ).tolist()

            row["box_center_m"] = (
                (lo+hi)/2
            ).tolist()

            if category == "soft":

                row["stiffness_N_per_m"] = (
                    item.get("stiffness_N_per_m")
                )

        rows.append(row)

    print("Violation categories:",dict(categories))

    for row in rows[:15]:

        print("\nPair:",row["pair"])

        print(
            "Distance:",
            round(row["distance_mm"],3),
            "mm"
        )

        print("Category:",row["category"])

        if "rod_id" in row:

            for key in [
                "source",
                "rod_length_mm",
                "raw_radius_mm",
                "modeled_radius_mm",
                "raw_clearance_mm",
                "observed_points",
                "max_residual_mm",
                "p95_residual_mm",
                "points_inside_payload"
            ]:

                value = row[key]

                if isinstance(value,float):
                    value = round(value,4)

                print(" ",key,":",value)

    results[target] = {
        "total_violations":len(bad),
        "categories":dict(categories),
        "blockers":rows,
        "cut_interface_pairs":len(cut)
    }


out = Path(
    "results/general_harvest"
)

out.mkdir(
    parents=True,
    exist_ok=True
)

(out/"blocker_diagnosis.json").write_text(
    json.dumps(results,indent=2)
)

print("\n===== BLOCKER DIAGNOSIS SUMMARY =====")

for target, result in results.items():

    rods = [
        row for row in result["blockers"]
        if "rod_id" in row
    ]

    raw_overlap = sum(
        row["raw_clearance_mm"] < 0
        for row in rods
    )

    padding_overlap = sum(
        row["distance_mm"] < 0
        and row["raw_clearance_mm"] >= 0
        for row in rods
    )

    print(
        target,
        "| Total:",result["total_violations"],
        "| Rod pairs:",len(rods),
        "| Raw model overlap:",raw_overlap,
        "| Inflation-only overlap:",padding_overlap
    )

print(
    "\nSaved:",
    out/"blocker_diagnosis.json"
)
