import json
from pathlib import Path
from collections import Counter

import numpy as np
import harvest_environment_update as update

ROOT = Path("results")

report = json.loads(
    (ROOT/"harvest_compound_payload/validation.json")
    .read_text()
)

registry = json.loads(
    (ROOT/"harvest_object_registry/registry.json")
    .read_text()
)

with np.load(
    ROOT/"harvest_object_ownership/"
    "semantic_map_owned.npz"
) as data:

    mask = data["labels"] == 0

    points = data["points"][mask]

    ids = data["recovered_object_ids"][mask]

    owners = data["movable_owner"][mask]

names = {-1:"UNRESOLVED"}

for name,row in registry.items():

    for key in ["fruit_id","calyx_id","stem_id"]:

        names[row[key]] = name+":"+key

results = {}

for target in ["T1","T2","T3","T4"]:

    number = int(target[1:])

    db,*_ = update.create_environment(
        target,[target]
    )

    lookup = {
        item["id"]:item
        for item in db.items
    }

    c = np.asarray(
        registry["ABCD"[number-1]]["center_m"]
    )

    rows = []
    seen = set()

    for blocker in report[target]["blockers"]:

        oid = blocker["obstacle"]

        if oid in seen:
            continue

        if blocker["distance_mm"] >= 0:
            continue

        item = lookup[oid]

        if item["category"] != "unclassified":
            continue

        seen.add(oid)

        lo = np.asarray(item["lower"])
        hi = np.asarray(item["upper"])

        inside = (
            (points>=lo-1e-9).all(axis=1)
            &
            (points<=hi+1e-9).all(axis=1)
            &
            (owners!=number)
        )

        body_ids = ids[inside]

        counts = Counter(
            names.get(int(i),f"Body_{i}")
            for i in body_ids
        )

        rows.append({
            "obstacle":oid,
            "distance_mm":blocker["distance_mm"],
            "point_indices":
                np.flatnonzero(inside).tolist(),
            "objects":dict(counts)
        })

    unique_indices = sorted({
        i
        for row in rows
        for i in row["point_indices"]
    })

    counts = Counter(
        names.get(int(i),f"Body_{i}")
        for i in ids[unique_indices]
    )

    results[target] = {
        "overlapping_boxes":len(rows),
        "unique_remaining_points":
            len(unique_indices),
        "object_counts":dict(counts),
        "details":rows
    }

out = ROOT/"harvest_remaining_blockers"
out.mkdir(parents=True,exist_ok=True)

(out/"diagnosis.json").write_text(
    json.dumps(results,indent=2)
)

print("\n===== REMAINING BLOCKERS =====")

for target,row in results.items():

    print("\n",target)

    print("Boxes:",row["overlapping_boxes"])

    print("Unique points:",
          row["unique_remaining_points"])

    print(
        "Objects:",
        Counter(row["object_counts"])
        .most_common(10)
    )
