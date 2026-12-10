import json
from pathlib import Path
from collections import Counter

import numpy as np

import local_geometry_refinement as local
import collision_driven_refinement as refined

ROOT = Path("results")

previous = json.loads(
    (ROOT/"harvest_loaded_paths/validation.json")
    .read_text()
)

points = refined.load_points()

MARGIN = 0.020


def distance(c,r,item):

    v = np.asarray(
        item["parameters"]
    ).reshape(-1)

    if item["kind"] == "box":

        delta = np.maximum(
            np.abs(c-v[:3])-v[3:6],0
        )

        return float(
            np.linalg.norm(delta)-r
        )

    if item["kind"] == "tomato":

        return float(
            np.linalg.norm(c-v[:3])
            -r-v[3]
        )

    if item["kind"] == "rigid":

        a,b = v[:3],v[3:6]
        ab = b-a

        t = np.clip(
            np.dot(c-a,ab)
            /max(np.dot(ab,ab),1e-12),
            0,1
        )

        return float(
            np.linalg.norm(c-a-t*ab)
            -r-v[6]
        )

    raise ValueError(item["kind"])


results = {}

for target in ["T1","T2","T3","T4"]:

    model = (
        local if target in ["T1","T2"]
        else refined
    )

    db,ti,center,radius,*_ = (
        model.create_environment(target)
    )

    center = np.asarray(center)

    rows = []

    for i,item in enumerate(db.items):

        if i == ti:
            continue

        d = distance(center,radius,item)

        if d >= MARGIN:
            continue

        row = {
            "id":item["id"],
            "category":item["category"],
            "distance_mm":d*1000,
            "deficit_mm":(MARGIN-d)*1000,
            "model_overlap":bool(d<0)
        }

        if item["category"]=="unclassified":

            lo = np.asarray(item["lower"])
            hi = np.asarray(item["upper"])

            mask = (
                (points>=lo-1e-9).all(axis=1)
                &
                (points<=hi+1e-9).all(axis=1)
            )

            pts = points[mask]

            row["observed_points"] = len(pts)

            if len(pts):

                raw_distance = (
                    np.linalg.norm(
                        pts-center,axis=1
                    )-radius
                )

                row["raw_point_clearance_mm"] = (
                    float(raw_distance.min()*1000)
                )

        rows.append(row)

    rows.sort(
        key=lambda x:x["distance_mm"]
    )

    categories = Counter(
        x["category"] for x in rows
    )

    overlaps = Counter(
        x["category"] for x in rows
        if x["model_overlap"]
    )

    first = previous[target]["first_failure"]

    reasons = (
        first["reasons"] if first else []
    )

    results[target] = {
        "center_m":center.tolist(),
        "radius_mm":float(radius*1000),
        "violation_categories":dict(categories),
        "overlap_categories":dict(overlaps),
        "first_failure_reasons":reasons,
        "blockers":rows
    }

out = ROOT/"harvest_payload_start"
out.mkdir(parents=True,exist_ok=True)

(out/"diagnosis.json").write_text(
    json.dumps(results,indent=2)
)

print("\n===== FINAL PAYLOAD START DIAGNOSIS =====")

for target,r in results.items():

    print("\n",target)

    print(
        "Margin violations:",
        r["violation_categories"]
    )

    print(
        "Model overlaps:",
        r["overlap_categories"]
    )

    print(
        "Other initial failures:",
        [s for s in r["first_failure_reasons"]
         if not s.startswith("payload_map:")]
    )

    for b in r["blockers"][:5]:

        print(
            b["id"],
            "|",b["category"],
            "| Box/model:",
            round(b["distance_mm"],3),"mm",
            "| Raw points:",
            round(b["raw_point_clearance_mm"],3)
            if "raw_point_clearance_mm" in b
            else "N/A"
        )

print("\nSaved:",out/"diagnosis.json")
