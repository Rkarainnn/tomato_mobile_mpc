import json
from pathlib import Path

import numpy as np

import local_geometry_refinement as local
import collision_driven_refinement as refined

ROOT = Path("results")

PADDING = 0.008
VOXEL = 0.005

with np.load(
    ROOT/"harvest_object_ownership/"
    "semantic_map_owned.npz"
) as data:

    mask = data["labels"]==0

    POINTS = data["points"][mask]
    OWNERS = data["movable_owner"][mask]


def create_environment(target,picked=None):

    if picked is None:
        picked = [target]

    model = (
        local if target in ["T1","T2"]
        else refined
    )

    db,ti,c,r,goal,desired = (
        model.create_environment(target)
    )

    picked_numbers = [
        int(t[1:]) for t in picked
    ]

    removed_mask = np.isin(
        OWNERS,picked_numbers
    )

    old_items = list(db.items)
    new_items = []

    removed_boxes = 0
    rebuilt_boxes = 0
    removed_fruits = 0

    for item in old_items:

        if (
            item["category"]=="tomatoes"
            and item["id"] in picked
        ):

            removed_fruits += 1
            continue

        if (
            item["category"]!="unclassified"
            or item["kind"]!="box"
        ):

            new_items.append(item)
            continue

        lo = np.asarray(item["lower"])
        hi = np.asarray(item["upper"])

        inside = (
            (POINTS>=lo-1e-9).all(axis=1)
            &
            (POINTS<=hi+1e-9).all(axis=1)
        )

        affected = inside & removed_mask

        if not affected.any():

            new_items.append(item)
            continue

        remain = POINTS[
            inside & ~removed_mask
        ]

        if not len(remain):

            removed_boxes += 1
            continue

        grid = np.floor(
            (remain-lo)/VOXEL
        ).astype(int)

        _,inverse = np.unique(
            grid,axis=0,return_inverse=True
        )

        covered = np.zeros(
            len(remain),dtype=bool
        )

        for k in np.unique(inverse):

            group = remain[inverse==k]

            low = np.maximum(
                lo,group.min(axis=0)-PADDING
            )

            high = np.minimum(
                hi,group.max(axis=0)+PADDING
            )

            child = dict(item)

            child["id"] = (
                item["id"]+f"_H{k:04d}"
            )

            child["lower"] = low
            child["upper"] = high

            child["parameters"] = np.r_[
                (low+high)/2,
                (high-low)/2
            ].reshape(
                np.asarray(
                    item["parameters"]
                ).shape
            )

            new_items.append(child)

            covered |= (
                (remain>=low-1e-9).all(axis=1)
                &
                (remain<=high+1e-9).all(axis=1)
            )

        assert covered.all(),item["id"]

        rebuilt_boxes += 1

    db.items = new_items

    db.lower = np.asarray([
        x["lower"] for x in new_items
    ])

    db.upper = np.asarray([
        x["upper"] for x in new_items
    ])

    assert len({
        x["id"] for x in new_items
    })==len(new_items)

    # The old target index is no longer valid.
    new_ti = next(
        (
            i for i,item in enumerate(new_items)
            if item["category"]=="tomatoes"
            and item["id"]==target
        ),
        None
    )

    report = {
        "target":target,
        "picked":picked,
        "old_obstacles":len(old_items),
        "new_obstacles":len(new_items),
        "removed_fruits":removed_fruits,
        "removed_unknown_boxes":removed_boxes,
        "rebuilt_unknown_boxes":rebuilt_boxes,
        "transferred_unknown_points":
            int(removed_mask.sum()),
        "remaining_unknown_points":
            int((~removed_mask).sum()),
        "retained_local_point_coverage":True,
        "free_space_validated":False
    }

    return db,new_ti,c,r,goal,desired,report


if __name__=="__main__":

    results = {}

    for target in ["T1","T2","T3","T4"]:

        *_,report = create_environment(
            target,[target]
        )

        results[target] = report

    out = ROOT/"harvest_environment_update"
    out.mkdir(parents=True,exist_ok=True)

    (out/"summary.json").write_text(
        json.dumps(results,indent=2)
    )

    print("\n===== ENVIRONMENT UPDATE =====")

    for target,row in results.items():

        print(
            target,
            "| Fruits removed:",row["removed_fruits"],
            "| Boxes removed:",row["removed_unknown_boxes"],
            "| Boxes rebuilt:",row["rebuilt_unknown_boxes"],
            "| Points transferred:",row["transferred_unknown_points"]
        )
