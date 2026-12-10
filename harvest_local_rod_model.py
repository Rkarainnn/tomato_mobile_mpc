import json
from pathlib import Path
import numpy as np

import harvest_environment_update as update

R = Path("results")

geometry = json.loads(
    (R/"harvest_compact_model/scene_geometry.json")
    .read_text()
)

registry = json.loads(
    (R/"harvest_object_registry/registry.json")
    .read_text()
)

with np.load(
    R/"harvest_object_ownership/semantic_map_owned.npz"
) as data:

    mask = data["labels"] == 0

    POINTS = data["points"][mask]
    IDS = data["recovered_object_ids"][mask]
    OWNERS = data["movable_owner"][mask]

LOCAL_RADIUS = 0.150
PADDING = 0.008

def segment_distance(pts,a,b):

    ab = b-a

    t = np.clip(
        (pts-a)@ab/max(ab@ab,1e-12),
        0,1
    )

    return np.linalg.norm(
        pts-a-t[...,None]*ab,
        axis=-1
    )


def create_environment(target,picked=None):

    if picked is None:
        picked = [target]

    db,ti,c,r,goal,desired,*_ = (
        update.create_environment(target,picked)
    )

    c = np.asarray(c).reshape(3)

    removed_owners = [
        int(x[1:]) for x in picked
    ]

    retained = ~np.isin(
        OWNERS,removed_owners
    )

    local_mask = (
        np.linalg.norm(
            POINTS-c,axis=1
        ) <= LOCAL_RADIUS
    )

    nearby_ids = np.unique(
        IDS[local_mask & retained]
    )

    selected = {}

    for oid in nearby_ids:

        if str(oid) not in geometry["rods"]:
            continue

        rod = geometry["rods"][str(oid)]

        if rod["source"] not in [
            "plant","compound",
            "attach","occluding_leaf"
        ]:
            continue

        a = np.asarray(rod["a"])
        b = np.asarray(rod["b"])

        pts = POINTS[
            (IDS==oid) & retained
        ]

        if not len(pts):
            continue

        # Preserve observed geometry plus
        # the original padding.
        rad = max(
            float(rod["radius"]),
            float(
                segment_distance(pts,a,b).max()
            )
        )+PADDING

        selected[int(oid)] = {
            "id":f"LOCAL_ROD_{oid}",
            "category":"unclassified",
            "kind":"rigid",
            "parameters":np.r_[a,b,rad],
            "lower":np.minimum(a,b)-rad,
            "upper":np.maximum(a,b)+rad
        }

    new_items = []

    removed_boxes = 0
    rebuilt_boxes = 0

    for item in db.items:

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
            &
            retained
        )

        replaced = (
            inside
            & np.isin(IDS,list(selected))
        )

        if not replaced.any():

            new_items.append(item)
            continue

        remain = POINTS[
            inside & ~replaced
        ]

        if not len(remain):

            removed_boxes += 1
            continue

        low = np.maximum(
            lo,remain.min(axis=0)-PADDING
        )

        high = np.minimum(
            hi,remain.max(axis=0)+PADDING
        )

        assert (
            (remain>=low-1e-9).all()
            and
            (remain<=high+1e-9).all()
        )

        child = dict(item)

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

        rebuilt_boxes += 1

    new_items.extend(
        selected.values()
    )

    db.items = new_items

    db.lower = np.asarray([
        x["lower"] for x in new_items
    ])

    db.upper = np.asarray([
        x["upper"] for x in new_items
    ])

    ti = next(
        (
            i for i,item in enumerate(new_items)
            if item["id"]==target
            and item["category"]=="tomatoes"
        ),None
    )

    assert len({
        x["id"] for x in new_items
    }) == len(new_items)

    print("\n===== LOCAL ROD MODEL =====")

    print("Target:",target)
    print("Rods:",len(selected))
    print("Removed boxes:",removed_boxes)
    print("Rebuilt boxes:",rebuilt_boxes)

    print(
        "Remaining unresolved points:",
        int(((IDS==-1)&retained).sum())
    )

    return db,ti,c,r,goal,desired,selected


if __name__=="__main__":

    for target in ["T1","T2","T3","T4"]:

        create_environment(
            target,[target]
        )
