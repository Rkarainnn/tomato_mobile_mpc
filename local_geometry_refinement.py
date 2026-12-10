import json
from pathlib import Path

import numpy as np
import nmpc_tcp as m
import symbolic_collision as sc

# =====================================================
# PARAMETERS
# =====================================================

LOCAL_RADIUS = 0.120
FINE_VOXEL = 0.010
PADDING = 0.008

ORIGINAL_CREATE_ENVIRONMENT = m.create_environment


# =====================================================
# LOAD SEMANTIC POINT CLOUD
# =====================================================

def load_unknown_points():

    environment = sc.load_environment()

    path = Path(
        environment["source"]
    ) / "semantic_map.npz"

    with np.load(path) as data:

        points = None
        labels = None

        for key in [
            "points",
            "points_m",
            "points_world",
            "points_world_m",
            "xyz",
            "xyz_m",
            "xyz_world",
            "voxel_centers",
            "voxel_centers_m"
        ]:

            if key in data.files:

                arr = data[key]

                if (
                    arr.ndim == 2
                    and arr.shape[1] == 3
                ):
                    points = arr.astype(float)
                    break

        if points is None:
            raise RuntimeError(
                "XYZ array not found."
            )

        for key in [
            "labels",
            "semantic_labels",
            "semantic_ids",
            "semantic",
            "class_ids",
            "classes",
            "voxel_labels"
        ]:

            if key in data.files:

                arr = data[key].reshape(-1)

                if len(arr) == len(points):
                    labels = arr
                    break

        if labels is None:
            raise RuntimeError(
                "Semantic labels not found."
            )

        unknown = points[labels == 0]

    if not len(unknown):
        raise RuntimeError(
            "No unclassified points."
        )

    if not np.isfinite(unknown).all():
        raise RuntimeError(
            "Invalid unclassified points."
        )

    return unknown


# =====================================================
# REFINE LOCAL COLLISION BOXES
# =====================================================

def refine_database(database, center):

    points = load_unknown_points()

    new_items = []
    new_lower = []
    new_upper = []

    replaced = []
    created = 0
    covered = 0

    def append_item(item, low, high):

        new_items.append(item)

        new_lower.append(
            np.asarray(low, dtype=float)
        )

        new_upper.append(
            np.asarray(high, dtype=float)
        )

    for i, item in enumerate(database.items):

        old_low = np.asarray(
            database.lower[i]
        )

        old_high = np.asarray(
            database.upper[i]
        )

        gap = np.maximum(
            np.maximum(
                old_low-center,
                center-old_high
            ),
            0
        )

        local = (
            np.linalg.norm(gap)
            <= LOCAL_RADIUS
        )

        if (
            item["category"] != "unclassified"
            or item["kind"] != "box"
            or not local
        ):

            append_item(
                item, old_low, old_high
            )

            continue

        # Keep all measured points inside
        # the original collision box.

        inside = np.all(
            (points >= old_low-1e-9)
            & (points <= old_high+1e-9),
            axis=1
        )

        selected = points[inside]

        # Never silently remove unsupported boxes.

        if len(selected) == 0:

            append_item(
                item, old_low, old_high
            )

            print(
                "Preserved empty box:",
                item["id"]
            )

            continue

        grid = np.floor(
            (selected-old_low)
            / FINE_VOXEL
        ).astype(int)

        cells, inverse = np.unique(
            grid,
            axis=0,
            return_inverse=True
        )

        point_coverage = np.zeros(
            len(selected),
            dtype=bool
        )

        for j, cell in enumerate(cells):

            low = (
                old_low
                + cell*FINE_VOXEL
                - PADDING
            )

            high = (
                old_low
                + (cell+1)*FINE_VOXEL
                + PADDING
            )

            # Refinement must remain within
            # the original parent box.

            low = np.maximum(low, old_low)
            high = np.minimum(high, old_high)

            box_center = (low+high)/2
            half = (high-low)/2

            if np.any(half <= 0):
                raise RuntimeError(
                    "Invalid refined box."
                )

            new_item = dict(item)

            new_item["id"] = (
                f"{item['id']}_F{j:04d}"
            )

            new_item["parameters"] = np.r_[
                box_center,
                half
            ]

            new_item["lower"] = low
            new_item["upper"] = high

            append_item(
                new_item, low, high
            )

            current = np.all(
                (selected >= low-1e-9)
                & (selected <= high+1e-9),
                axis=1
            )

            point_coverage |= current

            created += 1

        if not point_coverage.all():

            raise RuntimeError(
                "Point coverage lost: "
                + item["id"]
            )

        covered += int(
            point_coverage.sum()
        )

        replaced.append({

            "parent_id": item["id"],

            "point_count": len(selected),

            "fine_boxes": len(cells),

            "coverage": 1.0
        })

        print(
            item["id"],
            "| Points:", len(selected),
            "| Fine boxes:", len(cells),
            "| Coverage: PASS"
        )

    old_count = len(database.items)

    database.items = new_items

    database.lower = np.asarray(new_lower)
    database.upper = np.asarray(new_upper)

    # Verify the parameter interface
    # expected by the NMPC solver.

    for i, item in enumerate(database.items):

        params = np.asarray(
            database.parameters([i])
        ).reshape(-1)

        expected = np.asarray(
            item["parameters"]
        ).reshape(-1)

        if not np.allclose(params, expected):

            raise RuntimeError(
                "Database parameter mismatch."
            )

    summary = {

        "original_obstacles": old_count,

        "refined_obstacles":
            len(database.items),

        "replaced_parent_boxes":
            len(replaced),

        "created_fine_boxes":
            created,

        "covered_point_instances":
            covered,

        "fine_voxel_m":
            FINE_VOXEL,

        "padding_m":
            PADDING,

        "local_radius_m":
            LOCAL_RADIUS,

        "hard_margin_m":
            m.HARD_MARGIN,

        "replaced": replaced,

        "observed_point_coverage_passed":
            True,

        "free_space_validated":
            False
    }

    print("\n===== LOCAL REFINEMENT =====")

    for key, value in summary.items():

        if key != "replaced":
            print(key, ":", value)

    return database, summary


# =====================================================
# COMPATIBLE ENVIRONMENT LOADER
# =====================================================

def create_environment(target_id):

    (
        database,
        target_index,
        center,
        radius,
        target,
        desired
    ) = ORIGINAL_CREATE_ENVIRONMENT(
        target_id
    )

    target_name = database.items[
        target_index
    ]["id"]

    database, summary = refine_database(
        database,
        center
    )

    # Recompute index after changing
    # the number of collision objects.

    matches = [

        i for i, item
        in enumerate(database.items)

        if item["category"] == "tomatoes"
        and item["id"] == target_name
    ]

    if len(matches) != 1:

        raise RuntimeError(
            "Target index mismatch."
        )

    output = Path(
        "results/local_geometry_refinement"
    ) / target_id

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        output / "refinement.json"
    ).write_text(
        json.dumps(summary, indent=2)
    )

    return (
        database,
        matches[0],
        center,
        radius,
        target,
        desired
    )


if __name__ == "__main__":

    create_environment("T1")
