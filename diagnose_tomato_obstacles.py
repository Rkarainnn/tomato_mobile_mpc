import json
from pathlib import Path
from itertools import product

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

import nmpc_tcp as m
import symbolic_collision as sc


TARGET = "T1"

BLOCKING_IDS = {
    "UC0009",
    "UC0012",
    "UC0013",
    "UC0014",
    "UC0015"
}

ROI_RADIUS = 0.22

OUTPUT = Path(
    "results/tomato_obstacle_diagnosis"
) / TARGET

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================
# 1. LOAD ENVIRONMENT
# =====================================================

(
    database,
    target_index,
    center,
    radius,
    target,
    desired
) = m.create_environment(TARGET)

environment = sc.load_environment()

source = Path(environment["source"])

print("\n===== TARGET =====")
print("Center:", center)
print("Radius:", radius*1000, "mm")

blocking = {}

print("\n===== BLOCKING OBSTACLES =====")

for item in database.items:

    if item["id"] not in BLOCKING_IDS:
        continue

    params = np.asarray(
        item["parameters"],
        dtype=float
    ).reshape(-1)

    if item["kind"] != "box" or len(params) != 6:
        raise RuntimeError(
            "Unexpected obstacle geometry."
        )

    box_center = params[:3]
    half = params[3:]

    lower = box_center-half
    upper = box_center+half

    blocking[item["id"]] = {
        "center_m": box_center.tolist(),
        "half_extents_m": half.tolist(),
        "lower_m": lower.tolist(),
        "upper_m": upper.tolist()
    }

    print("\nID:", item["id"])
    print("Center:", box_center)
    print("Size (mm):", 2*half*1000)

    print(
        "Relative to tomato (mm):",
        (box_center-center)*1000
    )

    print(
        "Center distance (mm):",
        np.linalg.norm(
            box_center-center
        )*1000
    )


if set(blocking) != BLOCKING_IDS:
    raise RuntimeError(
        "Not all blocking IDs were found."
    )


# =====================================================
# 2. LOAD ORIGINAL SEMANTIC POINT CLOUD
# =====================================================

map_path = source / "semantic_map.npz"

if not map_path.exists():

    matches = list(
        source.rglob("semantic_map.npz")
    )

    if len(matches) != 1:
        raise FileNotFoundError(map_path)

    map_path = matches[0]

print("\n===== SEMANTIC MAP =====")
print("Source:", map_path)

with np.load(map_path) as data:

    print("Available arrays:")

    for key in data.files:

        print(
            key,
            data[key].shape,
            data[key].dtype
        )

    points = None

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

            if arr.ndim == 2 and arr.shape[1] == 3:

                points = arr.astype(float)
                print("Point array:", key)
                break

    if points is None:
        raise RuntimeError(
            "Cannot identify XYZ array. "
            "Please inspect the printed NPZ keys."
        )

    labels = None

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

                labels = arr.copy()
                print("Label array:", key)
                break

    if labels is None:

        raise RuntimeError(
            "Cannot identify semantic labels."
        )


# =====================================================
# 3. LOCAL POINT CLOUD
# =====================================================

mask = (
    np.linalg.norm(
        points-center,
        axis=1
    ) <= ROI_RADIUS
)

local_points = points[mask]
local_labels = labels[mask]

print("\n===== LOCAL POINT CLOUD =====")

print(
    "Local points:",
    len(local_points)
)

for label, count in zip(
    *np.unique(
        local_labels,
        return_counts=True
    )
):

    print(
        "Label:", label,
        "| Points:", count
    )


# =====================================================
# 4. INSPECT EACH BOX
# =====================================================

print("\n===== POINTS INSIDE BLOCKING BOXES =====")

for name, box in blocking.items():

    low = np.asarray(
        box["lower_m"]
    )

    high = np.asarray(
        box["upper_m"]
    )

    inside = np.all(

        (points >= low)
        & (points <= high),

        axis=1
    )

    values, counts = np.unique(
        labels[inside],
        return_counts=True
    )

    composition = {
        str(int(label)): int(count)
        for label, count in zip(
            values, counts
        )
    }

    box["point_composition"] = composition

    print(
        name,
        "| Total:", int(inside.sum()),
        "| Labels:", composition
    )

    unknown_points = points[
        inside & (labels == 0)
    ]

    if len(unknown_points):

        box["unknown_point_min_m"] = (
            unknown_points.min(axis=0).tolist()
        )

        box["unknown_point_max_m"] = (
            unknown_points.max(axis=0).tolist()
        )

        print(
            "  Unknown point extent (mm):",
            np.ptp(
                unknown_points,
                axis=0
            )*1000
        )


# =====================================================
# 5. VISUALIZATION
# =====================================================

COLORS = {
    0: "#777777",
    1: "#d62728",
    2: "#2ca02c",
    3: "#2878b5",
    4: "#b99b65",
    5: "#9999bb",
    255: "#dddddd"
}

NAMES = {
    0: "Unclassified",
    1: "Tomato",
    2: "Leaf",
    3: "Metal",
    4: "Ground / planter",
    5: "Robot"
}

fig = plt.figure(
    figsize=(16, 13)
)

views = [
    (0, 1, "Top view: XY"),
    (1, 2, "Front view: YZ"),
    (0, 2, "Side view: XZ")
]

axis_names = ["X", "Y", "Z"]

# Convert to relative coordinates in mm
local_mm = (
    local_points-center
)*1000

for number, (i, j, title) in enumerate(
    views, start=1
):

    ax = fig.add_subplot(
        2, 2, number
    )

    for label, color in COLORS.items():

        selected = (
            local_labels == label
        )

        ax.scatter(

            local_mm[selected, i],

            local_mm[selected, j],

            s=2,

            color=color,

            alpha=0.55
        )

    fruit = plt.Circle(
        (0, 0),
        radius*1000,
        fill=False,
        color="red",
        linewidth=2
    )

    ax.add_patch(fruit)

    for name, box in blocking.items():

        low = (
            np.asarray(box["lower_m"])
            - center
        )*1000

        high = (
            np.asarray(box["upper_m"])
            - center
        )*1000

        rect = Rectangle(

            (low[i], low[j]),

            high[i]-low[i],

            high[j]-low[j],

            fill=False,

            edgecolor="orange",

            linewidth=2
        )

        ax.add_patch(rect)

        ax.text(
            low[i],
            high[j]+3,
            name,
            color="darkorange",
            fontsize=9
        )

    ax.set_title(title)

    ax.set_xlabel(
        axis_names[i]+" relative to T1 (mm)"
    )

    ax.set_ylabel(
        axis_names[j]+" relative to T1 (mm)"
    )

    ax.set_xlim(-220, 220)
    ax.set_ylim(-220, 220)

    ax.set_aspect("equal")
    ax.grid(alpha=0.2)


# =====================================================
# 6. THREE-DIMENSIONAL VIEW
# =====================================================

ax = fig.add_subplot(
    2, 2, 4,
    projection="3d"
)

for label, color in COLORS.items():

    selected = local_labels == label

    xyz = local_mm[selected]

    ax.scatter(

        xyz[:, 0],
        xyz[:, 1],
        xyz[:, 2],

        s=2,
        color=color,
        alpha=0.4
    )

for name, box in blocking.items():

    low = (
        np.asarray(box["lower_m"])
        - center
    )*1000

    high = (
        np.asarray(box["upper_m"])
        - center
    )*1000

    corners = np.array(

        list(
            product(
                [low[0], high[0]],
                [low[1], high[1]],
                [low[2], high[2]]
            )
        )
    )

    for i in range(8):

        for j in range(i+1, 8):

            if np.count_nonzero(
                corners[i] != corners[j]
            ) == 1:

                edge = corners[[i, j]]

                ax.plot(

                    edge[:, 0],
                    edge[:, 1],
                    edge[:, 2],

                    color="orange",
                    linewidth=1.8
                )

    c = (low+high)/2

    ax.text(
        *c,
        name,
        color="darkorange",
        fontsize=8
    )

ax.set_title("3D obstacle inspection")

ax.set_xlabel("X (mm)")
ax.set_ylabel("Y (mm)")
ax.set_zlabel("Z (mm)")

ax.set_xlim(-220, 220)
ax.set_ylim(-220, 220)
ax.set_zlim(-220, 220)

ax.set_box_aspect([1, 1, 1])

ax.view_init(
    elev=22,
    azim=-135
)

legend = [

    Line2D(

        [0], [0],

        marker="o",

        linestyle="None",

        color=COLORS[label],

        label=name,

        markersize=6
    )

    for label, name in NAMES.items()
]

legend.append(

    Line2D(

        [0], [0],

        color="orange",

        label="Blocking collision boxes",

        linewidth=2
    )
)

fig.legend(

    handles=legend,

    loc="lower center",

    ncol=4
)

fig.suptitle(

    "T1 - Local Semantic Geometry "
    "and Blocking Obstacles",

    fontsize=16
)

fig.tight_layout(
    rect=[0, 0.06, 1, 0.96]
)

figure_path = (
    OUTPUT / "blocking_obstacles.png"
)

fig.savefig(
    figure_path,
    dpi=200
)

plt.close(fig)


# =====================================================
# 7. SAVE DIAGNOSTIC RESULTS
# =====================================================

summary = {

    "target": TARGET,

    "tomato_center_m": center.tolist(),

    "tomato_radius_m": float(radius),

    "map_source": str(map_path),

    "blocking_obstacles": blocking,

    "environment_modified": False
}

summary_path = (
    OUTPUT / "diagnosis.json"
)

summary_path.write_text(

    json.dumps(summary, indent=2),

    encoding="utf-8"
)

print("\n===== DIAGNOSIS COMPLETE =====")

print("Figure:", figure_path)
print("Summary:", summary_path)
print("Original environment unchanged.")
