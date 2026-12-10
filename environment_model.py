
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.widgets import CheckButtons, RadioButtons
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Ellipse, Rectangle, Patch
from matplotlib.collections import PatchCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT = Path("results/active_scan_v2")

NUM_SCANS = 13

ROI_MIN = np.array([0.40, -0.55, 0.22])
ROI_MAX = np.array([1.15, 0.55, 1.25])

COLORS = {
    0: "#c6a34b",
    1: "#d43d32",
    2: "#599b45",
    3: "#89939e"
}

CLASS_NAMES = {
    0: "Unclassified",
    1: "Tomato",
    2: "Leaf",
    3: "Rigid"
}

VIEWS = {
    "Perspective": (18, 145),
    "Front": (0, 180),
    "Side": (0, 90),
    "Top": (90, 180)
}

LEAF_ALPHA = 0.08
FORCE_ALPHA = 0.16

FORCE_CMAP = plt.get_cmap("RdYlGn_r")
FORCE_NORM = Normalize(0, 1.2)

RANDOM_SEED = 21


# =====================================================
# 2. FIND COMPLETE EXPERIMENT
# =====================================================

def find_latest_model():

    required = [
        "semantic_map.npz",
        "tomato_models.json",
        "rigid_geometry/rigid_models.json",
        "soft_geometry/soft_models.json"
    ]

    folders = [
        p for p in ROOT.glob(
            f"scan_*/tomato_model_{NUM_SCANS}_views"
        )
        if all(
            (p / name).is_file()
            for name in required
        )
    ]

    if not folders:
        raise FileNotFoundError(
            "No complete environment model found."
        )

    return max(
        folders,
        key=lambda p: p.parent.name
    )


def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


# =====================================================
# 3. LOAD ENVIRONMENT
# =====================================================

def load_environment(folder):

    tomato = load_json(
        folder / "tomato_models.json"
    )

    rigid = load_json(
        folder / "rigid_geometry/rigid_models.json"
    )

    soft = load_json(
        folder / "soft_geometry/soft_models.json"
    )

    map_path = (
        folder / "semantic_map.npz"
    ).resolve()

    with np.load(
        map_path,
        allow_pickle=False
    ) as data:

        points = np.asarray(
            data["points"],
            dtype=float
        )

        labels = np.asarray(
            data["labels"]
        ).reshape(-1)

    if points.shape != (len(labels), 3):

        raise ValueError(
            "Invalid semantic map shape."
        )

    if not np.isfinite(points).all():

        raise ValueError(
            "Semantic map contains invalid points."
        )

    for model in [tomato, rigid, soft]:

        if model.get("coordinate_frame") != "robot_base":

            raise ValueError(
                "Coordinate frame mismatch."
            )

    for model in [rigid, soft]:

        if Path(
            model["source_map"]
        ).resolve() != map_path:

            raise ValueError(
                "Source map mismatch."
            )

    if tomato.get("num_scans") != NUM_SCANS:

        raise ValueError(
            "Unexpected scan count."
        )

    return points, labels, tomato, rigid, soft


# =====================================================
# 4. CAMERA AND AXIS SETTINGS
# =====================================================

def setup_axis(
    ax,
    title,
    view="Perspective"
):

    ax.set_title(
        title,
        fontsize=13,
        pad=16
    )

    ax.set_xlabel("X (m)", labelpad=8)
    ax.set_ylabel("Y (m)", labelpad=8)
    ax.set_zlabel("Z (m)", labelpad=8)

    ax.set_xlim(
        ROI_MIN[0],
        ROI_MAX[0]
    )

    ax.set_ylim(
        ROI_MIN[1],
        ROI_MAX[1]
    )

    ax.set_zlim(
        ROI_MIN[2],
        ROI_MAX[2]
    )

    ax.set_box_aspect(
        ROI_MAX - ROI_MIN
    )

    set_view(ax, view)

    ax.grid(True)


def set_view(ax, view):

    elev, azim = VIEWS[view]

    ax.view_init(
        elev=elev,
        azim=azim
    )

    if view == "Perspective":

        ax.set_proj_type("persp")

    else:

        ax.set_proj_type("ortho")


# =====================================================
# 5. SEMANTIC POINT CLOUD
# =====================================================

def draw_semantic_cloud(
    ax,
    points,
    labels
):

    artists = {}

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    for class_id, color in COLORS.items():

        pts = points[
            labels == class_id
        ]

        if len(pts) == 0:
            continue

        if len(pts) > 100000:

            indices = rng.choice(
                len(pts),
                100000,
                replace=False
            )

            pts = pts[indices]

        artist = ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],

            c=color,

            s=2.5 if class_id == 1 else 1.3,

            alpha=0.60
            if class_id == 2
            else 0.95,

            depthshade=False,

            label=CLASS_NAMES[class_id]
        )

        artists[class_id] = artist

    ax.legend(
        loc="upper left",
        fontsize=8
    )

    return artists


# =====================================================
# 6. ELLIPSOID SURFACE
# =====================================================

def ellipsoid_surface(
    center,
    radii
):

    u, v = np.meshgrid(
        np.linspace(0, 2*np.pi, 40),
        np.linspace(0, np.pi, 24)
    )

    x = (
        center[0]
        + radii[0]
        * np.cos(u)
        * np.sin(v)
    )

    y = (
        center[1]
        + radii[1]
        * np.sin(u)
        * np.sin(v)
    )

    z = (
        center[2]
        + radii[2]
        * np.cos(v)
    )

    return x, y, z


# =====================================================
# 7. DRAW TOMATO
# =====================================================

def draw_tomato(
    ax,
    model
):

    center = np.array(
        model["center_m"]
    )

    radii = np.array(
        model["semi_axes_m"]
    )

    x, y, z = ellipsoid_surface(
        center,
        radii
    )

    surface = ax.plot_surface(
        x, y, z,

        color=COLORS[1],

        alpha=1.0,

        linewidth=0,

        shade=True
    )

    label = ax.text(
        center[0],
        center[1],
        center[2] + radii[2] + 0.015,

        model["id"],

        fontsize=11,

        fontweight="bold",

        color="#a82020",

        bbox=dict(
            facecolor="white",
            alpha=0.7,
            edgecolor="none",
            pad=1
        )
    )

    return [surface, label]


# =====================================================
# 8. DRAW APPROACH POINTS
# =====================================================

def draw_approach(
    ax,
    model
):

    center = np.asarray(
        model["center_m"]
    )

    approach = np.asarray(
        model["approach_point_m"]
    )

    marker = ax.scatter(
        *approach,

        color="#2363cc",

        marker="^",

        s=35,

        depthshade=False
    )

    line = ax.plot(
        [center[0], approach[0]],
        [center[1], approach[1]],
        [center[2], approach[2]],

        linestyle="--",

        color="#2363cc",

        linewidth=1.3
    )

    return [marker] + line


# =====================================================
# 9. DRAW RIGID CAPSULE
# =====================================================

def draw_capsule(
    ax,
    model
):

    a = np.asarray(
        model["endpoint_a_m"],
        dtype=float
    )

    b = np.asarray(
        model["endpoint_b_m"],
        dtype=float
    )

    radius = float(
        model["collision_radius_m"]
    )

    direction = b - a

    length = np.linalg.norm(
        direction
    )

    if length < 1e-9:

        x, y, z = ellipsoid_surface(
            a,
            np.full(3, radius)
        )

        return [
            ax.plot_surface(
                x, y, z,
                color=COLORS[3],
                linewidth=0
            )
        ]

    direction /= length

    ref = np.array([
        0., 0., 1.
    ])

    if abs(direction @ ref) > 0.9:

        ref = np.array([
            1., 0., 0.
        ])

    u = np.cross(
        direction,
        ref
    )

    u /= np.linalg.norm(u)

    v = np.cross(
        direction,
        u
    )

    t, theta = np.meshgrid(
        np.linspace(0, length, 16),
        np.linspace(0, 2*np.pi, 24)
    )

    surface = (
        a
        + t[..., None] * direction
        + radius
        * np.cos(theta)[..., None] * u
        + radius
        * np.sin(theta)[..., None] * v
    )

    artists = [
        ax.plot_surface(
            surface[..., 0],
            surface[..., 1],
            surface[..., 2],

            color=COLORS[3],

            alpha=1.0,

            linewidth=0
        )
    ]

    for center in [a, b]:

        x, y, z = ellipsoid_surface(
            center,
            np.full(3, radius)
        )

        artists.append(
            ax.plot_surface(
                x, y, z,

                color=COLORS[3],

                alpha=1.0,

                linewidth=0
            )
        )

    return artists


# =====================================================
# 10. AABB GEOMETRY
# =====================================================

def box_faces(
    center,
    half
):

    x0, y0, z0 = center - half
    x1, y1, z1 = center + half

    vertices = np.array([
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],

        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1]
    ])

    faces = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [0, 3, 7, 4]
    ]

    return vertices[faces]


# =====================================================
# 11. DRAW MULTIPLE BOXES
# =====================================================

def draw_boxes(
    ax,
    models,
    color,
    alpha
):

    if not models:

        return None

    faces = []
    colors = []

    for model in models:

        center = np.asarray(
            model["center_m"]
        )

        half = np.asarray(
            model["half_extents_m"]
        )

        box_color = (
            color(model)
            if callable(color)
            else color
        )

        faces.extend(
            box_faces(
                center,
                half
            )
        )

        colors.extend(
            [box_color] * 6
        )

    collection = Poly3DCollection(
        faces,

        facecolors=colors,

        edgecolors="none",

        alpha=alpha
    )

    ax.add_collection3d(
        collection
    )

    return collection


# =====================================================
# 12. DRAW INTEGRATED 3D MODEL
# =====================================================

def draw_integrated(
    ax,
    points,
    labels,
    tomato,
    rigid,
    soft,
    force_mode=False,
    show_leaf=True,
    show_unclassified=True,
    show_approach=False
):

    artists = {
        "Tomato": [],
        "Rigid": [],
        "Leaf": [],
        "Unclassified": [],
        "Approach": []
    }

    # Leaf regions

    if force_mode:

        color = lambda m: FORCE_CMAP(
            FORCE_NORM(
                m["reference_force_N"]
            )
        )

        alpha = FORCE_ALPHA

    else:

        color = lambda m: plt.cm.YlGn(
            0.35
            + 0.60*m["density_score"]
        )

        alpha = LEAF_ALPHA

    leaf_artist = draw_boxes(
        ax,
        soft["soft_regions"],
        color,
        alpha
    )

    if leaf_artist is not None:

        leaf_artist.set_visible(
            show_leaf
        )

        artists["Leaf"].append(
            leaf_artist
        )

    # Rigid structures

    for model in rigid["capsules"]:

        artists["Rigid"].extend(
            draw_capsule(
                ax,
                model
            )
        )

    fallback = draw_boxes(
        ax,

        rigid.get(
            "unresolved_rigid_boxes",
            []
        ),

        "#a83838",

        0.65
    )

    if fallback is not None:

        artists["Rigid"].append(
            fallback
        )

    # Unclassified observed geometry

    pts = points[
        labels == 0
    ]

    if len(pts):

        scatter = ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],

            c=COLORS[0],

            s=1.2,

            alpha=0.45,

            depthshade=False
        )

        scatter.set_visible(
            show_unclassified
        )

        artists["Unclassified"].append(
            scatter
        )

    # Tomato geometry

    for model in tomato["tomatoes"]:

        artists["Tomato"].extend(
            draw_tomato(
                ax,
                model
            )
        )

        approach_artists = (
            draw_approach(
                ax,
                model
            )
        )

        for artist in approach_artists:

            artist.set_visible(
                show_approach
            )

        artists["Approach"].extend(
            approach_artists
        )

    return artists


# =====================================================
# 13. TRUE FRONT PROJECTION
# =====================================================

def setup_front_axis(
    ax,
    title
):

    ax.set_title(
        title,
        fontsize=13,
        pad=12
    )

    # Viewed from the negative-X robot side.
    # The horizontal axis is reversed to
    # match the front 3D camera orientation.

    ax.set_xlim(
        ROI_MAX[1],
        ROI_MIN[1]
    )

    ax.set_ylim(
        ROI_MIN[2],
        ROI_MAX[2]
    )

    ax.set_xlabel("Y (m)")
    ax.set_ylabel("Z (m)")

    ax.set_aspect(
        "equal",
        adjustable="box"
    )

    ax.grid(
        True,
        alpha=0.20
    )

    ax.set_axisbelow(True)


def draw_front_cloud(
    ax,
    points,
    labels
):

    # A projection for analysis,
    # not a simulated camera image.

    for class_id in [2, 0, 3, 1]:

        pts = points[
            labels == class_id
        ]

        if len(pts) == 0:

            continue

        ax.scatter(
            pts[:, 1],
            pts[:, 2],

            color=COLORS[class_id],

            s=3 if class_id == 1 else 1,

            alpha=(
                0.32
                if class_id == 2
                else 0.90
            ),

            label=CLASS_NAMES[class_id],

            rasterized=True
        )

    ax.legend(
        loc="upper right",
        fontsize=8
    )


# =====================================================
# 14. DRAW PROJECTED CAPSULE
# =====================================================

def draw_front_capsule(
    ax,
    model
):

    a = np.asarray(
        model["endpoint_a_m"]
    )[[1, 2]]

    b = np.asarray(
        model["endpoint_b_m"]
    )[[1, 2]]

    radius = float(
        model["collision_radius_m"]
    )

    theta = np.linspace(
        0,
        2*np.pi,
        48,
        endpoint=False
    )

    circle = radius * np.column_stack([
        np.cos(theta),
        np.sin(theta)
    ])

    vertices = np.vstack([
        a + circle,
        b + circle
    ])

    # Exact capsule projection is the
    # convex hull of its endpoint disks.

    from scipy.spatial import ConvexHull

    hull = ConvexHull(vertices)

    polygon = vertices[
        hull.vertices
    ]

    ax.fill(
        polygon[:, 0],
        polygon[:, 1],

        color="#697681",

        edgecolor="none",

        alpha=0.90,

        zorder=4
    )


# =====================================================
# 15. DRAW CLEAR FRONT MODEL
# =====================================================

def draw_front_model(
    ax,
    points,
    labels,
    tomato,
    rigid,
    soft,
    force_mode=False,
    show_leaf=True,
    show_unclassified=True
):

    # A layered Y-Z projection.
    # Tomatoes are deliberately drawn
    # on top for model inspection.
    # This is not an RGB visibility test.

    if show_leaf:

        patches = []
        patch_colors = []

        for model in soft["soft_regions"]:

            center = np.asarray(
                model["center_m"]
            )

            half = np.asarray(
                model["half_extents_m"]
            )

            patches.append(
                Rectangle(
                    (
                        center[1] - half[1],
                        center[2] - half[2]
                    ),

                    2*half[1],
                    2*half[2]
                )
            )

            if force_mode:

                patch_colors.append(
                    FORCE_CMAP(
                        FORCE_NORM(
                            model["reference_force_N"]
                        )
                    )
                )

            else:

                patch_colors.append(
                    plt.cm.YlGn(
                        0.35
                        + 0.60
                        * model["density_score"]
                    )
                )

        collection = PatchCollection(
            patches,

            facecolors=patch_colors,

            edgecolors="none",

            alpha=(
                0.24
                if force_mode
                else 0.12
            ),

            zorder=1
        )

        ax.add_collection(
            collection
        )

    if show_unclassified:

        pts = points[
            labels == 0
        ]

        if len(pts):

            ax.scatter(
                pts[:, 1],
                pts[:, 2],

                color=COLORS[0],

                s=1.5,

                alpha=0.30,

                zorder=2
            )

    # Rigid structures

    for model in rigid["capsules"]:

        draw_front_capsule(
            ax,
            model
        )

    # Unresolved rigid regions

    for model in rigid.get(
        "unresolved_rigid_boxes",
        []
    ):

        center = np.asarray(
            model["center_m"]
        )

        half = np.asarray(
            model["half_extents_m"]
        )

        ax.add_patch(
            Rectangle(
                (
                    center[1] - half[1],
                    center[2] - half[2]
                ),

                2*half[1],
                2*half[2],

                color="#a83838",

                alpha=0.65,

                zorder=4
            )
        )

    # Highlight all detected tomatoes

    for model in tomato["tomatoes"]:

        center = np.asarray(
            model["center_m"]
        )

        radii = np.asarray(
            model["semi_axes_m"]
        )

        ellipse = Ellipse(
            (
                center[1],
                center[2]
            ),

            width=2*radii[1],

            height=2*radii[2],

            facecolor=COLORS[1],

            edgecolor="#9e2620",

            linewidth=1.3,

            zorder=10
        )

        ax.add_patch(
            ellipse
        )

        ax.scatter(
            center[1],
            center[2],

            color="white",

            marker="+",

            s=32,

            linewidth=1.2,

            zorder=11
        )

        ax.annotate(
            model["id"],

            xy=(
                center[1],
                center[2]
            ),

            xytext=(10, 13),

            textcoords="offset points",

            fontsize=11,

            fontweight="bold",

            color="#9e2620",

            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.85,
                pad=2
            ),

            zorder=12
        )

    handles = [
        Patch(
            color=COLORS[1],
            label="Tomato"
        ),

        Patch(
            color="#697681",
            label="Rigid structure"
        )
    ]

    if show_leaf:

        handles.append(
            Patch(
                color=COLORS[2],
                alpha=0.45,
                label=(
                    "Soft force regions"
                    if force_mode
                    else "Soft regions"
                )
            )
        )

    if show_unclassified:

        handles.append(
            Patch(
                color=COLORS[0],
                label="Unclassified"
            )
        )

    ax.legend(
        handles=handles,
        loc="upper right",
        fontsize=8
    )


# =====================================================
# 16. COLORBAR
# =====================================================

def add_force_colorbar(
    fig,
    ax
):

    sm = ScalarMappable(
        norm=FORCE_NORM,
        cmap=FORCE_CMAP
    )

    sm.set_array([])

    fig.colorbar(
        sm,

        ax=ax,

        shrink=0.72,

        pad=0.06,

        label="Reference force (N)"
    )


# =====================================================
# 17. SAVE FIGURE
# =====================================================

def save_figure(
    fig,
    output,
    name
):

    path = output / name

    fig.savefig(
        path,

        dpi=250,

        bbox_inches="tight",

        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", name)


# =====================================================
# 18. ORIGINAL 3D IMAGES
# =====================================================

def generate_3d_images(
    output,
    points,
    labels,
    tomato,
    rigid,
    soft
):

    # Original fused point cloud

    fig = plt.figure(
        figsize=(11, 10)
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    draw_semantic_cloud(
        ax,
        points,
        labels
    )

    setup_axis(
        ax,

        "NTU LCL | Fused Semantic Point Cloud"
        " | 13 Views"
    )

    save_figure(
        fig,
        output,
        "fused_semantic_cloud.png"
    )

    # Integrated geometry

    fig = plt.figure(
        figsize=(11, 10)
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    draw_integrated(
        ax,
        points,
        labels,
        tomato,
        rigid,
        soft
    )

    setup_axis(
        ax,

        "NTU LCL | Integrated Environment Model"
    )

    save_figure(
        fig,
        output,
        "integrated_environment.png"
    )

    # Original versus integrated

    fig = plt.figure(
        figsize=(17, 8),
        layout="constrained"
    )

    ax1 = fig.add_subplot(
        121,
        projection="3d"
    )

    ax2 = fig.add_subplot(
        122,
        projection="3d"
    )

    draw_semantic_cloud(
        ax1,
        points,
        labels
    )

    setup_axis(
        ax1,
        "A. Fused Semantic Point Cloud"
    )

    draw_integrated(
        ax2,
        points,
        labels,
        tomato,
        rigid,
        soft
    )

    setup_axis(
        ax2,
        "B. Integrated Geometric Model"
    )

    fig.suptitle(
        "NTU LCL | TM5-900 "
        "Semantic Environment Modeling",

        fontsize=17
    )

    save_figure(
        fig,
        output,
        "integrated_comparison.png"
    )

    # Reference force map

    fig = plt.figure(
        figsize=(12, 10)
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    draw_integrated(
        ax,
        points,
        labels,
        tomato,
        rigid,
        soft,
        force_mode=True
    )

    setup_axis(
        ax,
        "NTU LCL | Hypothetical Force Map"
    )

    add_force_colorbar(
        fig,
        ax
    )

    save_figure(
        fig,
        output,
        "integrated_force_map.png"
    )


# =====================================================
# 19. NEW FRONT-VIEW IMAGES
# =====================================================

def generate_front_images(
    output,
    points,
    labels,
    tomato,
    rigid,
    soft
):

    # Front orthographic 3D view

    fig = plt.figure(
        figsize=(10, 10)
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    draw_integrated(
        ax,
        points,
        labels,
        tomato,
        rigid,
        soft
    )

    setup_axis(
        ax,

        "NTU LCL | Front Orthographic View",

        view="Front"
    )

    save_figure(
        fig,
        output,
        "front_orthographic.png"
    )

    # Clear Y-Z projection

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    draw_front_model(
        ax,
        points,
        labels,
        tomato,
        rigid,
        soft
    )

    setup_front_axis(
        ax,

        "NTU LCL | Integrated Front Projection"
    )

    fig.text(
        0.5,
        0.025,

        "Y-Z model projection; "
        "tomato targets highlighted",

        ha="center",

        fontsize=9
    )

    save_figure(
        fig,
        output,
        "integrated_front.png"
    )

    # Front comparison

    fig, axes = plt.subplots(
        1, 2,

        figsize=(15, 8),

        layout="constrained"
    )

    draw_front_cloud(
        axes[0],
        points,
        labels
    )

    setup_front_axis(
        axes[0],
        "A. Fused Semantic Cloud"
    )

    draw_front_model(
        axes[1],
        points,
        labels,
        tomato,
        rigid,
        soft
    )

    setup_front_axis(
        axes[1],
        "B. Integrated Geometry"
    )

    fig.suptitle(
        "NTU LCL | TM5-900 Front Projection",

        fontsize=17
    )

    save_figure(
        fig,
        output,
        "front_comparison.png"
    )

    # Front target and rigid-only view

    fig, ax = plt.subplots(
        figsize=(9, 10)
    )

    draw_front_model(
        ax,
        points,
        labels,
        tomato,
        rigid,
        soft,

        show_leaf=False,
        show_unclassified=False
    )

    setup_front_axis(
        ax,
        "Tomato Targets and Rigid Obstacles"
    )

    save_figure(
        fig,
        output,
        "front_targets_rigid.png"
    )

    # Front reference force map

    fig, ax = plt.subplots(
        figsize=(11, 10),

        layout="constrained"
    )

    draw_front_model(
        ax,
        points,
        labels,
        tomato,
        rigid,
        soft,

        force_mode=True
    )

    setup_front_axis(
        ax,
        "Front Reference Force Projection"
    )

    add_force_colorbar(
        fig,
        ax
    )

    save_figure(
        fig,
        output,
        "front_force_map.png"
    )


# =====================================================
# 20. MULTI-VIEW ANALYSIS
# =====================================================

def generate_multi_view(
    output,
    points,
    labels,
    tomato,
    rigid,
    soft
):

    fig = plt.figure(
        figsize=(15, 13),

        layout="constrained"
    )

    for i, view in enumerate(VIEWS):

        ax = fig.add_subplot(
            2, 2,
            i+1,

            projection="3d"
        )

        draw_integrated(
            ax,
            points,
            labels,
            tomato,
            rigid,
            soft
        )

        setup_axis(
            ax,
            view,
            view=view
        )

    fig.suptitle(
        "NTU LCL | TM5-900 "
        "Multi-view Environment Model",

        fontsize=18
    )

    save_figure(
        fig,
        output,
        "integrated_multi_view.png"
    )


# =====================================================
# 21. SAVE UNIFIED ENVIRONMENT DATA
# =====================================================

def save_environment(
    output,
    source,
    points,
    labels,
    tomato,
    rigid,
    soft
):

    result = {

        "coordinate_frame": "robot_base",

        "source_folder": str(
            source.resolve()
        ),

        "num_scans": NUM_SCANS,

        "semantic_source":
            "PyBullet ideal object ID masks",

        "units": {
            "distance": "m",
            "force": "N",
            "stiffness": "N/m"
        },

        "tomato_count": len(
            tomato["tomatoes"]
        ),

        "rigid_count": len(
            rigid["capsules"]
        ),

        "soft_region_count": len(
            soft["soft_regions"]
        ),

        "tomatoes": tomato["tomatoes"],

        "rigid_capsules": rigid["capsules"],

        "unresolved_rigid_boxes": rigid.get(
            "unresolved_rigid_boxes",
            []
        ),

        "soft_regions": soft["soft_regions"],

        "stiffness_model": soft["stiffness_model"],

        "reference_deformation_m":
            soft["reference_deformation_m"],

        "illustrative_force_threshold_N":
            soft["illustrative_force_threshold_N"],

        "unclassified_point_count": int(
            np.sum(labels == 0)
        ),

        "free_space_validated": False,

        "occupancy_mapping_completed": False,

        "physical_force_calibrated": False,

        "motion_validated": False
    }

    with open(
        output / "environment_model.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=4,
            allow_nan=False
        )

    np.savez_compressed(
        output / "environment_model.npz",

        points=points,

        labels=labels,

        unclassified_points=points[
            labels == 0
        ]
    )

    return result


# =====================================================
# 22. INTERACTIVE VIEWER
# =====================================================

def interactive_viewer(
    points,
    labels,
    tomato,
    rigid,
    soft
):

    fig = plt.figure(
        figsize=(14, 10)
    )

    ax = fig.add_axes(
        [0.02, 0.06, 0.76, 0.88],

        projection="3d"
    )

    artists = draw_integrated(
        ax,
        points,
        labels,
        tomato,
        rigid,
        soft
    )

    setup_axis(
        ax,

        "NTU LCL | Interactive Environment",

        view="Front"
    )

    # Additional force layer

    force_artist = draw_boxes(
        ax,

        soft["soft_regions"],

        lambda m: FORCE_CMAP(
            FORCE_NORM(
                m["reference_force_N"]
            )
        ),

        FORCE_ALPHA
    )

    if force_artist is not None:

        force_artist.set_visible(False)

    # Layer checkbox

    layer_ax = fig.add_axes(
        [0.80, 0.55, 0.18, 0.28]
    )

    layer_names = [
        "Tomato",
        "Rigid",
        "Leaf",
        "Unclassified",
        "Approach",
        "Force Map"
    ]

    checks = CheckButtons(
        layer_ax,

        layer_names,

        [
            True,
            True,
            True,
            True,
            False,
            False
        ]
    )

    layer_ax.set_title(
        "Display Layers",
        fontsize=11
    )

    def update_layers(_):

        status = dict(
            zip(
                layer_names,
                checks.get_status()
            )
        )

        for name, group in artists.items():

            visible = status[name]

            if name == "Leaf":

                visible = (
                    status["Leaf"]
                    and not status["Force Map"]
                )

            for artist in group:

                artist.set_visible(
                    visible
                )

        if force_artist is not None:

            force_artist.set_visible(
                status["Leaf"]
                and status["Force Map"]
            )

        fig.canvas.draw_idle()

    checks.on_clicked(
        update_layers
    )

    # Camera view selector

    view_ax = fig.add_axes(
        [0.80, 0.28, 0.18, 0.22]
    )

    view_names = list(
        VIEWS.keys()
    )

    radio = RadioButtons(
        view_ax,

        view_names,

        active=view_names.index(
            "Front"
        )
    )

    view_ax.set_title(
        "Camera View",
        fontsize=11
    )

    def update_view(name):

        set_view(
            ax,
            name
        )

        fig.canvas.draw_idle()

    radio.on_clicked(
        update_view
    )

    fig.text(
        0.80,
        0.14,

        "Drag: rotate\n"
        "Mouse wheel: zoom\n"
        "Select view or layer",

        fontsize=9
    )

    plt.show()

    plt.close(fig)


# =====================================================
# 23. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=str,
        default=None
    )

    parser.add_argument(
        "--plot",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.plot:

        plt.switch_backend("Agg")

    source = (
        Path(args.source)
        if args.source
        else find_latest_model()
    )

    output = (
        source
        / "integrated_environment_v2"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        points,
        labels,
        tomato,
        rigid,
        soft

    ) = load_environment(
        source
    )

    result = save_environment(
        output,
        source,
        points,
        labels,
        tomato,
        rigid,
        soft
    )

    print(
        "\n===== INTEGRATED ENVIRONMENT ====="
    )

    print(
        "Tomatoes:",
        result["tomato_count"]
    )

    print(
        "Rigid capsules:",
        result["rigid_count"]
    )

    print(
        "Soft regions:",
        result["soft_region_count"]
    )

    print(
        "Semantic points:",
        len(points)
    )

    print(
        "Unclassified points:",
        result["unclassified_point_count"]
    )

    # Export original 3D images

    print("\n===== 3D IMAGES =====")

    generate_3d_images(
        output,
        points,
        labels,
        tomato,
        rigid,
        soft
    )

    # Export clear front projections

    print("\n===== FRONT IMAGES =====")

    generate_front_images(
        output,
        points,
        labels,
        tomato,
        rigid,
        soft
    )

    # Export multi-view analysis

    print("\n===== MULTI-VIEW IMAGE =====")

    generate_multi_view(
        output,
        points,
        labels,
        tomato,
        rigid,
        soft
    )

    print("\n===== EXPORT COMPLETE =====")

    print(
        "Results:",
        output.resolve()
    )

    print(
        "Note: Front projections show "
        "model geometry, not camera visibility."
    )

    print(
        "Note: Force parameters remain "
        "hypothetical."
    )

    if args.plot:

        interactive_viewer(
            points,
            labels,
            tomato,
            rigid,
            soft
        )


if __name__ == "__main__":

    main()
