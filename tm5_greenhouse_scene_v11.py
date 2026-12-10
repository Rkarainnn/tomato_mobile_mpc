import sys
import json
from pathlib import Path

import numpy as np
import pybullet as p

import tm5_greenhouse_scene_v10 as base

from harvest_basket import HarvestBasket


SCENE_VERSION = "V11"

LABEL_NAMES = {
    0: "unknown",
    1: "tomato",
    2: "flexible",
    3: "rigid",
    4: "ground_planter_basket",
    5: "robot",
    6: "semi_flexible",
    7: "tension",
    8: "harvest_attachment",
    255: "background"
}

SEMANTIC_COLORS = {
    0: [0.55, 0.55, 0.55, 1],
    1: [0.95, 0.12, 0.08, 1],
    2: [0.15, 0.72, 0.20, 1],
    3: [0.15, 0.40, 0.90, 1],
    4: [0.40, 0.42, 0.45, 1],
    5: [0.76, 0.78, 0.81, 1],
    6: [1.00, 0.58, 0.08, 1],
    7: [0.65, 0.25, 0.85, 1],
    8: [0.65, 0.85, 0.15, 1]
}

OBJECT_REGISTRY = {}
SEMI_FLEXIBLE_SEGMENTS = []
TENSION_SEGMENTS = []
ATTACHMENT_IDS = []

NATURAL_COLORS = {}

BASKET = None


def __getattr__(name):

    return getattr(base, name)


def caller_names():

    frame = sys._getframe(1)

    names = []

    while frame is not None:

        if frame.f_globals is base.__dict__:

            names.append(
                frame.f_code.co_name
            )

        frame = frame.f_back

    return names


def register(body, label, **metadata):

    if body is None:
        return

    body = int(body)

    OBJECT_REGISTRY[body] = {
        "id": body,
        "label": int(label),
        "category": LABEL_NAMES[label],
        **metadata
    }


def scene():

    global BASKET

    OBJECT_REGISTRY.clear()
    SEMI_FLEXIBLE_SEGMENTS.clear()
    TENSION_SEGMENTS.clear()
    ATTACHMENT_IDS.clear()
    NATURAL_COLORS.clear()

    original_rod = base._original_rod_v10
    original_mesh = base.mesh

    def registered_rod(
        a, b, radius,
        color=base.STEM,
        rigid=False
    ):

        callers = caller_names()

        body = original_rod(
            a, b, radius, color, rigid
        )

        if rigid:

            label = 3
            subtype = "support"

        elif "tomato" in callers:

            label = 8
            subtype = "fruit_stem"

        elif "leaflet" in callers:

            label = 2
            subtype = "leaf_vein"

        elif np.allclose(
            color,
            base.TRAINING_LINE
        ):

            label = 7
            subtype = "training_tie"

        elif (
            "plant" in callers
            or "compound" in callers
            or "attach" in callers
            or "occluding_leaf" in callers
        ):

            label = 6

            if "attach" in callers:
                subtype = "fruit_branch"

            elif radius >= 0.004:
                subtype = "main_stem"

            elif "compound" in callers:
                subtype = "rachis"

            else:
                subtype = "branch"

        else:

            label = 0
            subtype = "unclassified_rod"

        a = np.asarray(a, float)
        b = np.asarray(b, float)

        register(
            body, label,
            subtype=subtype,
            a_m=a.tolist(),
            b_m=b.tolist(),
            radius_m=float(radius),
            length_m=float(
                np.linalg.norm(b-a)
            )
        )

        return body

    def registered_mesh(
        vertices,
        faces,
        color,
        specular=(0.06,0.08,0.04)
    ):

        callers = caller_names()

        body = original_mesh(
            vertices, faces,
            color, specular
        )

        if "tomato" in callers:
            label = 8

        elif "leaflet" in callers:
            label = 2

        else:
            label = 0

        register(
            body, label,
            subtype="mesh"
        )

        return body

    base._original_rod_v10 = registered_rod

    base.mesh = registered_mesh

    try:

        base.scene()

    finally:

        base._original_rod_v10 = original_rod

        base.mesh = original_mesh

    # Remove registry records for rejected
    # V10 leaf meshes.

    live_ids = {
        p.getBodyUniqueId(i)
        for i in range(p.getNumBodies())
    }

    for body in list(OBJECT_REGISTRY):

        if body not in live_ids:
            del OBJECT_REGISTRY[body]

    # Assign fruit instances.

    for target in base.TARGETS:

        register(
            target["id"], 1,
            target_name=target["name"],
            center_m=target["center"],
            radius_m=float(target["radius"])
        )

    for region in base.LEAF_REGIONS:

        register(
            region["id"], 2,
            subtype="leaflet"
        )

    for segment in base.RIGID_SEGMENTS:

        register(
            segment["id"], 3,
            subtype="rigid_segment",
            a_m=np.asarray(
                segment["a"]
            ).tolist(),
            b_m=np.asarray(
                segment["b"]
            ).tolist(),
            radius_m=float(
                segment["radius"]
            )
        )

    for body in base.HARD_IDS:

        if body not in OBJECT_REGISTRY:

            register(
                body, 4,
                subtype="ground_or_planter"
            )

    # Fixed Basket V2.

    BASKET = HarvestBasket(
        [0.30, 0.45],
        0.28
    )

    for body in BASKET.ids:

        register(
            body, 4,
            subtype="harvest_basket"
        )

        base.HARD_IDS.append(body)

    for body, record in OBJECT_REGISTRY.items():

        label = record["label"]

        if label == 6:

            SEMI_FLEXIBLE_SEGMENTS.append(
                record
            )

        elif label == 7:

            TENSION_SEGMENTS.append(
                record
            )

        elif label == 8:

            ATTACHMENT_IDS.append(body)

    # Everything else stays unknown.

    for i in range(p.getNumBodies()):

        body = p.getBodyUniqueId(i)

        if body not in OBJECT_REGISTRY:

            register(body, 0)

    capture_colors()


def capture_colors():

    for body in OBJECT_REGISTRY:

        for shape in p.getVisualShapeData(body):

            link = shape[1]
            color = shape[7]

            NATURAL_COLORS[
                (body, link)
            ] = color


def register_robot(robot):

    register(robot, 5, subtype="robot")

    capture_colors()


def register_tool(body):

    register(body, 5, subtype="tool")

    capture_colors()


def apply_render_mode(mode):

    for body, record in OBJECT_REGISTRY.items():

        for shape in p.getVisualShapeData(body):

            link = shape[1]

            if mode == "semantic":

                color = SEMANTIC_COLORS[
                    record["label"]
                ]

            else:

                color = NATURAL_COLORS.get(
                    (body,link),
                    shape[7]
                )

            p.changeVisualShape(
                body, link,
                rgbaColor=color
            )


def validate_fruit_geometry():

    violations = []

    checked = 0

    for target in base.TARGETS:

        center = np.asarray(
            target["center"]
        )

        radius = float(
            target["radius"]
        )

        for record in OBJECT_REGISTRY.values():

            if record["label"] not in [3,6,7]:
                continue

            if "a_m" not in record:
                continue

            a = np.asarray(record["a_m"])
            b = np.asarray(record["b_m"])

            d = base.point_segment(
                center,a,b
            )

            clearance = (
                d
                -1.05*radius
                -record["radius_m"]
            )

            checked += 1

            if clearance < -1e-8:

                violations.append({
                    "target":target["name"],
                    "object_id":record["id"],
                    "category":record["category"],
                    "clearance_mm":
                        float(clearance*1000)
                })

    return {
        "checked_pairs":checked,
        "overlap_candidates":len(violations),
        "violations":violations
    }


def export_registry():

    from collections import Counter

    counts = Counter(
        record["category"]
        for record in OBJECT_REGISTRY.values()
    )

    result = {
        "scene_version":SCENE_VERSION,
        "label_names":LABEL_NAMES,
        "object_counts":dict(counts),
        "objects":OBJECT_REGISTRY,
        "generation_stats":
            base.SCENE_V10_STATS,
        "fruit_geometry_check":
            validate_fruit_geometry()
    }

    out = Path("results/scene_v11")

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    (out/"semantic_registry.json").write_text(
        json.dumps(result,indent=2)
    )

    return result
