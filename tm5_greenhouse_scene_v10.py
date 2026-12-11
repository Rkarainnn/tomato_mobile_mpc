
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import pybullet as p
import trimesh

from PIL import Image, ImageDraw, ImageFont


# =========================================================
# 1. CONFIGURATION
# =========================================================

URDF = Path.home() / "tm5_slam/models/tm5-900_fixed.urdf"

DT = 1 / 240
RNG = random.Random(21)

TARGETS = []
LEAF_REGIONS = []
HARD_IDS = []
RIGID_SEGMENTS = []
ROBOT_LOGOS = []
LABEL_IDS = []

FRAME_X = 0.60

STEM = [0.32, 0.55, 0.18, 1]
METAL = [0.55, 0.59, 0.62, 1]
WIRE = [0.43, 0.47, 0.48, 1]
TRAINING_LINE = [0.58, 0.60, 0.44, 1]

ROBOT_COLOR = [0.82, 0.84, 0.86, 1]

LOGO_TEXT = "NTU LCL | Hikaru"
LOGO_COLOR = [0.025, 0.075, 0.21, 1]
LOGO_OFFSET = 0.0012

LEAF_COLORS = [
    [0.17, 0.46, 0.085, 1],
    [0.23, 0.57, 0.12, 1],
    [0.28, 0.64, 0.15, 1],
    [0.34, 0.69, 0.19, 1]
]


# =========================================================
# 2. BASIC GEOMETRY
# =========================================================

def unit(v):

    v = np.asarray(v, dtype=float)

    return v / max(np.linalg.norm(v), 1e-12)


def box(pos, half, color, collision=True):

    visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half,
        rgbaColor=color
    )

    col = -1

    if collision:

        col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half
        )

    return p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=visual,
        baseCollisionShapeIndex=col,
        basePosition=pos
    )


def rod(a, b, radius, color=STEM, rigid=False):

    a = np.asarray(a, float)
    b = np.asarray(b, float)

    vector = b-a
    length = float(np.linalg.norm(vector))

    if length < 1e-8:
        return -1

    direction = vector / length
    axis = np.cross([0, 0, 1], direction)

    dot = float(np.clip(direction[2], -1, 1))

    if np.linalg.norm(axis) < 1e-8:

        orientation = p.getQuaternionFromEuler([
            0 if dot > 0 else math.pi,
            0,
            0
        ])

    else:

        orientation = p.getQuaternionFromAxisAngle(
            unit(axis).tolist(),
            math.acos(dot)
        )

    visual = p.createVisualShape(
        p.GEOM_CYLINDER,
        radius=radius,
        length=length,
        rgbaColor=color
    )

    col = -1

    if rigid:

        col = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=radius,
            height=length
        )

    body = p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=visual,
        baseCollisionShapeIndex=col,
        basePosition=((a+b)/2).tolist(),
        baseOrientation=orientation
    )

    if rigid:

        HARD_IDS.append(body)

        RIGID_SEGMENTS.append({
            "id": body,
            "a": a,
            "b": b,
            "radius": radius
        })

    return body


def mesh(vertices, faces, color,
         specular=(0.06, 0.08, 0.04)):

    visual = p.createVisualShape(
        p.GEOM_MESH,
        vertices=np.asarray(vertices).tolist(),
        indices=np.asarray(
            faces, dtype=int
        ).ravel().tolist(),
        rgbaColor=color,
        specularColor=specular
    )

    return p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=visual,
        baseCollisionShapeIndex=-1
    )


# =========================================================
# 3. GEOMETRIC DISTANCE
# =========================================================

def point_segment(point, a, b):

    point = np.asarray(point, float)
    a = np.asarray(a, float)
    b = np.asarray(b, float)

    ab = b-a

    t = np.clip(
        np.dot(point-a, ab)
        / max(np.dot(ab, ab), 1e-12),
        0,
        1
    )

    nearest = a+t*ab

    return np.linalg.norm(point-nearest)


def fruit_clearance(center, radius):

    return min(
        point_segment(
            center,
            segment["a"],
            segment["b"]
        )
        - 1.05*radius
        - segment["radius"]
        for segment in RIGID_SEGMENTS
    )


# =========================================================
# 4. REALISTIC TOMATO LEAFLET
# =========================================================

def leaflet(
    base,
    direction,
    side,
    length=0.10,
    width=0.055,
    droop=0.008
):

    base = np.asarray(base, float)

    d = unit(direction)

    s = np.asarray(side, float)
    s = unit(s-d*np.dot(s, d))

    normal = np.cross(d, s)

    phase = RNG.uniform(0, 2*math.pi)
    asymmetry = RNG.uniform(-0.12, 0.12)

    def surface(t, u):

        profile = max(
            0, math.sin(math.pi*t)
        )**0.75

        # Irregular tomato leaf edge
        serration = (
            1
            + 0.21*math.cos(16*math.pi*t)
            + 0.12*math.sin(6*math.pi*t)
        )

        half_width = (
            width*0.5
            * profile
            * serration
            * (1+asymmetry*u)
        )

        # Natural curved surface
        curvature = (
            0.0055*profile*(1-u*u)
            + 0.0018
            * profile
            * math.sin(5*math.pi*t+phase)
            * u*u
        )

        return (
            base
            + d*length*t
            + s*half_width*u
            + normal*curvature
            + np.array([
                0, 0, -droop*t*t
            ])
        )

    rows = 28
    cols = 5

    vertices = np.array([
        surface(
            i/rows,
            -1+2*j/(cols-1)
        )
        for i in range(rows+1)
        for j in range(cols)
    ])

    faces = []

    for i in range(rows):

        for j in range(cols-1):

            a = i*cols+j
            b = a+cols

            faces.extend([
                (a, a+1, b),
                (a+1, b+1, b)
            ])

    faces = np.asarray(faces)

    color = RNG.choice(
        LEAF_COLORS
    ).copy()

    leaf_id = mesh(
        vertices,
        np.concatenate([
            faces,
            faces[:, ::-1]
        ]),
        color
    )

    # -----------------------------------------------------
    # Leaf veins
    # -----------------------------------------------------

    vv = []
    ff = []

    def vein(points, thickness):

        for a, b in zip(
            points[:-1], points[1:]
        ):

            a = np.asarray(a)+normal*0.0007
            b = np.asarray(b)+normal*0.0007

            across = np.cross(
                normal, b-a
            )

            norm = np.linalg.norm(across)

            if norm < 1e-9:
                continue

            across *= thickness/norm

            k = len(vv)

            vv.extend([
                a-across,
                a+across,
                b-across,
                b+across
            ])

            ff.extend([
                (k, k+1, k+2),
                (k+1, k+3, k+2),
                (k+2, k+1, k),
                (k+2, k+3, k+1)
            ])

    # Main vein
    vein(
        [
            surface(t, 0)
            for t in np.linspace(
                0.03, 0.97, 14
            )
        ],
        0.00045
    )

    # Lateral veins
    for t in [
        0.18, 0.33, 0.48,
        0.63, 0.76
    ]:

        for sign in [-1, 1]:

            vein(
                [
                    surface(
                        t+0.09*u,
                        sign*0.85*u
                    )
                    for u in np.linspace(
                        0, 1, 4
                    )
                ],
                0.00019
            )

    if vv:

        mesh(
            vv,
            ff,
            [
                min(1, color[0]+0.10),
                min(1, color[1]+0.08),
                min(1, color[2]+0.05),
                1
            ]
        )

    # Geometry for future MPC
    LEAF_REGIONS.append({
        "id": leaf_id,
        "center": surface(
            0.5, 0
        ).tolist(),
        "radius": length*0.48,
        "length": length,
        "width": width,
        "vertices": vertices,
        "indices": faces,
        "stiffness": 20.0
    })


# =========================================================
# 5. THREE-DIMENSIONAL COMPOUND LEAF
# =========================================================

def compound(base, angle, length=0.20):

    base = np.asarray(base, float)

    d = np.array([
        math.cos(angle),
        math.sin(angle),
        0
    ])

    # Natural variation in growth direction
    rise = RNG.uniform(-0.32, 0.55)

    def rachis(t):

        return (
            base
            + d*length*t
            + np.array([
                0,
                0,
                length*(
                    rise*t
                    + 0.14*math.sin(math.pi*t)
                )
            ])
        )

    points = [
        rachis(t)
        for t in np.linspace(0, 1, 6)
    ]

    for a, b in zip(
        points[:-1], points[1:]
    ):

        rod(a, b, 0.0017)

    # Three pairs of lateral leaflets
    for t, scale in [
        (0.24, 0.80),
        (0.47, 1.00),
        (0.70, 0.80)
    ]:

        for sign in [-1, 1]:

            a = angle+sign*RNG.uniform(
                0.75, 1.15
            )

            direction = unit([
                math.cos(a),
                math.sin(a),
                RNG.uniform(-0.65, 0.65)
            ])

            side = np.array([
                -math.sin(a),
                math.cos(a),
                0
            ])

            # Leaf roll angle
            roll = RNG.uniform(
                -0.65, 0.65
            )

            side = (
                side*math.cos(roll)
                + np.cross(
                    direction, side
                )*math.sin(roll)
            )

            leaflet(
                rachis(t),
                direction,
                side,
                length*0.52*scale,
                length*0.34*scale,
                RNG.uniform(0.004, 0.014)
            )

    # Terminal leaflet
    leaflet(
        rachis(0.92),
        d+[0, 0, rise],
        [-d[1], d[0], 0],
        length*0.48,
        length*0.32,
        0.009
    )


# =========================================================
# 6. BEEFSTEAK TOMATO FRUIT
# =========================================================

def tomato(center, radius, name, case):

    c = np.asarray(center, float)

    clearance = fruit_clearance(
        c, radius
    )

    if clearance < 0.005:

        raise RuntimeError(
            f"Target {name}: "
            "Fruit intersects support structure"
        )

    vertices = []
    faces = []

    rings = 20
    segments = 36

    for i in range(rings+1):

        theta = math.pi*i/rings

        for j in range(segments):

            phi = 2*math.pi*j/segments

            rr = radius*(
                1
                + 0.035
                * math.cos(7*phi)
                * math.sin(theta)**2
            )

            vertices.append(
                c+[
                    rr*math.sin(theta)*math.cos(phi),
                    rr*math.sin(theta)*math.sin(phi),
                    0.86*radius*math.cos(theta)
                ]
            )

    for i in range(rings):

        for j in range(segments):

            a = i*segments+j

            b = (
                i*segments
                + (j+1)%segments
            )

            faces.extend([
                (a, a+segments, b),
                (b, a+segments, b+segments)
            ])

    fruit_id = mesh(
        vertices,
        faces,
        [0.94, 0.13, 0.045, 1],
        specular=(0.25, 0.17, 0.12)
    )

    # Green star-shaped calyx
    top = c+[0, 0, 0.85*radius]

    vv = []
    ff = []

    for j in range(6):

        angle = 2*math.pi*j/6

        d = np.array([
            math.cos(angle),
            math.sin(angle),
            0
        ])

        s = np.array([
            -d[1],
            d[0],
            0
        ])

        k = len(vv)

        vv.extend([
            top,
            top+d*radius*0.35
                + s*radius*0.12,
            top+d*radius*0.88
                + [0, 0, -0.007],
            top+d*radius*0.35
                - s*radius*0.12
        ])

        ff.extend([
            (k, k+1, k+2),
            (k, k+2, k+3),
            (k+2, k+1, k),
            (k+3, k+2, k)
        ])

    mesh(
        vv,
        ff,
        [0.22, 0.47, 0.10, 1]
    )

    stem_tip = top+[0, 0, 0.018]

    rod(
        top,
        stem_tip,
        0.0022
    )

    TARGETS.append({
        "name": name,
        "case": case,
        "id": fruit_id,
        "center": c.tolist(),
        "radius": radius,
        "approach": (
            c+[-radius-0.045, 0, 0]
        ).tolist(),
        "frame_clearance": float(clearance)
    })

    return stem_tip


# =========================================================
# 7. NATURAL PLANT STRUCTURE
# =========================================================

def trunk(y, z):

    return np.array([
        0.755+0.009*math.sin(9*z+y),
        y+0.007*math.sin(7*z),
        z
    ])


def plant(y):

    points = [
        trunk(y, z)
        for z in np.linspace(
            0.16, 1.09, 25
        )
    ]

    # Curved main stem
    for a, b in zip(
        points[:-1], points[1:]
    ):

        rod(a, b, 0.0045)

    sign = -1 if y < 0 else 1

    # Fifteen compound leaves per plant
    for i, z in enumerate(
        np.linspace(0.23, 1.04, 15)
    ):

        angle = sign*[
            0.70,
            -0.75,
            1.05,
            -1.05,
            0.35
        ][i%5]

        length = (
            0.19
            if z < 0.35 or z > 0.91
            else 0.24
        )

        compound(
            trunk(y, z),
            angle,
            length
        )

    # Five lateral branches per plant
    for i, z in enumerate([
        0.32,
        0.50,
        0.67,
        0.88,
        1.03
    ]):

        start = trunk(y, z)

        end = start+np.array([
            0.045,
            sign*(
                0.065 if i%2 == 0
                else -0.055
            ),
            0.045
        ])

        rod(
            start,
            end,
            0.0025
        )

        compound(
            end,
            sign*(
                0.95 if i%2 == 0
                else -0.95
            ),
            0.19
        )

    # Small ties attaching the plant
    # to its vertical training line
    for z in [
        0.31,
        0.55,
        0.79,
        0.99
    ]:

        a = trunk(y, z)

        b = np.array([
            0.765,
            y+0.017,
            z
        ])

        rod(
            a,
            b,
            0.001,
            TRAINING_LINE
        )

    # Connection to horizontal support wires
    # Fruit-aware support tie generation
    for z in [0.46, 0.81]:

        b = np.array([FRAME_X, y, z])

        found = False

        for offset in [
            0.0, 0.03, -0.03,
            0.06, -0.06,
            0.09, -0.09,
            0.12, -0.12,
            0.15, -0.15
        ]:

            a = trunk(y, z+offset)

            if fruit_safe_segment(a,b,0.001):

                rod(a,b,0.001,TRAINING_LINE)

                SCENE_V10_STATS["ties_created"] += 1

                if abs(offset)>1e-9:

                    SCENE_V10_STATS["ties_adjusted"] += 1

                found = True
                break

        if not found:

            SCENE_V10_STATS["ties_skipped"] += 1


# =========================================================
# 8. FRUIT ATTACHMENT
# =========================================================

def attach(center, radius, y, name, case):

    c = np.asarray(center, float)

    stem_tip = tomato(
        c,
        radius,
        name,
        case
    )

    a = trunk(
        y,
        c[2]+0.105
    )

    b = np.array([
        (a[0]+c[0])/2,
        c[1],
        c[2]+0.09
    ])

    rod(a, b, 0.0025)
    rod(b, stem_tip, 0.0018)


# =========================================================
# 9. CONTROLLED PARTIAL LEAF OCCLUSION
# =========================================================

def occluding_leaf(center, y, x):

    c = np.asarray(center, float)

    joint = trunk(
        y,
        c[2]+0.13
    )

    start = np.array([
        x,
        c[1]-0.095,
        c[2]+0.035
    ])

    bend = start+[
        0, -0.022, 0.045
    ]

    rod(joint, bend, 0.002)
    rod(bend, start, 0.0017)

    def rachis(t):

        return start+np.array([
            0,
            0.105*t,
            -0.006*t
        ])

    points = [
        rachis(t)
        for t in np.linspace(0, 1, 5)
    ]

    for a, b in zip(
        points[:-1], points[1:]
    ):

        rod(a, b, 0.0016)

    # Controlled partial occlusion
    for t in [
        0.18,
        0.43,
        0.68
    ]:

        leaflet(
            rachis(t),
            [0, 0.65, 0.76],
            [0, -0.76, 0.65],
            0.062,
            0.036,
            0.003
        )

        leaflet(
            rachis(t),
            [0, 0.72, -0.69],
            [0, 0.69, 0.72],
            0.044,
            0.029,
            0.003
        )

    leaflet(
        rachis(0.82),
        [0, 1, -0.15],
        [0, 0.15, 1],
        0.047,
        0.033,
        0.003
    )


# =========================================================
# 10. GROUND AND PLANTING BED
# =========================================================

def create_ground():

    ground = box(
        [0.35, 0, -0.035],
        [1.10, 0.82, 0.035],
        [0.77, 0.78, 0.75, 1]
    )

    HARD_IDS.append(ground)

    # Planting bed
    bed = box(
        [0.77, 0, 0.075],
        [0.23, 0.40, 0.075],
        [0.32, 0.27, 0.21, 1]
    )

    HARD_IDS.append(bed)

    # Dark soil
    box(
        [0.77, 0, 0.154],
        [0.217, 0.387, 0.006],
        [0.21, 0.14, 0.075, 1],
        False
    )

    # Thin planter edges
    for y in [-0.396, 0.396]:

        box(
            [0.77, y, 0.155],
            [0.23, 0.004, 0.009],
            [0.27, 0.23, 0.18, 1],
            False
        )

    for x in [0.544, 0.996]:

        box(
            [x, 0, 0.155],
            [0.004, 0.40, 0.009],
            [0.27, 0.23, 0.18, 1],
            False
        )


# =========================================================
# 11. NATURAL AGRICULTURAL WIRE TRELLIS
# =========================================================

def create_trellis():

    # No dense rectangular metal grid.
    # Only slender posts, two steel wires
    # and vertical plant-training lines.

    y_min = -0.37
    y_max = 0.37

    z_bottom = 0.15
    z_top = 1.16

    # -----------------------------------------------------
    # Side support posts
    # Diameter: 8 mm
    # -----------------------------------------------------

    for y in [y_min, y_max]:

        rod(
            [FRAME_X, y, z_bottom],
            [FRAME_X, y, z_top],
            0.004,
            METAL,
            rigid=True
        )

    # -----------------------------------------------------
    # Top support rail
    # Diameter: 8 mm
    # -----------------------------------------------------

    rod(
        [FRAME_X, y_min, z_top],
        [FRAME_X, y_max, z_top],
        0.004,
        METAL,
        rigid=True
    )

    # -----------------------------------------------------
    # Horizontal steel support wires
    # Diameter: 3 mm
    #
    # Lower wire provides partial rigid
    # occlusion for targets C and D.
    # -----------------------------------------------------

    for z in [0.46, 0.81]:

        rod(
            [FRAME_X, y_min, z],
            [FRAME_X, y_max, z],
            0.0015,
            WIRE,
            rigid=True
        )

    # -----------------------------------------------------
    # Rear overhead support
    # -----------------------------------------------------

    rod(
        [0.765, y_min, z_top],
        [0.765, y_max, z_top],
        0.003,
        METAL,
        rigid=True
    )

    # Small top connectors
    for y in [y_min, y_max]:

        rod(
            [FRAME_X, y, z_top],
            [0.765, y, z_top],
            0.003,
            METAL,
            rigid=True
        )

    # -----------------------------------------------------
    # Vertical training lines
    # Diameter: 2 mm
    #
    # Positioned alongside the plant stems.
    # They are visual-only in this version.
    # -----------------------------------------------------

    for y in [-0.20, 0.20]:

        rod(
            [0.765, y+0.017, 0.16],
            [0.765, y+0.017, z_top],
            0.001,
            TRAINING_LINE,
            rigid=False
        )


# =========================================================
# 12. FOUR EXPERIMENTAL TARGETS
# =========================================================

def create_targets():

    a = [0.51, -0.20, 0.72]
    b = [0.51,  0.20, 0.72]
    c = [0.70, -0.20, 0.46]
    d = [0.70,  0.20, 0.46]

    # A: No occlusion
    attach(
        a,
        0.037,
        -0.20,
        "A",
        "No Occlusion"
    )

    # B: Leaf occlusion
    attach(
        b,
        0.037,
        0.20,
        "B",
        "Leaf Occlusion"
    )

    occluding_leaf(
        b,
        0.20,
        0.425
    )

    # C: Leaf and rigid occlusion
    attach(
        c,
        0.038,
        -0.20,
        "C",
        "Leaf + Rigid Occlusion"
    )

    occluding_leaf(
        c,
        -0.20,
        0.54
    )

    # D: Rigid occlusion
    attach(
        d,
        0.038,
        0.20,
        "D",
        "Rigid Occlusion"
    )


# =========================================================
# 13. BUILD SCENE
# =========================================================


# =====================================================
# V10: FRUIT-AWARE PLANT GENERATION
# =====================================================

FRUIT_LAYOUT_V10 = [([0.51, -0.2, 0.72], 0.037), ([0.51, 0.2, 0.72], 0.037), ([0.7, -0.2, 0.46], 0.038), ([0.7, 0.2, 0.46], 0.038)]

FRUIT_GENERATION_GAP = 0.003

SCENE_V10_STATS = {
    "ties_created":0,
    "ties_adjusted":0,
    "ties_skipped":0,
    "rods_checked":0,
    "rods_rejected":0,
    "leaves_checked":0,
    "leaves_rejected":0
}


def fruit_safe_segment(a,b,radius):

    for center,r in FRUIT_LAYOUT_V10:

        center = np.asarray(center,float)

        required = (
            1.05*r
            +radius
            +FRUIT_GENERATION_GAP
        )

        distance = point_segment(
            center,a,b
        )

        if distance < required:
            return False

    return True


_original_rod_v10 = rod


def rod(a,b,radius,color=STEM,rigid=False):

    import sys

    caller = sys._getframe(1).f_code.co_name

    # Preserve the actual fruit attachment.
    # Reject inconsistent structural geometry.

    if caller not in ("tomato","attach"):

        SCENE_V10_STATS["rods_checked"] += 1

        if not fruit_safe_segment(a,b,radius):

            if rigid:

                raise RuntimeError(
                    "Rigid structure intersects fruit"
                )

            SCENE_V10_STATS["rods_rejected"] += 1

            return None

    return _original_rod_v10(
        a,b,radius,color,rigid
    )


_original_leaflet_v10 = leaflet


def leaflet(
    base,
    direction,
    side,
    length=0.10,
    width=0.055,
    droop=0.008
):

    global mesh

    original_mesh = mesh

    created = []

    start_count = len(LEAF_REGIONS)

    # Capture the exact generated meshes,
    # without changing their random shape.

    captured = []

    def capture_mesh(
        vertices,
        faces,
        color,
        specular=(0.06,0.08,0.04)
    ):

        vertices = np.asarray(
            vertices,float
        )

        faces = np.asarray(
            faces,int
        ).reshape(-1,3)

        captured.append((
            vertices.copy(),
            faces.copy()
        ))

        body = original_mesh(
            vertices,faces,color,specular
        )

        created.append(body)

        return body

    mesh = capture_mesh

    try:

        result = _original_leaflet_v10(
            base,
            direction,
            side,
            length,
            width,
            droop
        )

    finally:

        mesh = original_mesh

    SCENE_V10_STATS["leaves_checked"] += 1

    valid = True

    # Conservative triangle-centre bound:
    # if the triangle bounding sphere is
    # separated from every fruit, it is safe.

    for vertices,faces in captured:

        tri = vertices[faces]

        mid = tri.mean(axis=1)

        extent = np.linalg.norm(
            tri-mid[:,None,:],
            axis=2
        ).max(axis=1)

        for center,r in FRUIT_LAYOUT_V10:

            center = np.asarray(center)

            d = np.linalg.norm(
                mid-center,
                axis=1
            )

            if np.any(
                d-extent
                <1.05*r+FRUIT_GENERATION_GAP
            ):

                valid = False
                break

        if not valid:
            break

    if not valid:

        for body in created:
            p.removeBody(body)

        del LEAF_REGIONS[start_count:]

        SCENE_V10_STATS["leaves_rejected"] += 1

        return None

    return result


def scene():

    for key in SCENE_V10_STATS:
        SCENE_V10_STATS[key] = 0

    TARGETS.clear()
    LEAF_REGIONS.clear()
    HARD_IDS.clear()
    RIGID_SEGMENTS.clear()

    RNG.seed(21)

    create_ground()
    create_trellis()

    plant(-0.20)
    plant(0.20)

    create_targets()


# =========================================================
# 14. VISIBILITY VALIDATION
# =========================================================

def visibility(target):

    c = np.asarray(target["center"])
    r = target["radius"]

    yy, zz = np.meshgrid(
        np.linspace(-1, 1, 91),
        np.linspace(-1, 1, 91)
    )

    inside = yy**2+zz**2 <= 1

    samples = np.column_stack([
        c[1]+r*yy[inside],
        c[2]+0.86*r*zz[inside]
    ])

    front = c[0]-r*np.sqrt(
        np.maximum(
            0,
            1-yy[inside]**2-zz[inside]**2
        )
    )

    rigid = np.zeros(
        len(front),
        dtype=bool
    )

    leaf = rigid.copy()

    # -----------------------------------------------------
    # Rigid support projection
    # -----------------------------------------------------

    for seg in RIGID_SEGMENTS:

        a = seg["a"]
        b = seg["b"]
        rad = seg["radius"]

        # Y-Z projected segment
        d = b[1:]-a[1:]

        t = np.clip(
            (samples-a[1:]) @ d
            / max(np.dot(d, d), 1e-12),
            0,
            1
        )

        nearest = (
            a[1:]+t[:, None]*d
        )

        dist = np.linalg.norm(
            samples-nearest,
            axis=1
        )

        segment_x = (
            a[0]+t*(b[0]-a[0])
        )

        rigid |= (
            (dist <= rad)
            & (segment_x+rad < front)
        )

    # -----------------------------------------------------
    # Leaf mesh projection
    # -----------------------------------------------------

    for region in LEAF_REGIONS:

        v = region["vertices"]

        lo = v.min(axis=0)
        hi = v.max(axis=0)

        if lo[0] >= c[0]:
            continue

        ids = np.where(
            np.all(
                (samples >= lo[1:])
                & (samples <= hi[1:]),
                axis=1
            )
        )[0]

        if not len(ids):
            continue

        for tri in region["indices"]:

            a, b, d = v[tri]

            mat = np.column_stack([
                b[1:]-a[1:],
                d[1:]-a[1:]
            ])

            if abs(
                np.linalg.det(mat)
            ) < 1e-12:

                continue

            uv = (
                samples[ids]-a[1:]
            ) @ np.linalg.inv(mat).T

            u, w = uv.T

            hit_x = (
                a[0]
                + u*(b[0]-a[0])
                + w*(d[0]-a[0])
            )

            hit = (
                (u >= 0)
                & (w >= 0)
                & (u+w <= 1)
                & (hit_x < front[ids])
            )

            leaf[ids[hit]] = True

    return {
        "rigid": float(rigid.mean()),
        "leaf": float(leaf.mean()),
        "overlap": float(
            (rigid & leaf).mean()
        ),
        "visible": float(
            1-(rigid | leaf).mean()
        )
    }


def report():

    print("\n===== SCENE VALIDATION =====")

    expected = {
        "A": (False, False),
        "B": (False, True),
        "C": (True, True),
        "D": (True, False)
    }

    for target in TARGETS:

        v = visibility(target)

        target["visibility"] = v

        detected = (
            v["rigid"] > 0.005,
            v["leaf"] > 0.005
        )

        valid = (
            detected == expected[target["name"]]
            and v["visible"] >= 0.30
        )

        print(
            f"\nTarget {target['name']}: "
            f"{target['case']}"
        )

        print(
            "Center:",
            np.round(target["center"], 4)
        )

        print(
            f"Rigid occlusion: "
            f"{v['rigid']:.1%}"
        )

        print(
            f"Leaf occlusion: "
            f"{v['leaf']:.1%}"
        )

        print(
            f"Visible area: "
            f"{v['visible']:.1%}"
        )

        print(
            f"Support clearance: "
            f"{target['frame_clearance']*1000:.1f} mm"
        )

        print(
            "Validation:",
            "PASS" if valid else "CHECK"
        )

    print(
        "\nLeaf regions:",
        len(LEAF_REGIONS)
    )

    print(
        "Rigid segments:",
        len(RIGID_SEGMENTS)
    )

    print(
        "Hard objects:",
        len(HARD_IDS)
    )

    print("============================")


# =========================================================
# 15. LOAD TM5-900
# =========================================================

def load_robot():

    if not URDF.is_file():

        raise FileNotFoundError(
            f"URDF not found: {URDF}"
        )

    robot = p.loadURDF(
        str(URDF),
        basePosition=[0, 0, 0],
        useFixedBase=True
    )

    joints = [
        i
        for i in range(
            p.getNumJoints(robot)
        )
        if p.getJointInfo(robot, i)[2]
        == p.JOINT_REVOLUTE
    ]

    if len(joints) != 6:

        raise RuntimeError(
            f"Expected six joints: {joints}"
        )

    flange = next(
        (
            i
            for i in range(
                p.getNumJoints(robot)
            )
            if p.getJointInfo(robot, i)[12]
            == b"flange"
        ),
        None
    )

    if flange is None:

        raise RuntimeError(
            "Flange link not found"
        )

    # Silver-grey painted finish
    for link in range(
        -1, p.getNumJoints(robot)
    ):

        color = (
            ROBOT_COLOR
            if link >= 0
            else [0.28, 0.31, 0.34, 1]
        )

        p.changeVisualShape(
            robot,
            link,
            rgbaColor=color,
            specularColor=[
                0.22, 0.22, 0.22
            ]
        )

    # Initial joint configuration
    q = np.radians([
        0,
        -45,
        90,
        0,
        45,
        0
    ])

    for j, value in zip(joints, q):

        p.resetJointState(
            robot,
            j,
            float(value)
        )

    p.setJointMotorControlArray(
        robot,
        joints,
        p.POSITION_CONTROL,
        targetPositions=q.tolist(),
        forces=[150]*6
    )

    print("Robot joints:", joints)
    print("Flange:", flange)

    return robot, joints, flange


# =========================================================
# 16. NTU LCL TEXT MASK
# =========================================================

def create_text_mask():

    font = None

    font_paths = [
        "/usr/share/fonts/truetype/dejavu/"
        "DejaVuSans-Bold.ttf",

        "/usr/share/fonts/truetype/liberation2/"
        "LiberationSans-Bold.ttf"
    ]

    for path in font_paths:

        if Path(path).is_file():

            font = ImageFont.truetype(
                path, 100
            )

            break

    if font is None:

        font = ImageFont.load_default()

    left, top, right, bottom = font.getbbox(
        LOGO_TEXT
    )

    image = Image.new(
        "L",
        (
            right-left+8,
            bottom-top+8
        ),
        0
    )

    draw = ImageDraw.Draw(image)

    draw.text(
        (4-left, 4-top),
        LOGO_TEXT,
        font=font,
        fill=255
    )

    image = image.crop(
        image.getbbox()
    )

    width = 180

    height = max(
        10,
        round(
            image.height
            * width/image.width
        )
    )

    image = image.resize(
        (width, height),
        Image.Resampling.LANCZOS
    )

    return np.asarray(image) > 110


# =========================================================
# 17. READ ROBOT SHELL MESH
# =========================================================

def rotation_matrix(quaternion):

    return np.array(
        p.getMatrixFromQuaternion(
            quaternion
        )
    ).reshape(3, 3)


def read_visual_mesh(visual_data):

    scale = np.asarray(
        visual_data[3],
        float
    )

    filename = visual_data[4]

    if isinstance(filename, bytes):

        filename = filename.decode()

    path = Path(filename)

    if not path.is_absolute():

        path = URDF.parent/path

    if not path.is_file():

        return None

    model = trimesh.load(
        str(path),
        force="mesh",
        process=False
    )

    if not isinstance(
        model,
        trimesh.Trimesh
    ):

        return None

    if len(model.vertices) == 0:

        return None

    vertices = (
        np.asarray(model.vertices)
        * scale
    )

    local_pos = np.asarray(
        visual_data[5],
        float
    )

    local_rot = rotation_matrix(
        visual_data[6]
    )

    vertices = (
        vertices @ local_rot.T
        + local_pos
    )

    return trimesh.Trimesh(
        vertices=vertices,
        faces=model.faces,
        process=False
    )


# =========================================================
# 18. MATTE PAINTED NTU LCL LOGO
# =========================================================

def project_logo(
    robot,
    camera_eye,
    screen_right,
    preferred_link=None
):

    candidates = []

    for data in p.getVisualShapeData(robot):

        link = data[1]

        if link not in [2, 3, 4]:
            continue

        if preferred_link is not None:

            if link != preferred_link:
                continue

        if data[2] != p.GEOM_MESH:
            continue

        try:

            model = read_visual_mesh(data)

        except Exception:

            continue

        if model is None:
            continue

        vertices = np.asarray(
            model.vertices
        )

        center = (
            vertices.max(axis=0)
            + vertices.min(axis=0)
        )/2

        _, _, vh = np.linalg.svd(
            vertices-center,
            full_matrices=False
        )

        axis = vh[0]

        span = np.ptp(
            (vertices-center) @ axis
        )

        candidates.append({
            "link": link,
            "model": model,
            "center": center,
            "axis": axis,
            "span": span
        })

    candidates.sort(
        key=lambda item: item["span"],
        reverse=True
    )

    mask = create_text_mask()

    rows, cols = mask.shape

    for item in candidates:

        link = item["link"]
        model = item["model"]
        center = item["center"]

        u = item["axis"].copy()

        state = p.getLinkState(
            robot,
            link,
            computeForwardKinematics=True
        )

        link_pos = np.asarray(
            state[4],
            float
        )

        link_orn = state[5]

        rot = rotation_matrix(
            link_orn
        )

        eye_local = rot.T @ (
            camera_eye-link_pos
        )

        right_local = rot.T @ screen_right

        if np.dot(u, right_local) < 0:

            u = -u

        normal = eye_local-center

        normal -= u*np.dot(
            normal, u
        )

        if np.linalg.norm(normal) < 1e-8:

            continue

        normal = unit(normal)
        v = unit(np.cross(normal, u))

        vertices = np.asarray(
            model.vertices
        )

        horizontal = (
            vertices-center
        ) @ u

        vertical = (
            vertices-center
        ) @ v

        logo_width = min(
            0.21,
            0.80*np.ptp(horizontal)
        )

        logo_height = (
            logo_width*rows/cols
        )

        max_height = (
            0.58*np.ptp(vertical)
        )

        if logo_height > max_height:

            factor = (
                max_height/logo_height
            )

            logo_width *= factor
            logo_height *= factor

        if logo_width < 0.025:

            continue

        # Projection grid
        xs = np.linspace(
            -logo_width/2,
            logo_width/2,
            cols+1
        )

        ys = np.linspace(
            logo_height/2,
            -logo_height/2,
            rows+1
        )

        xx, yy = np.meshgrid(xs, ys)

        depth = (
            np.linalg.norm(model.extents)
            + 0.05
        )

        origins = (
            center
            + xx.ravel()[:, None]*u
            + yy.ravel()[:, None]*v
            + normal*depth
        )

        directions = np.tile(
            -normal,
            (len(origins), 1)
        )

        hits = np.full(
            (len(origins), 3),
            np.nan
        )

        # Process in batches to reduce memory use
        batch_size = 512

        for start in range(
            0,
            len(origins),
            batch_size
        ):

            end = min(
                start+batch_size,
                len(origins)
            )

            locations, ray_ids, _ = (
                model.ray.intersects_location(
                    ray_origins=origins[start:end],
                    ray_directions=directions[start:end],
                    multiple_hits=False
                )
            )

            hits[start+ray_ids] = (
                locations
                + normal*LOGO_OFFSET
            )

        logo_vertices = []
        logo_faces = []

        covered = 0
        total = int(mask.sum())

        for row in range(rows):

            for col in range(cols):

                if not mask[row, col]:
                    continue

                a = row*(cols+1)+col

                ids = [
                    a,
                    a+1,
                    a+cols+2,
                    a+cols+1
                ]

                quad = hits[ids]

                if not np.isfinite(quad).all():

                    continue

                edges = (
                    np.roll(quad, -1, axis=0)
                    - quad
                )

                if np.max(
                    np.linalg.norm(
                        edges, axis=1
                    )
                ) > 0.005:

                    continue

                k = len(logo_vertices)

                logo_vertices.extend(
                    quad.tolist()
                )

                logo_faces.extend([
                    (k, k+1, k+2),
                    (k, k+2, k+3),
                    (k+2, k+1, k),
                    (k+3, k+2, k)
                ])

                covered += 1

        coverage = (
            covered/max(total, 1)
        )

        if coverage < 0.90:

            continue

        logo_body = mesh(
            logo_vertices,
            logo_faces,
            LOGO_COLOR,
            specular=(
                0.025,
                0.025,
                0.035
            )
        )

        p.resetBasePositionAndOrientation(
            logo_body,
            link_pos.tolist(),
            link_orn
        )

        ROBOT_LOGOS.append({
            "body": logo_body,
            "robot": robot,
            "link": link
        })

        print(
            f"Painted logo: {LOGO_TEXT}"
        )

        print(
            f"Logo link: {link}"
        )

        print(
            f"Logo width: "
            f"{logo_width*1000:.1f} mm"
        )

        print(
            f"Surface coverage: "
            f"{coverage:.1%}"
        )

        return logo_body

    print(
        "Logo warning: "
        "No suitable surface found."
    )

    return None


def update_robot_logos():

    for logo in ROBOT_LOGOS:

        state = p.getLinkState(
            logo["robot"],
            logo["link"],
            computeForwardKinematics=True
        )

        p.resetBasePositionAndOrientation(
            logo["body"],
            state[4],
            state[5]
        )


# =========================================================
# 19. CAMERA
# =========================================================

def setup_camera(args):

    p.resetDebugVisualizerCamera(
        cameraDistance=args.distance,
        cameraYaw=args.yaw,
        cameraPitch=args.pitch,
        cameraTargetPosition=[
            0.43,
            0,
            0.63
        ]
    )


def camera_geometry():

    camera = p.getDebugVisualizerCamera()

    view = np.asarray(
        camera[2]
    ).reshape(
        4, 4,
        order="F"
    )

    projection = np.asarray(
        camera[3]
    ).reshape(
        4, 4,
        order="F"
    )

    inverse_view = np.linalg.inv(view)

    eye = inverse_view[:3, 3]
    right = inverse_view[:3, 0]

    return (
        eye,
        right,
        projection @ view
    )


# =========================================================
# 20. ENGLISH SCREEN-RELATIVE LABELS
# =========================================================

def labels():

    for item in LABEL_IDS:

        p.removeUserDebugItem(item)

    LABEL_IDS.clear()

    _, _, vp = camera_geometry()

    inverse = np.linalg.inv(vp)

    def world(x, y, depth):

        value = inverse @ np.array([
            2*x-1,
            1-2*y,
            depth,
            1
        ])

        return (
            value[:3]/value[3]
        ).tolist()

    names = {
        "A": "A: Clear",
        "B": "B: Leaf",
        "C": "C: Leaf + Rigid",
        "D": "D: Rigid"
    }

    positions = {
        "A": (0.05, 0.055),
        "B": (0.58, 0.055),
        "C": (0.05, 0.115),
        "D": (0.58, 0.115)
    }

    for target in TARGETS:

        c = np.asarray(
            target["center"]
        )

        clip = vp @ np.r_[c, 1]

        if clip[3] <= 0:

            continue

        depth = float(
            clip[2]/clip[3]
        )

        x, y = positions[
            target["name"]
        ]

        end = world(
            x, y, depth
        )

        line = p.addUserDebugLine(
            c.tolist(),
            end,
            lineColorRGB=[
                0.38, 0.43, 0.46
            ],
            lineWidth=1.0
        )

        text = p.addUserDebugText(
            names[target["name"]],
            end,
            textColorRGB=[
                0.08, 0.12, 0.17
            ],
            textSize=0.85
        )

        LABEL_IDS.extend([
            line,
            text
        ])


# =========================================================
# 21. MAIN SIMULATION
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--direct",
        action="store_true"
    )

    parser.add_argument(
        "--labels",
        action="store_true"
    )

    parser.add_argument(
        "--shadows",
        action="store_true"
    )

    parser.add_argument(
        "--scene-only",
        action="store_true"
    )

    parser.add_argument(
        "--no-logo",
        action="store_true"
    )

    parser.add_argument(
        "--logo-link",
        type=int,
        default=None
    )

    parser.add_argument(
        "--yaw",
        type=float,
        default=-145
    )

    parser.add_argument(
        "--pitch",
        type=float,
        default=-15
    )

    parser.add_argument(
        "--distance",
        type=float,
        default=1.35
    )

    args = parser.parse_args()

    p.connect(
        p.DIRECT if args.direct else p.GUI,
        options=(
            "--background_color_red=0.90 "
            "--background_color_green=0.92 "
            "--background_color_blue=0.94"
        )
    )

    try:

        p.setGravity(
            0, 0, -9.81
        )

        p.setTimeStep(DT)

        ROBOT_LOGOS.clear()
        LABEL_IDS.clear()

        if not args.direct:

            p.configureDebugVisualizer(
                p.COV_ENABLE_GUI,
                0
            )

            p.configureDebugVisualizer(
                p.COV_ENABLE_RENDERING,
                0
            )

            p.configureDebugVisualizer(
                p.COV_ENABLE_SHADOWS,
                int(args.shadows)
            )

            p.configureDebugVisualizer(
                lightPosition=[
                    -3, -2, 5
                ]
            )

        # Build greenhouse
        scene()

        robot = None

        if not args.scene_only:

            robot, joints, flange = (
                load_robot()
            )

        # Validate four occlusion cases
        report()

        if args.direct:
            return

        setup_camera(args)

        p.configureDebugVisualizer(
            p.COV_ENABLE_RENDERING,
            1
        )

        time.sleep(0.2)

        # Create matte painted lab lettering
        if (
            robot is not None
            and not args.no_logo
        ):

            try:

                eye, right, _ = (
                    camera_geometry()
                )

                project_logo(
                    robot,
                    eye,
                    right,
                    args.logo_link
                )

            except Exception as error:

                print(
                    "Logo warning:",
                    error
                )

        if args.labels:

            labels()

        print(
            "\nGreenhouse scene ready."
        )

        print(
            "Press Ctrl+C to exit."
        )

        step = 0
        previous_camera = None

        while p.isConnected():

            p.stepSimulation()

            update_robot_logos()

            # Update labels after camera movement
            if args.labels and step%60 == 0:

                camera = (
                    p.getDebugVisualizerCamera()
                )

                current_camera = np.asarray(
                    camera[2]+camera[3]
                )

                if (
                    previous_camera is None
                    or not np.allclose(
                        current_camera,
                        previous_camera
                    )
                ):

                    labels()

                    previous_camera = (
                        current_camera.copy()
                    )

            step += 1

            time.sleep(DT)

    except KeyboardInterrupt:

        pass

    finally:

        if p.isConnected():

            p.disconnect()


if __name__ == "__main__":

    main()
