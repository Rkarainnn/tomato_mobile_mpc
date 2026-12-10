
import argparse
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace
from collections import Counter

import numpy as np
import pybullet as p
import matplotlib.pyplot as plt

from PIL import Image

import tm5_greenhouse_scene as env
import semantic_camera as sc
import safe_space as ss


# =====================================================
# 1. CONFIGURATION
# =====================================================

OUTPUT = Path("results/active_scan_v2")

RANDOM_SEED = 21

# Number of joint-space samples
NUM_SAMPLES = 2500

# Maximum number of actual observations
MAX_SCANS = 10

# Maximum number of retained candidates
MAX_CANDIDATES = 180

VOXEL_SIZE = 0.003

# General greenhouse observation center.
# This is not a known tomato position.
LOOK_AT = np.array([
    0.70,
    0.00,
    0.65
])

# Region of interest for mapping evaluation
ROI_MIN = np.array([
    0.40,
    -0.55,
    0.22
])

ROI_MAX = np.array([
    1.15,
    0.55,
    1.25
])

# Camera candidate position range
CAMERA_MIN = np.array([
    -0.15,
    -0.60,
    0.25
])

CAMERA_MAX = np.array([
    0.36,
    0.60,
    1.10
])

# Distance between camera and observation center
MIN_VIEW_DISTANCE = 0.25
MAX_VIEW_DISTANCE = 1.30

# Maximum angle between camera forward direction
# and the general observation center
MAX_LOOK_ANGLE = 40.0

# Minimum angular or positional difference
# between selected observations
MIN_VIEW_ANGLE = 12.0
MIN_VIEW_TRANSLATION = 0.065

# Candidate scoring weights
W_COVERAGE = 1.20
W_DIVERSITY = 1.80
W_MOTION = 0.35
W_SIDE = 0.50

# GUI settings
GUI_YAW = -145
GUI_PITCH = -15
GUI_DISTANCE = 1.60

MOVE_DELAY = 0.008


# =====================================================
# 2. VECTOR UTILITIES
# =====================================================

def unit(v):

    v = np.asarray(v, dtype=float)

    return v / max(
        np.linalg.norm(v),
        1e-12
    )


def angle_between(a, b):

    a = unit(a)
    b = unit(b)

    return np.degrees(
        np.arccos(
            np.clip(
                np.dot(a, b),
                -1.0,
                1.0
            )
        )
    )


def inside_roi(points):

    points = np.asarray(points)

    return np.all(
        (points >= ROI_MIN)
        & (points <= ROI_MAX),
        axis=1
    )


def filter_cloud(cloud, mask):

    return {
        key: value[mask]
        for key, value in cloud.items()
    }


# =====================================================
# 3. OBSERVATION REGION SAMPLES
# =====================================================

def create_roi_samples():

    # Sample the front workspace volume.
    # These points describe a generic observation
    # region, not actual plant geometry.

    x = np.linspace(
        ROI_MIN[0],
        ROI_MAX[0],
        6
    )

    y = np.linspace(
        ROI_MIN[1],
        ROI_MAX[1],
        10
    )

    z = np.linspace(
        ROI_MIN[2],
        ROI_MAX[2],
        10
    )

    xx, yy, zz = np.meshgrid(
        x, y, z,
        indexing="ij"
    )

    points = np.column_stack([
        xx.ravel(),
        yy.ravel(),
        zz.ravel()
    ])

    return points


ROI_SAMPLES = create_roi_samples()


# =====================================================
# 4. CAMERA FIELD OF VIEW ANALYSIS
# =====================================================

def camera_coverage(
    eye,
    forward,
    up
):

    forward = unit(forward)
    up = unit(up)

    right = unit(
        np.cross(forward, up)
    )

    up = unit(
        np.cross(right, forward)
    )

    vectors = (
        ROI_SAMPLES-eye
    )

    depth = (
        vectors @ forward
    )

    horizontal = (
        vectors @ right
    )

    vertical = (
        vectors @ up
    )

    tan_vertical = np.tan(
        np.radians(sc.FOV/2)
    )

    tan_horizontal = (
        tan_vertical
        * sc.WIDTH/sc.HEIGHT
    )

    visible = (
        (depth > sc.NEAR)
        & (depth < sc.FAR)
        & (
            np.abs(horizontal)
            <= depth*tan_horizontal
        )
        & (
            np.abs(vertical)
            <= depth*tan_vertical
        )
    )

    coverage = (
        float(visible.mean())
    )

    return coverage


# =====================================================
# 5. CAMERA ORIENTATION INFORMATION
# =====================================================

def camera_angles(
    forward,
    up
):

    forward = unit(forward)
    up = unit(up)

    # World-frame camera heading
    yaw = np.degrees(
        np.arctan2(
            forward[1],
            forward[0]
        )
    )

    pitch = np.degrees(
        np.arctan2(
            forward[2],
            np.linalg.norm(
                forward[:2]
            )
        )
    )

    # Roll relative to world vertical
    world_up = np.array([
        0.0,
        0.0,
        1.0
    ])

    projected_up = (
        world_up
        - forward*np.dot(
            world_up,
            forward
        )
    )

    if (
        np.linalg.norm(projected_up)
        < 1e-8
    ):

        roll = 0.0

    else:

        projected_up = unit(
            projected_up
        )

        roll = np.degrees(
            np.arctan2(
                np.dot(
                    forward,
                    np.cross(
                        projected_up,
                        up
                    )
                ),
                np.dot(
                    projected_up,
                    up
                )
            )
        )

    return yaw, pitch, roll


# =====================================================
# 6. EVALUATE CAMERA VIEW
# =====================================================

def evaluate_view(camera):

    eye, forward, up = (
        camera.pose()
    )

    eye = np.asarray(eye)
    forward = unit(forward)
    up = unit(up)

    # Candidate optical center bounds
    if (
        np.any(eye < CAMERA_MIN)
        or np.any(eye > CAMERA_MAX)
    ):

        return None, "Camera position"

    direction = LOOK_AT-eye

    distance = np.linalg.norm(
        direction
    )

    if (
        distance < MIN_VIEW_DISTANCE
        or distance > MAX_VIEW_DISTANCE
    ):

        return None, "View distance"

    look_angle = angle_between(
        forward,
        direction
    )

    if look_angle > MAX_LOOK_ANGLE:

        return None, "View direction"

    coverage = camera_coverage(
        eye,
        forward,
        up
    )

    # Reject cameras with very little ROI
    # inside their viewing frustum.
    if coverage < 0.08:

        return None, "Low FOV coverage"

    yaw, pitch, roll = (
        camera_angles(
            forward,
            up
        )
    )

    return {
        "eye": eye.copy(),
        "forward": forward.copy(),
        "up": up.copy(),

        "coverage": coverage,
        "look_angle": look_angle,

        "distance": distance,

        "yaw": yaw,
        "pitch": pitch,
        "roll": roll
    }, "PASS"


# =====================================================
# 7. JOINT-SPACE SAMPLE GENERATION
# =====================================================

def generate_joint_samples(
    q_home,
    lower,
    upper,
    num_samples
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    samples = []

    # Include structured joint perturbations.
    # Particularly useful for changing the
    # wrist and camera viewing direction.

    joint_offsets = [
        -90,
        -60,
        -45,
        -30,
        -15,
        15,
        30,
        45,
        60,
        90
    ]

    for joint in range(len(q_home)):

        for offset in joint_offsets:

            q = q_home.copy()

            q[joint] += (
                np.radians(offset)
            )

            samples.append(
                np.clip(
                    q,
                    lower,
                    upper
                )
            )

    # Local, medium-range and global sampling
    scales = np.radians([
        [25, 20, 20, 30, 30, 45],
        [55, 40, 40, 60, 55, 90],
        [95, 75, 75, 90, 90, 140]
    ])

    while len(samples) < num_samples:

        mode = rng.random()

        if mode < 0.45:

            sigma = scales[0]

            q = (
                q_home
                + rng.normal(
                    0,
                    sigma
                )
            )

        elif mode < 0.75:

            sigma = scales[1]

            q = (
                q_home
                + rng.normal(
                    0,
                    sigma
                )
            )

        elif mode < 0.95:

            sigma = scales[2]

            q = (
                q_home
                + rng.normal(
                    0,
                    sigma
                )
            )

        else:

            # Global configuration exploration
            q = rng.uniform(
                lower,
                upper
            )

        if (
            np.any(q < lower)
            or np.any(q > upper)
        ):

            continue

        samples.append(q)

    return samples[:num_samples]


# =====================================================
# 8. REMOVE NEAR-DUPLICATE VIEWS
# =====================================================

def duplicate_view(a, b):

    position_difference = (
        np.linalg.norm(
            a["eye"]-b["eye"]
        )
    )

    direction_difference = (
        angle_between(
            a["forward"],
            b["forward"]
        )
    )

    roll_difference = (
        angle_between(
            a["up"],
            b["up"]
        )
    )

    return (
        position_difference < 0.045
        and direction_difference < 10
        and roll_difference < 20
    )


# =====================================================
# 9. SAFE CANDIDATE VIEW SEARCH
# =====================================================

def search_candidates(
    robot,
    joints,
    camera,
    checker,
    q_home,
    num_samples
):

    print(
        "\n===== JOINT-SPACE VIEW SEARCH ====="
    )

    samples = generate_joint_samples(
        q_home,
        checker.lower,
        checker.upper,
        num_samples
    )

    candidates = []
    rejected = Counter()

    original = ss.get_q(
        robot,
        joints
    )

    start = time.perf_counter()

    try:

        for i, q in enumerate(samples):

            ss.set_q(
                robot,
                joints,
                q
            )

            view, reason = (
                evaluate_view(camera)
            )

            if view is None:

                rejected[reason] += 1

                continue

            safe, reason = (
                checker.check_current()
            )

            if not safe:

                if "boundary" in reason:

                    reason = (
                        "Safe-space boundary"
                    )

                elif "Self collision" in reason:

                    reason = (
                        "Self collision"
                    )

                rejected[reason] += 1

                continue

            view["q"] = q.copy()

            view["joint_distance"] = (
                np.linalg.norm(
                    q-q_home
                )
            )

            candidates.append(view)

            if (i+1)%250 == 0:

                print(
                    f"Samples: {i+1}/"
                    f"{num_samples} | "
                    f"Valid views: "
                    f"{len(candidates)}"
                )

    finally:

        ss.set_q(
            robot,
            joints,
            original
        )

    # Preserve different spatial sectors.
    # Avoid selecting only one side because
    # it has slightly better FOV coverage.

    buckets = {}

    for view in candidates:

        eye = view["eye"]

        key = tuple(
            np.floor(
                eye/0.10
            ).astype(int)
        )

        buckets.setdefault(
            key, []
        ).append(view)

    retained = []

    for views in buckets.values():

        views.sort(
            key=lambda v: (
                v["coverage"]
                - 0.05
                * v["joint_distance"]
            ),
            reverse=True
        )

        selected = []

        for view in views:

            if any(
                duplicate_view(view, old)
                for old in selected
            ):

                continue

            selected.append(view)

            if len(selected) >= 4:
                break

        retained.extend(selected)

    # Allocate retained views across
    # negative, central and positive Y.

    groups = {
        "negative_y": [],
        "center_y": [],
        "positive_y": []
    }

    for view in retained:

        y = view["eye"][1]

        if y < -0.10:

            key = "negative_y"

        elif y > 0.10:

            key = "positive_y"

        else:

            key = "center_y"

        groups[key].append(view)

    for values in groups.values():

        values.sort(
            key=lambda v: v["coverage"],
            reverse=True
        )

    selected = []

    # Round-robin between spatial sectors
    while len(selected) < MAX_CANDIDATES:

        added = False

        for values in groups.values():

            if values:

                selected.append(
                    values.pop(0)
                )

                added = True

                if (
                    len(selected)
                    >= MAX_CANDIDATES
                ):

                    break

        if not added:
            break

    for i, view in enumerate(selected):

        view["name"] = (
            f"V{i+1:03d}"
        )

    print(
        "\n===== CANDIDATE RESULTS ====="
    )

    print(
        "Joint samples:",
        num_samples
    )

    print(
        "Valid endpoint poses:",
        len(candidates)
    )

    print(
        "Retained viewpoints:",
        len(selected)
    )

    print(
        "Search time:",
        round(
            time.perf_counter()-start,
            3
        ),
        "s"
    )

    print("\nRejected samples:")

    for reason, count in (
        rejected.most_common()
    ):

        print(
            f"  {reason}: {count}"
        )

    print("\nSpatial distribution:")

    for name, condition in [
        (
            "Negative Y",
            lambda v: v["eye"][1] < -0.10
        ),
        (
            "Center Y",
            lambda v: (
                abs(v["eye"][1]) <= 0.10
            )
        ),
        (
            "Positive Y",
            lambda v: v["eye"][1] > 0.10
        )
    ]:

        count = sum(
            condition(v)
            for v in selected
        )

        print(
            f"  {name}: {count}"
        )

    return selected, rejected


# =====================================================
# 10. VIEW DIVERSITY
# =====================================================

def viewpoint_difference(a, b):

    # Camera position difference
    translation = np.linalg.norm(
        a["eye"]-b["eye"]
    )

    # Difference in actual viewing direction
    direction_angle = angle_between(
        a["forward"],
        b["forward"]
    )

    # Difference in viewing direction from
    # the observation region to camera.
    parallax_angle = angle_between(
        a["eye"]-LOOK_AT,
        b["eye"]-LOOK_AT
    )

    return (
        translation,
        direction_angle,
        parallax_angle
    )


def view_is_redundant(
    candidate,
    observations
):

    for old in observations:

        translation, angle, parallax = (
            viewpoint_difference(
                candidate,
                old
            )
        )

        if (
            translation
            < MIN_VIEW_TRANSLATION
            and angle < MIN_VIEW_ANGLE
            and parallax < MIN_VIEW_ANGLE
        ):

            return True

    return False


def diversity_score(
    candidate,
    observations
):

    if not observations:
        return 1.0

    scores = []

    for old in observations:

        translation, angle, parallax = (
            viewpoint_difference(
                candidate,
                old
            )
        )

        score = (
            0.45
            * min(translation/0.40, 1.0)

            + 0.25
            * min(angle/60.0, 1.0)

            + 0.30
            * min(parallax/60.0, 1.0)
        )

        scores.append(score)

    return min(scores)


# =====================================================
# 11. VIEWPOINT SCORING
# =====================================================

def side_score(
    candidate,
    observations
):

    y = candidate["eye"][1]

    if y > 0.10:

        count = sum(
            old["eye"][1] > 0.10
            for old in observations
        )

    elif y < -0.10:

        count = sum(
            old["eye"][1] < -0.10
            for old in observations
        )

    else:

        count = sum(
            abs(old["eye"][1]) <= 0.10
            for old in observations
        )

    return 1.0/(1.0+count)


def candidate_score(
    candidate,
    observations,
    current_q
):

    coverage = (
        candidate["coverage"]
    )

    diversity = diversity_score(
        candidate,
        observations
    )

    motion = (
        np.linalg.norm(
            candidate["q"]-current_q
        )/np.pi
    )

    balance = side_score(
        candidate,
        observations
    )

    score = (
        W_COVERAGE*coverage
        + W_DIVERSITY*diversity
        + W_SIDE*balance
        - W_MOTION*motion
    )

    return score


# =====================================================
# 12. SAFE PATH SEARCH
# =====================================================

def find_safe_route(
    checker,
    current_q,
    goal_q,
    home_q
):

    # Method 1:
    # Direct joint-space interpolation
    safe, reason = checker.check_path(
        current_q,
        goal_q
    )

    if safe:

        return {
            "waypoints": [
                current_q.copy(),
                goal_q.copy()
            ],

            "type": "DIRECT",
            "reason": reason
        }

    direct_reason = reason

    # Method 2:
    # Return to a validated home pose
    # and then move toward the target.
    #
    # Both segments must pass.

    if np.linalg.norm(
        current_q-home_q
    ) < 1e-6:

        return None

    safe1, reason1 = (
        checker.check_path(
            current_q,
            home_q
        )
    )

    if not safe1:

        return None

    safe2, reason2 = (
        checker.check_path(
            home_q,
            goal_q
        )
    )

    if not safe2:

        return None

    return {
        "waypoints": [
            current_q.copy(),
            home_q.copy(),
            goal_q.copy()
        ],

        "type": "VIA_HOME",

        "reason": (
            "Direct failed: "
            + direct_reason
            + " | Home segments validated"
        )
    }


# =====================================================
# 13. SELECT NEXT FEASIBLE VIEW
# =====================================================

def select_next_view(
    candidates,
    observations,
    current_q,
    home_q,
    checker,
    used
):

    ranked = []

    for candidate in candidates:

        name = candidate["name"]

        if name in used:
            continue

        if view_is_redundant(
            candidate,
            observations
        ):

            continue

        score = candidate_score(
            candidate,
            observations,
            current_q
        )

        ranked.append(
            (score, candidate)
        )

    ranked.sort(
        key=lambda item: item[0],
        reverse=True
    )

    checked = 0

    for score, candidate in ranked:

        route = find_safe_route(
            checker,
            current_q,
            candidate["q"],
            home_q
        )

        checked += 1

        if route is None:

            print(
                f"  {candidate['name']}: "
                "No safe transition"
            )

            # Do not permanently reject the pose.
            # A later starting configuration may
            # provide a feasible path.
            continue

        return (
            candidate,
            route,
            score,
            checked
        )

    return None, None, None, checked


# =====================================================
# 14. VISUALIZATION UTILITIES
# =====================================================

def draw_roi():

    lo = ROI_MIN
    hi = ROI_MAX

    corners = np.array([
        [x, y, z]
        for x in [lo[0], hi[0]]
        for y in [lo[1], hi[1]]
        for z in [lo[2], hi[2]]
    ])

    for i in range(8):

        for j in range(i+1, 8):

            differences = np.count_nonzero(
                np.abs(
                    corners[i]-corners[j]
                ) > 1e-8
            )

            if differences == 1:

                p.addUserDebugLine(
                    corners[i].tolist(),
                    corners[j].tolist(),
                    [0.65, 0.55, 0.20],
                    lineWidth=1
                )


def draw_candidates(candidates):

    if not candidates:
        return

    points = [
        view["eye"].tolist()
        for view in candidates
    ]

    colors = [
        [0.40, 0.65, 0.50]
        for _ in candidates
    ]

    p.addUserDebugPoints(
        points,
        colors,
        pointSize=4
    )


def draw_selected_view(
    view,
    scan_name
):

    eye = view["eye"]
    forward = view["forward"]

    p.addUserDebugPoints(
        [eye.tolist()],
        [[0.05, 0.30, 0.95]],
        pointSize=12
    )

    p.addUserDebugLine(
        eye.tolist(),
        (
            eye+0.13*forward
        ).tolist(),
        [0.10, 0.35, 0.95],
        lineWidth=3
    )

    p.addUserDebugText(
        scan_name,
        (
            eye+[0, 0, 0.045]
        ).tolist(),
        textColorRGB=[
            0.05,
            0.25,
            0.85
        ],
        textSize=0.95
    )


def update_frustum(
    camera,
    previous_ids
):

    for item in previous_ids:

        p.removeUserDebugItem(item)

    eye, forward, up = (
        camera.pose()
    )

    right = unit(
        np.cross(
            forward,
            up
        )
    )

    depth = 0.22

    center = eye+depth*forward

    h = depth*np.tan(
        np.radians(sc.FOV/2)
    )

    w = h*sc.WIDTH/sc.HEIGHT

    corners = [
        center-right*w+up*h,
        center+right*w+up*h,
        center+right*w-up*h,
        center-right*w-up*h
    ]

    color = [
        0.12,
        0.45,
        0.95
    ]

    ids = []

    for corner in corners:

        ids.append(
            p.addUserDebugLine(
                eye.tolist(),
                corner.tolist(),
                color,
                lineWidth=1.4
            )
        )

    for i in range(4):

        ids.append(
            p.addUserDebugLine(
                corners[i].tolist(),
                corners[(i+1)%4].tolist(),
                color,
                lineWidth=1.4
            )
        )

    return ids


# =====================================================
# 15. EXECUTE VALIDATED ROUTE
# =====================================================

def execute_route(
    robot,
    joints,
    camera,
    route,
    direct
):

    path_xyz = []
    joint_path = []

    total_joint_length = 0.0

    def callback():

        eye = camera.pose()[0]

        path_xyz.append(
            eye.copy()
        )

        joint_path.append(
            ss.get_q(
                robot,
                joints
            )
        )

        if not direct:

            env.update_robot_logos()

    waypoints = route["waypoints"]

    for q_start, q_goal in zip(
        waypoints[:-1],
        waypoints[1:]
    ):

        total_joint_length += (
            np.linalg.norm(
                q_goal-q_start
            )
        )

        ss.move_kinematic(
            robot,
            joints,
            q_start,
            q_goal,
            callback=callback,
            delay=(
                0 if direct
                else MOVE_DELAY
            )
        )

    path_xyz = np.asarray(
        path_xyz
    ).reshape(-1, 3)

    joint_path = np.asarray(
        joint_path
    ).reshape(-1, len(joints))

    if len(path_xyz) > 1:

        travel_distance = np.sum(
            np.linalg.norm(
                np.diff(
                    path_xyz,
                    axis=0
                ),
                axis=1
            )
        )

    else:

        travel_distance = 0.0

    if not direct:

        for i in range(
            len(path_xyz)-1
        ):

            p.addUserDebugLine(
                path_xyz[i].tolist(),
                path_xyz[i+1].tolist(),
                [0.12, 0.40, 0.95],
                lineWidth=1.8
            )

    return {
        "camera_path": path_xyz,
        "joint_path": joint_path,

        "camera_distance": float(
            travel_distance
        ),

        "joint_distance": float(
            total_joint_length
        )
    }


# =====================================================
# 16. SEMANTIC VOXEL MAP
# =====================================================

class SemanticMap:

    def __init__(self, voxel_size):

        self.voxel_size = voxel_size

        self.data = {}

    def integrate(self, cloud):

        before = len(self.data)

        cloud = sc.voxel_downsample(
            cloud,
            self.voxel_size
        )

        points = cloud["points"]

        voxels = np.floor(
            points/self.voxel_size
        ).astype(np.int64)

        new_classes = Counter()

        for i in range(len(points)):

            label = int(
                cloud["labels"][i]
            )

            key = (
                int(voxels[i, 0]),
                int(voxels[i, 1]),
                int(voxels[i, 2]),
                label
            )

            if key not in self.data:

                self.data[key] = {
                    "point_sum": (
                        points[i].copy()
                    ),

                    "rgb_sum": (
                        cloud["rgb"][i]
                        .astype(float)
                    ),

                    "label": label,
                    "count": 1
                }

                new_classes[label] += 1

            else:

                cell = self.data[key]

                cell["point_sum"] += (
                    points[i]
                )

                cell["rgb_sum"] += (
                    cloud["rgb"][i]
                )

                cell["count"] += 1

        return {
            "new": (
                len(self.data)-before
            ),

            "total": len(self.data),

            "new_classes": new_classes
        }

    def export(self):

        points = []
        rgb = []
        labels = []
        counts = []

        for cell in self.data.values():

            n = cell["count"]

            points.append(
                cell["point_sum"]/n
            )

            rgb.append(
                cell["rgb_sum"]/n
            )

            labels.append(
                cell["label"]
            )

            counts.append(n)

        labels = np.asarray(
            labels,
            dtype=np.uint8
        )

        return {
            "points": np.asarray(
                points,
                dtype=float
            ).reshape(-1, 3),

            "rgb": np.asarray(
                rgb,
                dtype=np.uint8
            ).reshape(-1, 3),

            "labels": labels,

            "semantic_rgb": (
                sc.CLASS_COLORS[labels]
            ),

            "observation_counts": (
                np.asarray(counts)
            )
        }


# =====================================================
# 17. CAPTURE RGB-D AND SEMANTIC CLOUD
# =====================================================

def capture_scan(
    camera,
    robot,
    scan_name,
    full_map,
    roi_map
):

    folder = OUTPUT/scan_name

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    frame = camera.capture()

    dictionary = (
        sc.build_semantic_dictionary(
            robot
        )
    )

    semantic, semantic_rgb, ids = (
        sc.semantic_segmentation(
            frame["segmentation"],
            dictionary
        )
    )

    cloud = (
        sc.reconstruct_point_cloud(
            frame,
            semantic,
            ids
        )
    )

    cloud = sc.voxel_downsample(
        cloud,
        VOXEL_SIZE
    )

    # Preserve full environmental map,
    # including ground and unknown objects.
    full_result = full_map.integrate(
        cloud
    )

    # ROI map removes floor-dominated
    # observations from the main evaluation.
    roi_mask = (
        inside_roi(
            cloud["points"]
        )
        & (cloud["labels"] != 4)
        & (cloud["labels"] != 5)
    )

    roi_cloud = filter_cloud(
        cloud,
        roi_mask
    )

    roi_result = roi_map.integrate(
        roi_cloud
    )

    # RGB image
    Image.fromarray(
        frame["rgb"]
    ).save(
        folder/"rgb.png"
    )

    # Semantic image
    Image.fromarray(
        semantic_rgb
    ).save(
        folder/"semantic.png"
    )

    Image.fromarray(
        semantic
    ).save(
        folder/"semantic_ids.png"
    )

    # Metric depth image
    depth_mm = np.where(
        frame["depth_buffer"] < 0.99999,
        frame["depth_m"]*1000,
        0
    ).astype(np.uint16)

    Image.fromarray(
        depth_mm
    ).save(
        folder/"depth_mm.png"
    )

    # Save raw observation data.
    # Required for later occupancy mapping.
    np.savez_compressed(
        folder/"scan.npz",

        points=cloud["points"],
        rgb=cloud["rgb"],
        labels=cloud["labels"],
        object_ids=cloud["object_ids"],

        depth_m=frame["depth_m"],
        depth_buffer=frame["depth_buffer"],
        semantic_image=semantic,

        segmentation=(
            frame["segmentation"]
        ),

        camera_position=frame["eye"],
        camera_forward=frame["forward"],
        camera_up=frame["up"],

        view_matrix=(
            frame["view"].reshape(
                4, 4, order="F"
            )
        ),

        projection_matrix=(
            frame["projection"].reshape(
                4, 4, order="F"
            )
        ),

        coordinate_frame="robot_base"
    )

    sc.save_ply(
        folder/"semantic_cloud.ply",
        cloud["points"],
        cloud["semantic_rgb"]
    )

    sc.save_ply(
        folder/"roi_cloud.ply",
        roi_cloud["points"],
        roi_cloud["semantic_rgb"]
    )

    counts = Counter(
        roi_cloud["labels"].tolist()
    )

    print(
        "  Full scan points:",
        len(cloud["points"])
    )

    print(
        "  ROI scan points:",
        len(roi_cloud["points"])
    )

    print(
        "  New ROI voxels:",
        roi_result["new"]
    )

    print(
        "  Total ROI voxels:",
        roi_result["total"]
    )

    print(
        "  Tomato points:",
        counts[1]
    )

    print(
        "  Leaf points:",
        counts[2]
    )

    print(
        "  Rigid points:",
        counts[3]
    )

    return {
        "full_points": len(
            cloud["points"]
        ),

        "roi_points": len(
            roi_cloud["points"]
        ),

        "full_new": full_result["new"],

        "full_total": full_result["total"],

        "roi_new": roi_result["new"],

        "roi_total": roi_result["total"],

        "tomato_points": counts[1],

        "leaf_points": counts[2],

        "rigid_points": counts[3],

        "new_tomato": (
            roi_result["new_classes"][1]
        ),

        "new_leaf": (
            roi_result["new_classes"][2]
        ),

        "new_rigid": (
            roi_result["new_classes"][3]
        )
    }


# =====================================================
# 18. CURRENT CAMERA OBSERVATION
# =====================================================

def current_observation(
    camera,
    robot,
    joints
):

    eye, forward, up = (
        camera.pose()
    )

    yaw, pitch, roll = (
        camera_angles(
            forward,
            up
        )
    )

    return {
        "eye": eye.copy(),

        "forward": forward.copy(),

        "up": up.copy(),

        "q": ss.get_q(
            robot,
            joints
        ),

        "coverage": camera_coverage(
            eye,
            forward,
            up
        ),

        "yaw": yaw,
        "pitch": pitch,
        "roll": roll
    }


def print_view(view):

    print(
        "  Camera position:",
        np.round(
            view["eye"],
            4
        )
    )

    print(
        "  Camera yaw:",
        round(
            view["yaw"], 2
        ),
        "deg"
    )

    print(
        "  Camera pitch:",
        round(
            view["pitch"], 2
        ),
        "deg"
    )

    print(
        "  Camera roll:",
        round(
            view["roll"], 2
        ),
        "deg"
    )

    print(
        "  ROI frustum coverage:",
        f"{view['coverage']:.1%}"
    )


# =====================================================
# 19. SAVE CANDIDATE INFORMATION
# =====================================================

def save_candidates(
    candidates,
    rejected
):

    rows = []

    for view in candidates:

        row = {
            "name": view["name"],

            "x": float(view["eye"][0]),
            "y": float(view["eye"][1]),
            "z": float(view["eye"][2]),

            "yaw": float(view["yaw"]),
            "pitch": float(view["pitch"]),
            "roll": float(view["roll"]),

            "coverage": float(
                view["coverage"]
            ),

            "look_angle": float(
                view["look_angle"]
            )
        }

        for i, q in enumerate(
            np.degrees(view["q"])
        ):

            row[f"q{i+1}_deg"] = (
                float(q)
            )

        rows.append(row)

    if rows:

        with open(
            OUTPUT/"candidates.csv",
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(
                    rows[0].keys()
                )
            )

            writer.writeheader()
            writer.writerows(rows)

    with open(
        OUTPUT/"candidate_rejections.json",
        "w"
    ) as file:

        json.dump(
            dict(rejected),
            file,
            indent=4
        )


# =====================================================
# 20. BUILD SCAN LOG RECORD
# =====================================================

def make_record(
    scan_name,
    candidate_name,
    view,
    stats,
    route_type,
    route_score,
    camera_distance,
    joint_distance,
    elapsed
):

    record = {
        "scan": scan_name,

        "candidate": candidate_name,

        "route": route_type,

        "score": float(route_score),

        "x": float(view["eye"][0]),
        "y": float(view["eye"][1]),
        "z": float(view["eye"][2]),

        "yaw_deg": float(view["yaw"]),

        "pitch_deg": float(view["pitch"]),

        "roll_deg": float(view["roll"]),

        "frustum_coverage": float(
            view["coverage"]
        ),

        "camera_distance_m": float(
            camera_distance
        ),

        "joint_distance_rad": float(
            joint_distance
        ),

        "elapsed_s": float(elapsed)
    }

    record.update(stats)

    return record


# =====================================================
# 21. SAVE FUSED MAP
# =====================================================

def save_results(
    full_map,
    roi_map,
    records,
    observations
):

    full_cloud = full_map.export()
    roi_cloud = roi_map.export()

    np.savez_compressed(
        OUTPUT/"fused_full_map.npz",
        **full_cloud,
        voxel_size=VOXEL_SIZE,
        coordinate_frame="robot_base"
    )

    np.savez_compressed(
        OUTPUT/"fused_roi_map.npz",
        **roi_cloud,
        voxel_size=VOXEL_SIZE,
        coordinate_frame="robot_base"
    )

    sc.save_ply(
        OUTPUT/"fused_full_rgb.ply",
        full_cloud["points"],
        full_cloud["rgb"]
    )

    sc.save_ply(
        OUTPUT/"fused_full_semantic.ply",
        full_cloud["points"],
        full_cloud["semantic_rgb"]
    )

    sc.save_ply(
        OUTPUT/"fused_roi_rgb.ply",
        roi_cloud["points"],
        roi_cloud["rgb"]
    )

    sc.save_ply(
        OUTPUT/"fused_roi_semantic.ply",
        roi_cloud["points"],
        roi_cloud["semantic_rgb"]
    )

    if records:

        with open(
            OUTPUT/"scan_log.csv",
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(
                    records[0].keys()
                )
            )

            writer.writeheader()

            writer.writerows(records)

    camera_positions = np.array([
        view["eye"]
        for view in observations
    ])

    camera_directions = np.array([
        view["forward"]
        for view in observations
    ])

    camera_up = np.array([
        view["up"]
        for view in observations
    ])

    joint_configurations = np.array([
        view["q"]
        for view in observations
    ])

    np.savez_compressed(
        OUTPUT/"camera_trajectory.npz",

        positions=camera_positions,

        directions=camera_directions,

        up_vectors=camera_up,

        joint_configurations=(
            joint_configurations
        )
    )

    return full_cloud, roi_cloud


# =====================================================
# 22. PLOT SEMANTIC CLOUD
# =====================================================

def plot_cloud(
    ax,
    cloud,
    observations,
    title
):

    points = cloud["points"]
    labels = cloud["labels"]

    for class_id, name in (
        sc.CLASS_NAMES.items()
    ):

        mask = (
            labels == class_id
        )

        pts = points[mask]

        if len(pts) == 0:
            continue

        if len(pts) > 25000:

            indices = np.linspace(
                0,
                len(pts)-1,
                25000,
                dtype=int
            )

            pts = pts[indices]

        color = (
            sc.CLASS_COLORS[class_id]
            /255.0
        )

        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],

            color=color,
            s=1.8,
            alpha=0.85,
            label=name
        )

    for i, view in enumerate(
        observations
    ):

        eye = view["eye"]

        ax.scatter(
            eye[0],
            eye[1],
            eye[2],
            color="blue",
            s=22
        )

        forward = view["forward"]

        ax.quiver(
            eye[0],
            eye[1],
            eye[2],

            forward[0],
            forward[1],
            forward[2],

            length=0.10,
            color="blue",
            arrow_length_ratio=0.25
        )

        ax.text(
            eye[0],
            eye[1],
            eye[2]+0.025,
            f"S{i}",
            fontsize=7,
            color="blue"
        )

    ax.set_title(title)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.set_xlim(
        -0.2, 1.25
    )

    ax.set_ylim(
        -0.65, 0.65
    )

    ax.set_zlim(
        0, 1.30
    )

    ax.set_box_aspect([
        1.45,
        1.30,
        1.30
    ])

    ax.view_init(
        elev=20,
        azim=150
    )

    handles, names = (
        ax.get_legend_handles_labels()
    )

    if handles:

        ax.legend(
            fontsize=7,
            loc="upper left"
        )


# =====================================================
# 23. EXPERIMENT RESULT FIGURE
# =====================================================

def plot_results(
    full_cloud,
    roi_cloud,
    records,
    observations,
    candidates,
    show=False
):

    fig = plt.figure(
        figsize=(16, 12)
    )

    # -------------------------------------------------
    # Full environmental map
    # -------------------------------------------------

    ax1 = fig.add_subplot(
        2, 2, 1,
        projection="3d"
    )

    plot_cloud(
        ax1,
        full_cloud,
        observations,
        "Full Semantic Environment"
    )

    # -------------------------------------------------
    # ROI semantic map
    # -------------------------------------------------

    ax2 = fig.add_subplot(
        2, 2, 2,
        projection="3d"
    )

    plot_cloud(
        ax2,
        roi_cloud,
        observations,
        "ROI Semantic Reconstruction"
    )

    # -------------------------------------------------
    # Semantic map growth
    # -------------------------------------------------

    ax3 = fig.add_subplot(
        2, 2, 3
    )

    names = [
        record["scan"]
        for record in records
    ]

    totals = [
        record["roi_total"]
        for record in records
    ]

    gains = [
        record["roi_new"]
        for record in records
    ]

    x = np.arange(
        len(records)
    )

    ax3.bar(
        x,
        gains,
        alpha=0.45,
        label="New ROI voxels"
    )

    ax3.plot(
        x,
        totals,
        "-o",
        linewidth=2,
        label="Accumulated ROI voxels"
    )

    ax3.set_xticks(
        x, names
    )

    ax3.set_xlabel(
        "Observation"
    )

    ax3.set_ylabel(
        "Semantic voxel count"
    )

    ax3.set_title(
        "ROI Map Growth"
    )

    ax3.legend(
        fontsize=9
    )

    ax3.grid(
        alpha=0.25
    )

    # -------------------------------------------------
    # Camera position distribution
    # -------------------------------------------------

    ax4 = fig.add_subplot(
        2, 2, 4
    )

    if candidates:

        candidate_xyz = np.array([
            view["eye"]
            for view in candidates
        ])

        ax4.scatter(
            candidate_xyz[:, 1],
            candidate_xyz[:, 2],

            s=13,
            alpha=0.40,

            label="Safe endpoint candidates"
        )

    if observations:

        actual_xyz = np.array([
            view["eye"]
            for view in observations
        ])

        ax4.plot(
            actual_xyz[:, 1],
            actual_xyz[:, 2],
            "--o",
            linewidth=1.5,
            label="Selected observations"
        )

        for i, position in enumerate(
            actual_xyz
        ):

            ax4.annotate(
                f"S{i}",
                (
                    position[1],
                    position[2]
                ),
                xytext=(5, 5),
                textcoords="offset points"
            )

    ax4.set_xlabel("Y (m)")
    ax4.set_ylabel("Z (m)")

    ax4.set_xlim(
        -0.65, 0.65
    )

    ax4.set_ylim(
        0.15, 1.20
    )

    ax4.set_title(
        "Viewpoint Distribution"
    )

    ax4.legend(
        fontsize=8
    )

    ax4.grid(
        alpha=0.25
    )

    fig.suptitle(
        "NTU LCL | "
        "TM5-900 Joint-space Active Mapping",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT/"mapping_summary.png",
        dpi=180,
        bbox_inches="tight"
    )

    if show:

        plt.show(
            block=False
        )

        plt.pause(0.1)

    else:

        plt.close(fig)


# =====================================================
# 24. PER-CLASS MAPPING RESULTS
# =====================================================

def plot_class_growth(
    records,
    show=False
):

    names = [
        row["scan"]
        for row in records
    ]

    x = np.arange(
        len(names)
    )

    tomato = np.cumsum([
        row["new_tomato"]
        for row in records
    ])

    leaf = np.cumsum([
        row["new_leaf"]
        for row in records
    ])

    rigid = np.cumsum([
        row["new_rigid"]
        for row in records
    ])

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 10),
        sharex=True
    )

    axes[0].plot(
        x,
        tomato,
        "-o",
        color="firebrick"
    )

    axes[0].set_title(
        "Tomato Reconstruction Growth"
    )

    axes[1].plot(
        x,
        leaf,
        "-o",
        color="forestgreen"
    )

    axes[1].set_title(
        "Leaf Reconstruction Growth"
    )

    axes[2].plot(
        x,
        rigid,
        "-o",
        color="dimgray"
    )

    axes[2].set_title(
        "Rigid Structure Reconstruction Growth"
    )

    for ax in axes:

        ax.set_ylabel(
            "Semantic voxels"
        )

        ax.grid(
            alpha=0.25
        )

    axes[2].set_xticks(
        x, names
    )

    axes[2].set_xlabel(
        "Observation"
    )

    fig.suptitle(
        "NTU LCL | Per-class Mapping Analysis",
        fontsize=15
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT/"class_growth.png",
        dpi=180,
        bbox_inches="tight"
    )

    if show:

        plt.show(
            block=False
        )

        plt.pause(0.1)

    else:

        plt.close(fig)


# =====================================================
# 25. FINAL EXPERIMENT SUMMARY
# =====================================================

def print_summary(
    candidates,
    records,
    observations
):

    print(
        "\n===== ACTIVE MAPPING SUMMARY ====="
    )

    print(
        "Retained safe endpoint candidates:",
        len(candidates)
    )

    print(
        "Completed observations:",
        len(records)
    )

    for record in records:

        print(
            f"\n{record['scan']} | "
            f"{record['candidate']}"
        )

        print(
            f"  Route: {record['route']}"
        )

        print(
            "  Camera XYZ:",
            np.round([
                record["x"],
                record["y"],
                record["z"]
            ], 3)
        )

        print(
            f"  Yaw: "
            f"{record['yaw_deg']:.2f} deg"
        )

        print(
            f"  Pitch: "
            f"{record['pitch_deg']:.2f} deg"
        )

        print(
            f"  Roll: "
            f"{record['roll_deg']:.2f} deg"
        )

        print(
            f"  New ROI voxels: "
            f"{record['roi_new']}"
        )

        print(
            f"  Total ROI voxels: "
            f"{record['roi_total']}"
        )

    if not records:
        return

    initial = records[0]["roi_total"]
    final = records[-1]["roi_total"]

    improvement = (
        100*(final-initial)
        / max(initial, 1)
    )

    camera_distance = sum(
        r["camera_distance_m"]
        for r in records
    )

    joint_distance = sum(
        r["joint_distance_rad"]
        for r in records
    )

    xyz = np.array([
        v["eye"]
        for v in observations
    ])

    print(
        "\n===== FINAL STATISTICS ====="
    )

    print(
        "Initial ROI voxels:",
        initial
    )

    print(
        "Final ROI voxels:",
        final
    )

    print(
        "ROI voxel growth:",
        f"{improvement:.1f}%"
    )

    print(
        "Final tomato voxels:",
        sum(
            r["new_tomato"]
            for r in records
        )
    )

    print(
        "Final leaf voxels:",
        sum(
            r["new_leaf"]
            for r in records
        )
    )

    print(
        "Final rigid voxels:",
        sum(
            r["new_rigid"]
            for r in records
        )
    )

    print(
        "Camera travel distance:",
        round(camera_distance, 4),
        "m"
    )

    print(
        "Joint-space path length:",
        round(joint_distance, 4),
        "rad"
    )

    print(
        "Camera Y range:",
        np.round([
            xyz[:, 1].min(),
            xyz[:, 1].max()
        ], 4)
    )

    print(
        "Camera Z range:",
        np.round([
            xyz[:, 2].min(),
            xyz[:, 2].max()
        ], 4)
    )


# =====================================================
# 26. MAIN PROGRAM
# =====================================================

def main():

    global OUTPUT
    global MAX_LOOK_ANGLE

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--direct",
        action="store_true"
    )

    parser.add_argument(
        "--check-only",
        action="store_true"
    )

    parser.add_argument(
        "--plot",
        action="store_true"
    )

    parser.add_argument(
        "--no-logo",
        action="store_true"
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=NUM_SAMPLES
    )

    parser.add_argument(
        "--scans",
        type=int,
        default=MAX_SCANS
    )

    parser.add_argument(
        "--look-angle",
        type=float,
        default=MAX_LOOK_ANGLE
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT)
    )

    args = parser.parse_args()

    if args.samples < 1:

        parser.error(
            "--samples must be positive"
        )

    if args.scans < 1:

        parser.error(
            "--scans must be positive"
        )

    if not 0 < args.look_angle < 90:

        parser.error(
            "--look-angle must be "
            "between 0 and 90 degrees"
        )

    MAX_LOOK_ANGLE = args.look_angle

    OUTPUT = Path(args.output)

    # Keep each experiment separate
    # so previous results are not overwritten.
    stamp = time.strftime(
        "%Y%m%d_%H%M%S"
    )

    mode = (
        "check"
        if args.check_only
        else "scan"
    )

    OUTPUT = OUTPUT/f"{mode}_{stamp}"

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False
    )

    if args.direct:

        plt.switch_backend("Agg")

    p.connect(
        p.DIRECT
        if args.direct
        else p.GUI,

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

        if not args.direct:

            p.configureDebugVisualizer(
                p.COV_ENABLE_GUI,
                0
            )

            p.configureDebugVisualizer(
                p.COV_ENABLE_RENDERING,
                0
            )

        # -------------------------------------------------
        # Load existing greenhouse environment
        # -------------------------------------------------

        env.scene()

        robot, joints, flange = (
            env.load_robot()
        )

        # Create one fixed eye-in-hand camera.
        # Never recalibrate its mounting during scanning.
        camera = sc.EyeInHandCamera(
            robot,
            flange
        )

        ground = (
            env.HARD_IDS[0]
            if env.HARD_IDS
            else None
        )

        checker = ss.SafetyChecker(
            robot,
            joints,
            camera,
            ground
        )

        home_q = ss.get_q(
            robot,
            joints
        )

        # -------------------------------------------------
        # Initial safety check
        # -------------------------------------------------

        initial_safe, reason = (
            checker.check_current()
        )

        print(
            "\n===== INITIAL SAFETY ====="
        )

        print(
            "Initial state:",
            initial_safe,
            reason
        )

        print(
            "Initial camera:",
            np.round(
                camera.pose()[0],
                4
            )
        )

        if not initial_safe:

            print(
                "STOP: Unsafe initial state."
            )

            print(
                "No scanning movement executed."
            )

            return

        # -------------------------------------------------
        # Search camera viewpoints
        # -------------------------------------------------

        start = time.perf_counter()

        candidates, rejected = (
            search_candidates(
                robot,
                joints,
                camera,
                checker,
                home_q,
                args.samples
            )
        )

        save_candidates(
            candidates,
            rejected
        )

        # -------------------------------------------------
        # GUI configuration
        # -------------------------------------------------

        if not args.direct:

            env.setup_camera(
                SimpleNamespace(
                    yaw=GUI_YAW,
                    pitch=GUI_PITCH,
                    distance=GUI_DISTANCE
                )
            )

            p.configureDebugVisualizer(
                p.COV_ENABLE_RENDERING,
                1
            )

            time.sleep(0.2)

            ss.draw_safe_space()

            draw_roi()

            draw_candidates(
                candidates
            )

            if not args.no_logo:

                try:

                    eye, right, _ = (
                        env.camera_geometry()
                    )

                    env.project_logo(
                        robot,
                        eye,
                        right
                    )

                except Exception as error:

                    print(
                        "Logo warning:",
                        error
                    )

        # -------------------------------------------------
        # Candidate validation only
        # -------------------------------------------------

        if args.check_only:

            reachable = []

            print(
                "\n===== HOME PATH CHECK ====="
            )

            for view in candidates:

                safe, reason = (
                    checker.check_path(
                        home_q,
                        view["q"]
                    )
                )

                if safe:

                    reachable.append(
                        view["name"]
                    )

                    if not args.direct:

                        p.addUserDebugPoints(
                            [
                                view["eye"]
                                .tolist()
                            ],
                            [
                                [0.1, 0.35, 1.0]
                            ],
                            pointSize=7
                        )

            print(
                "Candidates with validated "
                "direct home path:",
                len(reachable),
                "/",
                len(candidates)
            )

            with open(
                OUTPUT/"reachable_views.json",
                "w"
            ) as file:

                json.dump(
                    reachable,
                    file,
                    indent=4
                )

            print(
                "No RGB-D scans executed."
            )

            print(
                "Results:",
                OUTPUT.resolve()
            )

            if args.direct:
                return

            while p.isConnected():

                env.update_robot_logos()

                time.sleep(0.03)

            return

        # -------------------------------------------------
        # Initialize semantic maps
        # -------------------------------------------------

        full_map = SemanticMap(
            VOXEL_SIZE
        )

        roi_map = SemanticMap(
            VOXEL_SIZE
        )

        records = []
        observations = []

        current_q = home_q.copy()

        used = set()
        frustum_ids = []

        # -------------------------------------------------
        # Initial observation S0
        # -------------------------------------------------

        tick = time.perf_counter()

        print(
            "\n===== S0 INITIAL SCAN ====="
        )

        initial_view = (
            current_observation(
                camera,
                robot,
                joints
            )
        )

        print_view(
            initial_view
        )

        observations.append(
            initial_view
        )

        if not args.direct:

            draw_selected_view(
                initial_view,
                "S0"
            )

            frustum_ids = (
                update_frustum(
                    camera,
                    frustum_ids
                )
            )

        stats = capture_scan(
            camera,
            robot,
            "S0",
            full_map,
            roi_map
        )

        records.append(
            make_record(
                "S0",
                "HOME",
                initial_view,
                stats,
                "INITIAL",
                0,
                0,
                0,
                time.perf_counter()-tick
            )
        )

        # -------------------------------------------------
        # Active multi-view scanning
        # -------------------------------------------------

        for scan_index in range(
            1,
            args.scans
        ):

            scan_name = (
                f"S{scan_index}"
            )

            tick = time.perf_counter()

            print(
                f"\n===== {scan_name} "
                "VIEW SELECTION ====="
            )

            candidate, route, score, checked = (
                select_next_view(
                    candidates,
                    observations,
                    current_q,
                    home_q,
                    checker,
                    used
                )
            )

            if candidate is None:

                print(
                    "No additional safe and "
                    "non-redundant view found."
                )

                print(
                    "Path candidates tested:",
                    checked
                )

                break

            print(
                "Selected:",
                candidate["name"]
            )

            print(
                "View score:",
                round(score, 4)
            )

            print(
                "Route:",
                route["type"]
            )

            # Remove old camera frustum
            # before the robot starts moving.
            if not args.direct:

                for item in frustum_ids:

                    p.removeUserDebugItem(
                        item
                    )

                frustum_ids.clear()

            # Execute previously validated route
            motion = execute_route(
                robot,
                joints,
                camera,
                route,
                args.direct
            )

            current_q = ss.get_q(
                robot,
                joints
            )

            # Final state check
            safe, reason = (
                checker.check_current()
            )

            if not safe:

                print(
                    "STOP: Final state check failed."
                )

                print(reason)

                break

            actual_view = (
                current_observation(
                    camera,
                    robot,
                    joints
                )
            )

            observations.append(
                actual_view
            )

            used.add(
                candidate["name"]
            )

            print_view(
                actual_view
            )

            if not args.direct:

                draw_selected_view(
                    actual_view,
                    scan_name
                )

                frustum_ids = (
                    update_frustum(
                        camera,
                        frustum_ids
                    )
                )

            # Capture one observation
            stats = capture_scan(
                camera,
                robot,
                scan_name,
                full_map,
                roi_map
            )

            # Save actual interpolated camera trajectory
            np.savez_compressed(
                OUTPUT/scan_name/"motion.npz",

                camera_path=(
                    motion["camera_path"]
                ),

                joint_path=(
                    motion["joint_path"]
                )
            )

            records.append(
                make_record(
                    scan_name,

                    candidate["name"],

                    actual_view,

                    stats,

                    route["type"],

                    score,

                    motion["camera_distance"],

                    motion["joint_distance"],

                    time.perf_counter()-tick
                )
            )

        # -------------------------------------------------
        # Save final maps
        # -------------------------------------------------

        full_cloud, roi_cloud = (
            save_results(
                full_map,
                roi_map,
                records,
                observations
            )
        )

        print_summary(
            candidates,
            records,
            observations
        )

        print(
            "\n===== ROI CLASS STATISTICS ====="
        )

        sc.print_statistics(
            roi_cloud
        )

        # -------------------------------------------------
        # Plot experimental results
        # -------------------------------------------------

        show = (
            args.plot
            and not args.direct
        )

        plot_results(
            full_cloud,
            roi_cloud,
            records,
            observations,
            candidates,
            show=show
        )

        plot_class_growth(
            records,
            show=show
        )

        print(
            "\nTotal wall time:",
            round(
                time.perf_counter()-start,
                3
            ),
            "s"
        )

        print(
            "Results:",
            OUTPUT.resolve()
        )

        if args.direct:
            return

        print(
            "\nActive scanning completed."
        )

        print(
            "Press Ctrl+C to exit."
        )

        while p.isConnected():

            env.update_robot_logos()

            if args.plot:

                plt.pause(0.03)

            else:

                time.sleep(0.03)

    except KeyboardInterrupt:

        print(
            "\nStopped by user."
        )

    finally:

        if p.isConnected():

            p.disconnect()


if __name__ == "__main__":

    main()
