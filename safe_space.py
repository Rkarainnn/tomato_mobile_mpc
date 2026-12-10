
import itertools
import numpy as np
import pybullet as p


# =====================================================
# 1. SAFE SPACE CONFIGURATION
# =====================================================

SAFE_MIN = np.array([
    -0.85,
    -0.70,
     0.00
])

SAFE_MAX = np.array([
    0.40,
    0.70,
    1.20
])

BOUNDARY_MARGIN = 0.005
SELF_MARGIN = 0.005
GROUND_MARGIN = 0.005

# Simplified camera housing radius
CAMERA_RADIUS = 0.035

PATH_STEP = np.radians(0.5)


# =====================================================
# 2. ROBOT STATE
# =====================================================

def get_q(robot, joints):

    return np.array([
        p.getJointState(robot, j)[0]
        for j in joints
    ])


def set_q(robot, joints, q):

    for j, angle in zip(joints, q):

        p.resetJointState(
            robot,
            j,
            float(angle),
            targetVelocity=0
        )

    p.performCollisionDetection()


def get_joint_limits(robot, joints):

    lower = []
    upper = []

    for j in joints:

        info = p.getJointInfo(
            robot, j
        )

        lo = float(info[8])
        hi = float(info[9])

        if lo >= hi:

            lo = -2*np.pi
            hi = 2*np.pi

        lower.append(lo)
        upper.append(hi)

    return (
        np.array(lower),
        np.array(upper)
    )


# =====================================================
# 3. COLLISION LINKS
# =====================================================

def collision_links(robot):

    links = []

    for link in range(
        -1,
        p.getNumJoints(robot)
    ):

        shapes = p.getCollisionShapeData(
            robot, link
        )

        if shapes:
            links.append(link)

    return links


# =====================================================
# 4. SAFE REGION VISUALIZATION
# =====================================================

def draw_safe_space():

    corners = np.array(
        list(itertools.product(
            [SAFE_MIN[0], SAFE_MAX[0]],
            [SAFE_MIN[1], SAFE_MAX[1]],
            [SAFE_MIN[2], SAFE_MAX[2]]
        ))
    )

    color = [0.12, 0.48, 0.95]

    for i in range(8):

        for j in range(i+1, 8):

            diff = np.count_nonzero(
                np.abs(
                    corners[i]-corners[j]
                ) > 1e-8
            )

            if diff == 1:

                p.addUserDebugLine(
                    corners[i].tolist(),
                    corners[j].tolist(),
                    lineColorRGB=color,
                    lineWidth=2,
                    lifeTime=0
                )

    p.addUserDebugText(
        "Known Free Space",
        [
            SAFE_MIN[0],
            SAFE_MAX[1],
            SAFE_MAX[2]+0.04
        ],
        textColorRGB=color,
        textSize=1.2
    )


# =====================================================
# 5. SAFETY CHECKER
# =====================================================

class SafetyChecker:

    def __init__(
        self,
        robot,
        joints,
        camera,
        ground_id
    ):

        self.robot = robot
        self.joints = joints
        self.camera = camera
        self.ground = ground_id

        self.links = collision_links(
            robot
        )

        if not self.links:

            raise RuntimeError(
                "No robot collision shapes found."
            )

        self.lower, self.upper = (
            get_joint_limits(
                robot,
                joints
            )
        )

        self.parent = {
            -1: None
        }

        for j in range(
            p.getNumJoints(robot)
        ):

            self.parent[j] = (
                p.getJointInfo(
                    robot, j
                )[16]
            )

        # Exclude mounting and directly adjacent
        # rigidly connected links from self checks.
        self.self_pairs = []

        for a, b in itertools.combinations(
            self.links, 2
        ):

            if self._adjacent(a, b):
                continue

            self.self_pairs.append((a, b))

        print(
            "Collision links:",
            self.links
        )

        print(
            "Self collision pairs:",
            len(self.self_pairs)
        )

    # -------------------------------------------------
    # Links connected through fixed joints or one
    # movable joint may have intended overlap.
    # -------------------------------------------------

    def _ancestors(self, link):

        result = {link: 0}
        count = 0

        while link != -1:

            joint_type = (
                p.getJointInfo(
                    self.robot, link
                )[2]
            )

            if joint_type != p.JOINT_FIXED:

                count += 1

            link = self.parent[link]
            result[link] = count

        return result

    def _adjacent(self, a, b):

        aa = self._ancestors(a)
        bb = self._ancestors(b)

        distance = min(
            aa[k]+bb[k]
            for k in aa.keys() & bb.keys()
        )

        return distance <= 1

    # -------------------------------------------------
    # Check the current configuration
    # -------------------------------------------------

    def check_current(self):

        q = get_q(
            self.robot,
            self.joints
        )

        if (
            np.any(q < self.lower-1e-6)
            or np.any(q > self.upper+1e-6)
        ):

            return False, "Joint limit"

        # Full robot bounding boxes
        for link in self.links:

            lo, hi = p.getAABB(
                self.robot,
                link
            )

            lo = np.asarray(lo)
            hi = np.asarray(hi)

            lower = (
                SAFE_MIN
                + BOUNDARY_MARGIN
            )

            upper = (
                SAFE_MAX
                - BOUNDARY_MARGIN
            )

            # Ground mounting contact exception
            if link in [-1, 0]:

                lower[2] = (
                    SAFE_MIN[2]-0.01
                )

            if np.any(lo < lower):

                return (
                    False,
                    f"Link {link} below boundary: "
                    f"{np.round(lo, 3)}"
                )

            if np.any(hi > upper):

                return (
                    False,
                    f"Link {link} above boundary: "
                    f"{np.round(hi, 3)}"
                )

        # Camera housing approximation
        eye, forward, up = (
            self.camera.pose()
        )

        margin = (
            CAMERA_RADIUS
            + BOUNDARY_MARGIN
        )

        if (
            np.any(eye-margin < SAFE_MIN)
            or np.any(eye+margin > SAFE_MAX)
        ):

            return (
                False,
                "Camera outside safe space"
            )

        # Non-adjacent link self collision
        for a, b in self.self_pairs:

            contacts = p.getClosestPoints(
                self.robot,
                self.robot,
                distance=SELF_MARGIN,
                linkIndexA=a,
                linkIndexB=b
            )

            if contacts:

                return (
                    False,
                    f"Self collision: {a}, {b}"
                )

        # Known platform / ground
        if self.ground is not None:

            contacts = p.getClosestPoints(
                self.robot,
                self.ground,
                distance=GROUND_MARGIN
            )

            for contact in contacts:

                link = contact[3]

                if link in [-1, 0]:

                    continue

                if contact[8] < GROUND_MARGIN:

                    return (
                        False,
                        f"Platform clearance: "
                        f"link {link}"
                    )

        return True, "SAFE"

    # -------------------------------------------------
    # Check an arbitrary configuration
    # -------------------------------------------------

    def check_configuration(self, q):

        original = get_q(
            self.robot,
            self.joints
        )

        try:

            set_q(
                self.robot,
                self.joints,
                q
            )

            return self.check_current()

        finally:

            set_q(
                self.robot,
                self.joints,
                original
            )

    # -------------------------------------------------
    # Check the complete interpolated joint path
    # -------------------------------------------------

    def check_path(self, q_start, q_goal):

        original = get_q(
            self.robot,
            self.joints
        )

        max_delta = np.max(
            np.abs(q_goal-q_start)
        )

        samples = max(
            2,
            int(np.ceil(
                max_delta/PATH_STEP
            ))+1
        )

        try:

            for alpha in np.linspace(
                0, 1, samples
            ):

                q = (
                    (1-alpha)*q_start
                    + alpha*q_goal
                )

                set_q(
                    self.robot,
                    self.joints,
                    q
                )

                safe, reason = (
                    self.check_current()
                )

                if not safe:

                    return (
                        False,
                        f"s={alpha:.3f}: {reason}"
                    )

            return (
                True,
                f"SAFE ({samples} samples)"
            )

        finally:

            set_q(
                self.robot,
                self.joints,
                original
            )


# =====================================================
# 6. INTERPOLATED SIMULATION MOVEMENT
# =====================================================

def move_kinematic(
    robot,
    joints,
    q_start,
    q_goal,
    callback=None,
    delay=0.015
):

    import time

    max_delta = np.max(
        np.abs(q_goal-q_start)
    )

    samples = max(
        2,
        int(np.ceil(
            max_delta/PATH_STEP
        ))+1
    )

    for alpha in np.linspace(
        0, 1, samples
    ):

        q = (
            (1-alpha)*q_start
            + alpha*q_goal
        )

        set_q(robot, joints, q)

        if callback is not None:

            callback()

        if delay > 0:

            time.sleep(delay)
