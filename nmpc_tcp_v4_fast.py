
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import casadi as ca
import pybullet as p

import nmpc_baseline as baseline
import nmpc_rigid_v4 as v4
import symbolic_collision as sc
import tm5_greenhouse_scene as scene
import virtual_tool as vt
import local_geometry_refinement as refinement


# =====================================================
# 1. PARAMETERS
# =====================================================

SOURCE = Path("results/tool_kinematics_v2")
OUTPUT = Path("results/nmpc_tcp_v4_fast")

HOME = np.radians([0, -45, 90, 0, 45, 0])

N = 5
DT = 0.1

VELOCITY_LIMIT = 0.35

HARD_MARGIN = 0.020
SOLVER_MARGIN = 0.021

TARGET_GAP = 0.002
TARGET_SOLVER_MARGIN = 0.001

LOCAL_BUFFER = 0.025
SELF_MARGIN = 0.003

POSITION_TOL = 0.003
DIRECTION_TOL = np.radians(5)
STOP_VELOCITY = 0.01

PATH_STEP = np.radians(0.5)

SUBSTEPS = 2
MAX_REPLANS = 3

W_POSITION = 150.0
W_DIRECTION = 15.0
W_REFERENCE = 2.0
W_TERMINAL_REFERENCE = 10.0
W_VELOCITY = 0.1
W_SMOOTH = 0.5

W_TERMINAL_POSITION = 500.0
W_TERMINAL_DIRECTION = 60.0
W_TERMINAL_VELOCITY = 5.0

TOOL_INDEX = 7
ADAPTER_INDEX = 8
CAPSULE_COUNT = 9


# =====================================================
# 2. LOAD KINEMATICS
# =====================================================

def load_models():

    meta = json.loads(
        (SOURCE / "tool_kinematics_metadata.json").read_text()
    )

    if not meta["kinematics_validation_passed"]:
        raise RuntimeError("TCP kinematics not validated.")

    radii = np.asarray(
        meta["capsule_radii_m"],
        dtype=float
    )

    assert len(radii) == CAPSULE_COUNT

    if not np.isclose(meta["tcp_length_m"], vt.TCP_LENGTH):
        raise RuntimeError("TCP model length mismatch.")

    if not np.allclose(
        meta["tool_axis_flange"], vt.TOOL_AXIS
    ):
        raise RuntimeError("Tool axis mismatch.")

    tcp = ca.Function.load(
        str(SOURCE / "tcp_position.casadi")
    )

    direction = ca.Function.load(
        str(SOURCE / "tcp_direction.casadi")
    )

    capsule_fk = ca.Function.load(
        str(SOURCE / "capsule_fk_9.casadi")
    )

    return tcp, direction, capsule_fk, radii, meta


# =====================================================
# 3. ENVIRONMENT AND TARGET
# =====================================================

def create_environment(target_id):

    environment = sc.load_environment()

    database = v4.EnvironmentDatabase(
        environment
    )

    matches = [
        (i, item)
        for i, item in enumerate(database.items)
        if item["category"] == "tomatoes"
        and item["id"] == target_id
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Cannot identify target {target_id}. "
            f"Available tomatoes: "
            f"{[x['id'] for x in database.items if x['category'] == 'tomatoes']}"
        )

    target_index, item = matches[0]

    parameters = np.asarray(
        item["parameters"],
        dtype=float
    ).reshape(-1)

    if len(parameters) != 4:
        raise RuntimeError("Invalid tomato sphere model.")

    center = parameters[:3]
    radius = float(parameters[3])

    desired_direction = np.array([
        1., 0., 0.
    ])

    target = center - (
        radius + TARGET_GAP
    ) * desired_direction

    return (
        database,
        target_index,
        center,
        radius,
        target,
        desired_direction
    )


# =====================================================
# 4. INDIVIDUAL CAPSULE COLLISION FUNCTIONS
# =====================================================

def create_pair_functions(capsule_fk, radii):

    helper = SimpleNamespace()

    capsules = [
        {"radius_m": float(radius)}
        for radius in radii
    ]

    # Reuse the validated V4 symbolic geometry.

    v4.RigidNMPC.initialize_pair_functions(
        helper,
        capsule_fk,
        capsules
    )

    return helper.pair_functions


# =====================================================
# 5. LINK-WISE OBSTACLE SELECTION
# =====================================================

class CollisionModel:

    def __init__(
        self,
        database,
        capsule_fk,
        radii,
        functions,
        target_index
    ):

        self.database = database
        self.capsule_fk = capsule_fk
        self.radii = radii
        self.functions = functions
        self.target_index = target_index

        self.lower = np.asarray(database.lower)
        self.upper = np.asarray(database.upper)

        self.map_cache = {}

    def geometry(self, q):

        A, B = self.capsule_fk(q)

        return np.asarray(A), np.asarray(B)

    def distance_matrix(self, q):

        A, B = self.geometry(q)

        lower = (
            np.minimum(A, B).T
            - self.radii[:, None]
        )

        upper = (
            np.maximum(A, B).T
            + self.radii[:, None]
        )

        gap = np.maximum(
            lower[:, None, :] - self.upper[None, :, :],
            self.lower[None, :, :] - upper[:, None, :]
        )

        gap = np.maximum(gap, 0)

        return np.linalg.norm(
            gap, axis=2
        )

    def select_pairs(self, trajectory):

        pairs = {
            (TOOL_INDEX, self.target_index)
        }

        for q in trajectory:

            distances = self.distance_matrix(q)

            links, obstacles = np.where(
                distances <= HARD_MARGIN + LOCAL_BUFFER
            )

            pairs.update(
                (int(i), int(j))
                for i, j in zip(links, obstacles)
            )

        return pairs

    def margin(self, link, obstacle, solver=False):

        # Only the tool itself receives special
        # clearance against the selected tomato.

        if (
            link == TOOL_INDEX
            and obstacle == self.target_index
        ):

            return (
                TARGET_SOLVER_MARGIN
                if solver else 0.0
            )

        return (
            SOLVER_MARGIN
            if solver else HARD_MARGIN
        )

    def grouped_pairs(self, pairs):

        groups = {}

        for link, obstacle in sorted(pairs):

            kind = self.database.items[
                obstacle
            ]["kind"]

            groups.setdefault(
                (link, kind), []
            ).append(obstacle)

        return groups

    def mapped_function(self, kind, count):

        key = (kind, count)

        if key not in self.map_cache:

            self.map_cache[key] = (
                self.functions[kind].map(count)
            )

        return self.map_cache[key]

    def evaluate(self, q):

        A, B = self.geometry(q)

        lower_bound = self.distance_matrix(q)

        links, obstacles = np.where(
            lower_bound <= 0.040
        )

        pairs = set(
            zip(
                links.tolist(),
                obstacles.tolist()
            )
        )

        pairs.add(
            (TOOL_INDEX, self.target_index)
        )

        violations = set()
        target_clearance = None

        for (link, kind), indices in (
            self.grouped_pairs(pairs).items()
        ):

            count = len(indices)

            function = self.mapped_function(
                kind, count
            )

            parameters = ca.DM(
                self.database.parameters(indices)
            )

            distances = function(

                ca.repmat(A[:, link], 1, count),

                ca.repmat(B[:, link], 1, count),

                ca.DM.ones(1, count)
                * float(self.radii[link]),

                parameters
            )

            distances = np.asarray(
                distances
            ).reshape(-1)

            for obstacle, distance in zip(
                indices, distances
            ):

                if not np.isfinite(distance):
                    raise RuntimeError(
                        "Nonfinite collision distance."
                    )

                if (
                    link == TOOL_INDEX
                    and obstacle == self.target_index
                ):

                    target_clearance = float(distance)

                margin = self.margin(
                    link, obstacle
                )

                if distance < margin - 1e-6:

                    violations.add(
                        (link, obstacle)
                    )

        return violations, target_clearance


# =====================================================
# 6. TCP NMPC
# =====================================================

class TCPController:

    def __init__(
        self,
        tcp,
        direction,
        collision,
        lower,
        upper,
        velocity
    ):

        self.tcp = tcp
        self.direction = direction
        self.collision = collision

        self.lower = lower
        self.upper = upper

        self.velocity = np.minimum(
            velocity,
            VELOCITY_LIMIT
        )

        self.guess = np.zeros((6, N))

        self.solver = None
        self.cache_key = None

        self.substeps = SUBSTEPS

    def predict(self, q, controls):

        states = [q.copy()]

        for k in range(N):

            states.append(
                states[-1] + DT*controls[:, k]
            )

        return np.asarray(states)

    def build_solver(self, active_pairs):

        key = (
            self.substeps,
            tuple(sorted(active_pairs))
        )

        if key == self.cache_key:
            return

        U = ca.MX.sym("U", 6, N)

        # q, target position, target direction,
        # previous joint velocity

        P = ca.MX.sym("P", 18)

        q = P[:6]
        target = P[6:9]
        desired = P[9:12]
        previous_u = P[12:18]

        objective = 0

        constraints = []
        lower_g = []
        upper_g = []

        groups = []

        for (link, kind), indices in (
            self.collision.grouped_pairs(
                active_pairs
            ).items()
        ):

            count = len(indices)

            function = self.collision.mapped_function(
                kind, count
            )

            parameters = ca.DM(
                self.collision.database.parameters(
                    indices
                )
            )

            margins = [
                self.collision.margin(
                    link, obstacle, solver=True
                )
                for obstacle in indices
            ]

            groups.append((
                link,
                function,
                parameters,
                count,
                margins
            ))

        for k in range(N):

            u = U[:, k]

            q_before = q

            q = q + DT*u

            position_error = (
                self.tcp(q) - target
            )

            direction_error = (
                self.direction(q) - desired
            )

            objective += (

                W_POSITION
                * ca.sumsqr(position_error)

                + W_DIRECTION
                * ca.sumsqr(direction_error)

                + W_REFERENCE
                * ca.sumsqr(
                    q - ca.DM(self.q_reference)
                )

                + W_VELOCITY
                * ca.sumsqr(u)

                + W_SMOOTH
                * ca.sumsqr(u-previous_u)
            )

            previous_u = u

            constraints.append(q)

            lower_g.extend(
                self.lower.tolist()
            )

            upper_g.extend(
                self.upper.tolist()
            )

            for s in range(
                1, self.substeps+1
            ):

                alpha = s/self.substeps

                q_check = (
                    q_before
                    + alpha*(q-q_before)
                )

                A, B = (
                    self.collision.capsule_fk(
                        q_check
                    )
                )

                for (
                    link,
                    function,
                    parameters,
                    count,
                    margins
                ) in groups:

                    distances = function(

                        ca.repmat(
                            A[:, link], 1, count
                        ),

                        ca.repmat(
                            B[:, link], 1, count
                        ),

                        ca.DM.ones(1, count)
                        * float(
                            self.collision.radii[link]
                        ),

                        parameters
                    )

                    constraints.append(
                        ca.vec(distances)
                    )

                    lower_g.extend(margins)

                    upper_g.extend(
                        [np.inf]*count
                    )

        objective += (

            W_TERMINAL_POSITION
            * ca.sumsqr(self.tcp(q)-target)

            + W_TERMINAL_DIRECTION
            * ca.sumsqr(
                self.direction(q)-desired
            )

            + W_TERMINAL_REFERENCE
            * ca.sumsqr(
                q - ca.DM(self.q_reference)
            )

            + W_TERMINAL_VELOCITY
            * ca.sumsqr(U[:, -1])
        )

        problem = {

            "x": ca.vec(U),

            "p": P,

            "f": objective,

            "g": ca.vertcat(*constraints)
        }

        options = {

            "ipopt.print_level": 0,

            "ipopt.sb": "yes",

            "print_time": False,

            "ipopt.max_iter": 100,
            "ipopt.max_cpu_time": 5.0,
            "ipopt.acceptable_constr_viol_tol": 1e-6,

            "ipopt.tol": 1e-6,

            "ipopt.acceptable_tol": 1e-5,

            "ipopt.acceptable_iter": 5,

            "ipopt.hessian_approximation":
                "limited-memory"
        }

        self.solver = ca.nlpsol(

            "tcp_nmpc",

            "ipopt",

            problem,

            options
        )

        self.lower_g = np.asarray(lower_g)
        self.upper_g = np.asarray(upper_g)

        self.cache_key = key

    def solve(
        self,
        q,
        target,
        desired,
        previous_u,
        active_pairs
    ):

        self.build_solver(active_pairs)

        params = np.r_[
            q,
            target,
            desired,
            previous_u
        ]

        start = time.perf_counter()

        result = self.solver(

            x0=self.guess.reshape(
                -1, order="F"
            ),

            p=params,

            lbx=np.tile(
                -self.velocity, N
            ),

            ubx=np.tile(
                self.velocity, N
            ),

            lbg=self.lower_g,

            ubg=self.upper_g
        )

        solve_ms = (
            time.perf_counter()-start
        )*1000

        stats = self.solver.stats()

        print(

            "IPOPT:", stats["return_status"],

            "| Iterations:", stats["iter_count"],

            "| Time:", round(solve_ms, 2),

            "ms",

            flush=True
        )

        if not stats["success"]:

            raise RuntimeError(
                stats["return_status"]
            )

        controls = np.asarray(
            result["x"]
        ).reshape(6, N, order="F")

        g = np.asarray(
            result["g"]
        ).reshape(-1)

        if not np.isfinite(controls).all():
            raise RuntimeError("Invalid control solution.")

        if not np.isfinite(g).all():
            raise RuntimeError("Invalid constraint values.")

        if np.any(g < self.lower_g-1e-5):
            raise RuntimeError("Lower constraint violation.")

        if np.any(g > self.upper_g+1e-5):
            raise RuntimeError("Upper constraint violation.")

        if np.any(
            np.abs(controls)
            > self.velocity[:, None]+1e-6
        ):
            raise RuntimeError("Velocity violation.")

        return (
            controls,
            self.predict(q, controls),
            solve_ms
        )

    def accept(self, controls):

        self.guess = np.hstack([
            controls[:, 1:],
            controls[:, -1:]
        ])


# =====================================================
# 7. FULL SAMPLED COLLISION VALIDATION
# =====================================================

class FullValidator:

    def __init__(
        self,
        robot,
        joints,
        flange,
        tool,
        adapter,
        links,
        lower,
        upper,
        collision
    ):

        self.robot = robot
        self.joints = joints
        self.flange = flange

        self.tool = tool
        self.adapter = adapter

        self.collision = collision

        self.hard_ids = list(scene.HARD_IDS)

        self.base_validator = (
            baseline.CollisionValidator(
                robot,
                joints,
                links,
                lower,
                upper,
                self.hard_ids[0]
            )
        )

    def set_q(self, q):

        baseline.set_q(
            self.robot,
            self.joints,
            q
        )

        vt.update_tool(
            self.robot,
            self.flange,
            self.tool
        )

        p.performCollisionDetection()

    def actual_geometry_valid(self):

        valid, reason = (
            self.base_validator.check_current()
        )

        if not valid:
            return False, str(reason)

        # Original robot versus rigid scene.
        # Ground handled by original validator.

        for obstacle in self.hard_ids[1:]:

            points = p.getClosestPoints(

                self.robot,

                obstacle,

                SELF_MARGIN
            )

            if any(
                x[8] < SELF_MARGIN
                for x in points
            ):

                return (
                    False,
                    "Robot vs rigid scene"
                )

        # Tool and adapter self-collision.

        for name, body in [

            ("Tool", self.tool),

            ("Adapter", self.adapter)
        ]:

            for link in range(
                -1,
                p.getNumJoints(self.robot)
            ):

                # Fixed mechanical interface only.
                if name == "Adapter" and link == 6:
                    continue

                points = p.getClosestPoints(

                    body,

                    self.robot,

                    SELF_MARGIN,

                    linkIndexB=link
                )

                if any(
                    x[8] < SELF_MARGIN
                    for x in points
                ):

                    return (

                        False,

                        f"{name} vs robot link {link}"
                    )

            for obstacle in self.hard_ids:

                points = p.getClosestPoints(

                    body,

                    obstacle,

                    HARD_MARGIN
                )

                if any(
                    x[8] < HARD_MARGIN
                    for x in points
                ):

                    return (

                        False,

                        f"{name} vs rigid scene"
                    )

        return True, "PASS"

    def validate_prediction(self, trajectory):

        initial_q = np.asarray([

            p.getJointState(
                self.robot, j
            )[0]

            for j in self.joints
        ])

        violations = set()

        try:

            for a, b in zip(
                trajectory[:-1],
                trajectory[1:]
            ):

                steps = max(

                    1,

                    int(np.ceil(

                        np.max(np.abs(b-a))
                        / PATH_STEP
                    ))
                )

                for s in range(steps+1):

                    q = a + (s/steps)*(b-a)

                    current, _ = (
                        self.collision.evaluate(q)
                    )

                    violations.update(current)

                    if current:

                        return (
                            False,
                            violations,
                            "Environment clearance violation"
                        )

                    self.set_q(q)

                    valid, reason = (
                        self.actual_geometry_valid()
                    )

                    if not valid:

                        return (
                            False,
                            violations,
                            reason
                        )

            return True, violations, "PASS"

        finally:

            self.set_q(initial_q)


# =====================================================
# 8. MAIN EXPERIMENT
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        default="T1"
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=50
    )

    parser.add_argument(
        "--resume", action="store_true"
    )

    args = parser.parse_args()

    if args.max_steps < 1:
        parser.error("max-steps must be positive.")

    (
        tcp,
        direction,
        capsule_fk,
        radii,
        meta
    ) = load_models()

    (
        database,
        target_index,
        center,
        radius,
        target,
        desired
    ) = refinement.create_environment(args.target)

    approach_path = Path(
        f"results/tcp_validated_approach/"
        f"{args.target}/validated_approach.json"
    )

    approach = json.loads(
        approach_path.read_text()
    )

    selected = approach["selected"]

    if not selected or not selected["path_valid"]:
        raise RuntimeError(
            "No validated approach path."
        )

    candidate = selected["candidate"]

    target = np.asarray(
        candidate["target_m"],
        dtype=float
    )

    desired = np.asarray(
        candidate["direction"],
        dtype=float
    )

    q_reference = np.asarray(
        candidate["best"]["q_rad"],
        dtype=float
    )

    print("\\n===== SELECTED APPROACH =====")
    print("Yaw:", candidate["yaw_deg"])
    print("Elevation:", candidate["elevation_deg"])
    print("Reference q:", np.rad2deg(q_reference))


    pair_functions = create_pair_functions(

        capsule_fk,
        radii
    )

    collision = CollisionModel(

        database,

        capsule_fk,

        radii,

        pair_functions,

        target_index
    )

    start_q = HOME.copy()
    start_u = np.zeros(6)
    previous_steps = 0

    if args.resume:

        path = (
            Path("results/nmpc_tcp_v3")
            / args.target
            / "rigid_trajectory.npz"
        )

        with np.load(path) as data:

            if not np.allclose(
                data["target_m"], target, atol=1e-7
            ):
                raise RuntimeError("Target mismatch.")

            start_q = data["q_rad"][-1].copy()
            previous_steps = len(data["q_rad"]) - 1

            if len(data["u_rad_s"]):
                start_u = data["u_rad_s"][-1].copy()

        if not np.isfinite(start_q).all():
            raise RuntimeError("Invalid saved joints.")

        if not np.isfinite(start_u).all():
            raise RuntimeError("Invalid saved velocity.")

        print("\n===== RESUME =====")
        print("Previous accepted steps:", previous_steps)
        print("Start q:", np.rad2deg(start_q))

    p.connect(p.DIRECT)

    try:

        p.setRealTimeSimulation(0)

        scene.scene()

        robot = p.loadURDF(

            str(scene.URDF),

            basePosition=[0, 0, 0],

            useFixedBase=True,

            flags=p.URDF_USE_SELF_COLLISION
        )

        (
            joints,
            names,
            lower,
            upper,
            velocity,
            links
        ) = baseline.get_robot_info(robot)

        if list(names) != meta["joint_names"]:
            raise RuntimeError("Joint order mismatch.")

        flange = links["flange"]

        lower = np.asarray(lower)
        upper = np.asarray(upper)
        velocity = np.asarray(velocity)

        baseline.set_q(
            robot, joints, start_q
        )

        tool = vt.create_tool(
            robot, flange
        )

        adapter = vt.ADAPTER_IDS[tool]

        validator = FullValidator(

            robot, joints, flange,

            tool, adapter, links,

            lower, upper, collision
        )

        validator.set_q(start_q)

        valid, reason = (
            validator.actual_geometry_valid()
        )

        violations, _ = collision.evaluate(start_q)

        if not valid or violations:

            print("HOME FAIL:", reason)

            for link, obstacle in violations:

                print(

                    "Capsule:", link,

                    "Obstacle:",
                    database.items[obstacle]["id"]
                )

            raise RuntimeError(
                "Home configuration rejected."
            )

        print("\n===== START CONFIGURATION VALIDATION =====")
        print("PASS")

        controller = TCPController(

            tcp, direction, collision,

            lower, upper, velocity
        )

        controller.q_reference = q_reference

        q = start_q.copy()

        controller.guess = np.tile(
            np.clip(
                (q_reference-q)/(N*DT),
                -controller.velocity,
                controller.velocity
            )[:, None],
            (1, N)
        )

        previous_u = start_u.copy()

        def position(q):

            return np.asarray(
                tcp(q)
            ).reshape(3)

        def angle(q):

            a = np.asarray(
                direction(q)
            ).reshape(3)

            return float(np.arccos(

                np.clip(
                    np.dot(a, desired),
                    -1., 1.
                )
            ))

        Q = [q.copy()]
        U = []
        P = [position(q)]

        solve_times = []
        cycle_times = []
        gaps = []

        status = "MAX_STEPS"

        initial_error = np.linalg.norm(
            position(q)-target
        )

        print("\n===== TCP TASK =====")

        print("Target:", args.target)
        print("Tomato center:", center)
        print("Bounding sphere radius:", radius)
        print("TCP goal:", target)
        print("Desired direction:", desired)
        print("Capsules:", CAPSULE_COUNT)

        print(
            "Initial error:",
            initial_error*1000,
            "mm"
        )

        # Unconstrained warm-start candidate.
        # It is never executed without validation.

        print("\n===== WARM START =====")

        try:

            warm_u, _, _ = controller.solve(

                q,

                target,

                desired,

                previous_u,

                set()
            )

            controller.guess = warm_u

            print("Warm start: PASS")

        except RuntimeError as error:

            print("Warm start warning:", error)

        print("\n===== TCP NMPC =====")

        for step in range(args.max_steps):

            cycle_start = time.perf_counter()

            nominal = controller.predict(

                q,

                controller.guess
            )

            active = collision.select_pairs(
                nominal
            )

            accepted = False
            step_solver_ms = 0.0

            for attempt in range(MAX_REPLANS):

                print(

                    f"Step {step+1:03d}",

                    "| Attempt:", attempt+1,

                    "| Pairs:", len(active),

                    "| Constraints:",

                    len(active)*N*controller.substeps,

                    flush=True
                )

                try:

                    controls, trajectory, solve_ms = (
                        controller.solve(

                            q,

                            target,

                            desired,

                            previous_u,

                            active
                        )
                    )

                except RuntimeError as error:

                    print("Solver retry:", error)

                    if "NonIpopt_Exception_Thrown" in str(error):
                        status = "INTERRUPTED_OR_SOLVER_EXCEPTION"
                        break

                    if attempt == MAX_REPLANS-1:

                        status = "SOLVER_FAILED"

                        break

                    if attempt == 0:

                        controller.guess *= 0.5

                    elif attempt == 1:

                        controller.guess[:] = 0.0

                    else:

                        controller.guess = np.tile(
                            np.clip(
                                (q_reference-q)/(N*DT),
                                -controller.velocity,
                                controller.velocity
                            )[:, None],
                            (1, N)
                        )

                    active.update(
                        collision.select_pairs(
                            controller.predict(
                                q,
                                controller.guess
                            )
                        )
                    )

                    continue

                step_solver_ms += solve_ms

                valid, violations, reason = (
                    validator.validate_prediction(
                        trajectory
                    )
                )

                if valid:

                    accepted = True

                    break

                additional = violations-active

                if additional:

                    active.update(additional)

                    controller.guess = controls.copy()

                    print(
                        "Added collision pairs:",
                        len(additional)
                    )

                elif violations and controller.substeps < 8:

                    controller.substeps *= 2

                    controller.guess = controls.copy()

                    print(
                        "Sampling increased:",
                        controller.substeps
                    )

                else:

                    status = "COLLISION_REJECTED"

                    print(reason)

                    break

            if not accepted:

                if status == "MAX_STEPS":
                    status = "COLLISION_REJECTED"

                print(
                    "No accepted motion. Stopping."
                )

                break

            q = trajectory[1].copy()

            previous_u = controls[:, 0].copy()

            validator.set_q(q)

            controller.accept(controls)

            Q.append(q.copy())

            U.append(previous_u.copy())

            P.append(position(q))

            _, gap = collision.evaluate(q)

            gaps.append(gap)

            error = np.linalg.norm(
                position(q)-target
            )

            orientation_error = angle(q)

            max_velocity = np.max(
                np.abs(previous_u)
            )

            cycle_ms = (
                time.perf_counter()-cycle_start
            )*1000

            solve_times.append(step_solver_ms)
            cycle_times.append(cycle_ms)

            print(

                f"Accepted {step+1:03d}",

                f"| TCP error: {error*1000:.3f} mm",

                f"| Direction: {np.degrees(orientation_error):.2f} deg",

                f"| Fruit gap: {gap*1000:.3f} mm",

                f"| Velocity: {max_velocity:.4f} rad/s",

                f"| Cycle: {cycle_ms:.2f} ms",

                flush=True
            )

            if (

                error <= POSITION_TOL

                and orientation_error <= DIRECTION_TOL

                and 0 <= gap <= 0.003

                and max_velocity <= STOP_VELOCITY
            ):

                status = "GOAL_REACHED"

                break

        final_error = np.linalg.norm(
            position(q)-target
        )

        _, final_gap = collision.evaluate(q)

        result_dir = OUTPUT / args.target

        result_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        summary = {

            "controller": "TCP Adaptive Approach NMPC V4 Fast",

            "local_geometry_refinement": True,

            "approach_yaw_deg":
                candidate["yaw_deg"],

            "approach_elevation_deg":
                candidate["elevation_deg"],

            "reference_q_rad":
                q_reference.tolist(),

            "reference_path_sampled_validation":
                True,

            "status": status,
            "resumed_from_v3": args.resume,
            "previous_accepted_steps": previous_steps,
            "prediction_horizon": N,
            "local_buffer_m": LOCAL_BUFFER,
            "hard_margin_m": HARD_MARGIN,

            "target_id": args.target,

            "target_m": target.tolist(),

            "tomato_center_m": center.tolist(),

            "tomato_radius_m": radius,

            "tcp_length_m": vt.TCP_LENGTH,

            "capsule_count": CAPSULE_COUNT,

            "initial_error_mm":
                float(initial_error*1000),

            "final_error_mm":
                float(final_error*1000),

            "final_direction_error_deg":
                float(np.degrees(angle(q))),

            "final_target_clearance_mm":
                float(final_gap*1000),

            "final_velocity_rad_s":
                float(np.max(np.abs(previous_u))),

            "executed_steps": len(U),

            "simulated_duration_s":
                len(U)*DT,

            "mean_solver_time_ms":
                float(np.mean(solve_times))
                if solve_times else None,

            "mean_control_cycle_ms":
                float(np.mean(cycle_times))
                if cycle_times else None,

            "leaves_treated_as_rigid": True,

            "sampled_validation_only": True,

            "physical_contact_validated": False,

            "occupancy_validation": False,

            "camera_attachment_validated": False,

            "real_robot_safety_validated": False
        }

        (
            result_dir / "rigid_summary.json"
        ).write_text(

            json.dumps(summary, indent=4),

            encoding="utf-8"
        )

        np.savez_compressed(

            result_dir / "rigid_trajectory.npz",

            q_rad=np.asarray(Q),

            u_rad_s=np.asarray(U).reshape(-1, 6),

            position_m=np.asarray(P),

            target_m=target,

            time_s=np.arange(len(Q))*DT
        )

        print("\n===== FINAL RESULTS =====")

        for key, value in summary.items():

            print(key, ":", value)

        print("Results:", result_dir)

    finally:

        if p.isConnected():

            p.disconnect()


if __name__ == "__main__":

    main()
