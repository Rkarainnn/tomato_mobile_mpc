
import argparse
import time
from types import SimpleNamespace
import json
from pathlib import Path
from time import perf_counter
from collections import defaultdict

import numpy as np
import casadi as ca
import pybullet as p
import matplotlib.pyplot as plt

import nmpc_baseline as baseline
import symbolic_collision as sc
import robot_collision_model as rcm
import tm5_greenhouse_scene as scene


# =====================================================
# 1. CONFIGURATION
# =====================================================

OUTPUT = Path("results/nmpc_rigid_v4")

COLLISION_DIR = Path(
    "results/symbolic_collision"
)

HOME = baseline.HOME.copy()

DT = 0.1
N = 10

SAFETY_MARGIN = 0.020

SOLVER_MARGIN = 0.021

INITIAL_SUBSTEPS = 2

MAX_SUBSTEPS = 8

LOCAL_BUFFER = 0.100

STAND_OFF = 0.180

GOAL_TOLERANCE = 0.005

MAX_REPLANS = 6

W_POSITION = 150.0
W_VELOCITY = 0.1
W_SMOOTH = 0.5
W_TERMINAL = 500.0

PATH_STEP = np.deg2rad(0.5)


# =====================================================
# 2. ENVIRONMENT OBSTACLE DATABASE
# =====================================================

class EnvironmentDatabase:

    def __init__(self, environment):

        self.items = []

        groups = [

            ("rigid", "rigid",
             sc.rigid_parameters),

            ("tomatoes", "tomato",
             sc.tomato_parameters),

            ("soft", "box",
             sc.box_parameters),

            ("fallback", "box",
             sc.box_parameters),

            ("unclassified", "box",
             sc.box_parameters)
        ]

        for category, kind, converter in groups:

            for model in environment[category]:

                param = converter(model)

                if kind == "rigid":

                    a = param[:3]
                    b = param[3:6]
                    radius = param[6]

                    lo = np.minimum(a, b)-radius
                    hi = np.maximum(a, b)+radius

                elif kind == "tomato":

                    center = param[:3]
                    radius = param[3]

                    lo = center-radius
                    hi = center+radius

                else:

                    center = param[:3]
                    half = param[3:6]

                    lo = center-half
                    hi = center+half

                self.items.append({

                    "id": model["id"],

                    "category": category,

                    "kind": kind,

                    "parameters": param,

                    "lower": lo,

                    "upper": hi
                })

        self.lower = np.asarray([

            m["lower"] for m in self.items
        ])

        self.upper = np.asarray([

            m["upper"] for m in self.items
        ])

        self.count = len(self.items)

    def group_indices(self, indices):

        groups = defaultdict(list)

        for i in sorted(set(indices)):

            groups[self.items[i]["kind"]].append(i)

        return groups

    def parameters(self, indices):

        return np.column_stack([

            self.items[i]["parameters"]

            for i in indices
        ])


# =====================================================
# 3. LOAD VALIDATED COLLISION FUNCTIONS
# =====================================================

def load_collision_functions():

    metadata = json.loads(

        (COLLISION_DIR / "collision_metadata.json")
        .read_text()
    )

    if not metadata["distance_validation_passed"]:

        raise RuntimeError(
            "Symbolic collision validation failed."
        )

    functions = {}

    filenames = {

        "rigid": "rigid_clearance.casadi",

        "tomato": "tomato_clearance.casadi",

        "box": "box_clearance.casadi"
    }

    for key, filename in filenames.items():

        functions[key] = ca.Function.load(

            str(COLLISION_DIR / filename)
        )

    return functions, metadata


# =====================================================
# 4. WHOLE-BODY OBSTACLE SELECTION
# =====================================================

class LocalObstacleSelector:

    def __init__(self, fk, capsules, database):

        self.fk = fk

        self.database = database

        self.radii = np.asarray([

            c["radius_m"]

            for c in capsules
        ])

    def distance_matrix(self, q):

        A, B = self.fk(q)

        A = np.asarray(A).T
        B = np.asarray(B).T

        radius = self.radii[:, None]

        robot_lower = np.minimum(A, B)-radius

        robot_upper = np.maximum(A, B)+radius

        # Distance between bounding AABBs.
        # This is a conservative nonnegative
        # separation bound for disjoint boxes.

        gap = np.maximum(

            np.maximum(

                self.database.lower[None, :, :]
                - robot_upper[:, None, :],

                robot_lower[:, None, :]
                - self.database.upper[None, :, :]
            ),

            0.0
        )

        distances = np.linalg.norm(

            gap,

            axis=2
        )

        return distances

    def distance_bounds(self, q):
        return self.distance_matrix(q).min(axis=0)

    def select_pairs(self, trajectory):

        selected = set()

        for q in trajectory:

            distances = self.distance_matrix(q)

            links, obstacles = np.where(
                distances <= SAFETY_MARGIN + LOCAL_BUFFER
            )

            selected.update(
                (int(i), int(j))
                for i, j in zip(links, obstacles)
            )

        return selected


    def select_configuration(self, q, buffer):

        bounds = self.distance_bounds(q)

        return set(

            np.flatnonzero(bounds <= buffer)
            .tolist()
        )

    def select_trajectory(self, trajectory):

        selected = set()

        for q in trajectory:

            selected.update(

                self.select_configuration(

                    q,

                    SAFETY_MARGIN+LOCAL_BUFFER
                )
            )

        return selected


# =====================================================
# 5. FULL ENVIRONMENT VALIDATOR
# =====================================================

class EnvironmentValidator:

    def __init__(
        self,
        database,
        selector,
        functions,
        robot,
        joints,
        links,
        base_validator,
        hard_ids
    ):

        self.database = database
        self.selector = selector
        self.functions = functions

        self.robot = robot
        self.joints = joints
        self.links = links

        self.base_validator = base_validator

        # Simulation-only oracle check against
        # original rigid geometry.
        # It is not used to construct the NMPC
        # obstacle map.

        self.hard_ids = hard_ids

        self.map_cache = {}

    def evaluate_configuration(self, q):

        # Account for the conservative sampling
        # correction when excluding distant boxes.

        candidates = (

            self.selector.select_configuration(

                q,

                SAFETY_MARGIN+0.020
            )
        )

        groups = self.database.group_indices(

            candidates
        )

        violations = set()

        self.last_violation_details = {}

        for kind, indices in groups.items():

            count = len(indices)

            key = (kind, count)

            if key not in self.map_cache:

                self.map_cache[key] = (

                    self.functions[kind].map(count)
                )

            Q = np.repeat(

                q.reshape(6, 1),

                count,

                axis=1
            )

            params = self.database.parameters(

                indices
            )

            distances = np.asarray(

                self.map_cache[key](Q, params)
            )

            if not np.isfinite(distances).all():

                raise RuntimeError(
                    "Non-finite collision distance."
                )

            for j, index in enumerate(indices):

                if distances[:, j].min() < (
                    SAFETY_MARGIN-1e-6
                ):

                    violations.add(index)

                    link_index = int(
                        np.argmin(distances[:, j])
                    )

                    self.last_violation_details[index] = (
                        link_index,
                        float(distances[link_index, j])
                    )

        return violations

    def check_actual_hard_objects(self):

        for i in range(7):

            link = self.links[f"link_{i}"]

            for obstacle in self.hard_ids:

                contacts = p.getClosestPoints(

                    self.robot,

                    obstacle,

                    distance=0.003,

                    linkIndexA=link
                )

                if contacts:

                    distance = min(

                        c[8] for c in contacts
                    )

                    if distance < 0.003:

                        return False, (

                            f"Oracle rigid check: "

                            f"link_{i}, body {obstacle}, "

                            f"{distance*1000:.3f} mm"
                        )

        return True, "PASS"

    def check_prediction(self, trajectory):

        original = baseline.get_q(

            self.robot,

            self.joints
        )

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

                for t in np.linspace(

                    0, 1, steps+1
                ):

                    q = a+t*(b-a)

                    current_violations = (
                        self.evaluate_configuration(q)
                    )

                    for index in sorted(
                        current_violations-violations
                    ):

                        item = self.database.items[index]

                        link_index, distance = (
                            self.last_violation_details[index]
                        )

                        print(
                            "CLEARANCE VIOLATION |",
                            item["id"],
                            "| Category:",
                            item["category"],
                            "| Link:",
                            link_index,
                            "| Distance:",
                            round(distance*1000, 4),
                            "mm",
                            flush=True
                        )

                    violations.update(
                        current_violations
                    )

                    baseline.set_q(

                        self.robot,

                        self.joints,

                        q
                    )

                    valid, reason = (

                        self.base_validator
                        .check_current()
                    )

                    if not valid:

                        return False, violations, reason

                    valid, reason = (

                        self.check_actual_hard_objects()
                    )

                    if not valid:

                        return False, violations, reason

            if violations:

                return (

                    False,

                    violations,

                    "Environment clearance violation"
                )

            return True, set(), "PASS"

        finally:

            baseline.set_q(

                self.robot,

                self.joints,

                original
            )


# =====================================================
# 6. RIGID NMPC OPTIMIZATION
# =====================================================

class RigidNMPC:

    def __init__(
        self,
        fk,
        lower,
        upper,
        velocity,
        database,
        functions
    ):

        self.fk = fk

        self.lower = lower
        self.upper = upper
        self.velocity = velocity

        self.database = database

        self.functions = functions

        self.guess = np.zeros((6, N))

        self.substeps = INITIAL_SUBSTEPS

        self.cache_key = None
        self.solver = None

    def initialize_pair_functions(
        self, capsule_fk, capsules
    ):

        self.capsule_fk = capsule_fk

        self.radii = np.asarray([
            c["radius_m"] for c in capsules
        ])

        self.active_pairs = set()

        a = ca.SX.sym("a", 3)
        b = ca.SX.sym("b", 3)
        r = ca.SX.sym("r")

        rigid = ca.SX.sym("rigid", 7)
        sphere = ca.SX.sym("sphere", 4)
        box = ca.SX.sym("box", 6)

        dr = sc.capsule_capsule_lower_bound(
            a, b, r,
            rigid[:3],
            rigid[3:6],
            rigid[6]
        )

        ds = sc.capsule_sphere_lower_bound(
            a, b, r,
            sphere[:3],
            sphere[3]
        )

        db = sc.capsule_aabb_lower_bound(
            a, b, r,
            box[:3],
            box[3:6]
        )

        self.pair_functions = {

            "rigid": ca.Function(
                "pair_rigid",
                [a, b, r, rigid],
                [dr]
            ),

            "tomato": ca.Function(
                "pair_tomato",
                [a, b, r, sphere],
                [ds]
            ),

            "box": ca.Function(
                "pair_box",
                [a, b, r, box],
                [db]
            )
        }

    def build_solver(self, active):

        # Rebuild only when the active obstacle
        # set changes.

        key = (
            self.substeps,
            tuple(sorted(self.active_pairs))
        )

        if key == self.cache_key:

            return

        U = ca.MX.sym("U", 6, N)

        P = ca.MX.sym("P", 15)

        q = P[:6]
        target = P[6:9]
        previous_u = P[9:15]

        cost = 0

        constraints = []
        lower_g = []
        upper_g = []

        groups = defaultdict(list)

        for link, obstacle in sorted(
            self.active_pairs
        ):

            kind = self.database.items[
                obstacle
            ]["kind"]

            groups[(link, kind)].append(
                obstacle
            )

        mapped_groups = []

        for (link, kind), indices in groups.items():

            count = len(indices)

            function = self.pair_functions[
                kind
            ].map(count)

            parameters = ca.DM(
                self.database.parameters(indices)
            )

            mapped_groups.append((
                link,
                function,
                parameters,
                count
            ))

        for k in range(N):

            u = U[:, k]

            q_before = q

            q = q+DT*u

            error = self.fk(q)-target

            cost += (

                W_POSITION*ca.sumsqr(error)

                + W_VELOCITY*ca.sumsqr(u)

                + W_SMOOTH
                * ca.sumsqr(u-previous_u)
            )

            previous_u = u

            constraints.append(q)

            lower_g.extend(self.lower.tolist())

            upper_g.extend(self.upper.tolist())

            # All seven robot capsules are checked
            # against each selected obstacle.

            # Check intermediate configurations.

            for substep in range(
                1, self.substeps+1
            ):

                alpha = substep/self.substeps

                q_check = (
                    q_before
                    + alpha*(q-q_before)
                )

                A, B = self.capsule_fk(
                    q_check
                )

                for link, function, parameters, count in (
                    mapped_groups
                ):

                    a = ca.repmat(
                        A[:, link], 1, count
                    )

                    b = ca.repmat(
                        B[:, link], 1, count
                    )

                    radii = ca.DM.ones(
                        1, count
                    ) * float(self.radii[link])

                    distances = function(
                        a,
                        b,
                        radii,
                        parameters
                    )

                    constraints.append(
                        ca.vec(distances)
                    )

                    lower_g.extend(
                        [SOLVER_MARGIN] * count
                    )

                    upper_g.extend(
                        [np.inf] * count
                    )

        cost += (

            W_TERMINAL

            * ca.sumsqr(self.fk(q)-target)
        )

        nlp = {

            "x": ca.vec(U),

            "p": P,

            "f": cost,

            "g": ca.vertcat(*constraints)
        }

        options = {

            "ipopt.print_level": 0,

            "ipopt.acceptable_iter": 5,

            "ipopt.acceptable_constr_viol_tol": 1e-6,

            "ipopt.sb": "yes",

            "ipopt.max_iter": 300,

            "ipopt.tol": 1e-6,

            "ipopt.acceptable_tol": 1e-5,

            "ipopt.hessian_approximation":
                "limited-memory" if len(active) else "exact",

            "print_time": False
        }

        self.solver = ca.nlpsol(

            "rigid_nmpc_solver",

            "ipopt",

            nlp,

            options
        )

        self.lbg = np.asarray(lower_g)

        self.ubg = np.asarray(upper_g)

        self.lbx = np.tile(-self.velocity, N)

        self.ubx = np.tile(self.velocity, N)

        self.cache_key = key

    def predict(self, q, controls):

        trajectory = [q.copy()]

        current = q.copy()

        for k in range(N):

            current = current+DT*controls[:, k]

            trajectory.append(current.copy())

        return np.asarray(trajectory)

    def solve(self, q, target, previous_u, active):

        start = perf_counter()

        self.build_solver(active)

        build_ms = (perf_counter()-start)*1000

        parameters = np.concatenate([

            q,

            target,

            previous_u
        ])

        start = perf_counter()

        result = self.solver(

            x0=self.guess.reshape(-1, order="F"),

            p=parameters,

            lbx=self.lbx,

            ubx=self.ubx,

            lbg=self.lbg,

            ubg=self.ubg
        )

        solve_ms = (perf_counter()-start)*1000

        stats = self.solver.stats()

        print(
            "IPOPT status:",
            stats.get("return_status"),
            "| Iterations:",
            stats.get("iter_count"),
            "| Active obstacles:",
            len(active),
            "| Solve time:",
            round(solve_ms, 2),
            "ms",
            flush=True
        )


        if not stats.get("success", False):

            raise RuntimeError(

                str(stats.get("return_status"))
            )

        controls = np.asarray(

            result["x"]

        ).reshape((6, N), order="F")

        if not np.isfinite(controls).all():

            raise RuntimeError(
                "Non-finite NMPC controls."
            )

        if np.any(

            np.abs(controls)
            > self.velocity[:, None]+1e-7
        ):

            raise RuntimeError(
                "Velocity limit violation."
            )

        g = np.asarray(result["g"]).reshape(-1)

        if (

            not np.isfinite(g).all()

            or np.any(g < self.lbg-1e-6)

            or np.any(g > self.ubg+1e-6)
        ):

            raise RuntimeError(
                "NMPC constraint violation."
            )

        trajectory = self.predict(q, controls)

        return {

            "controls": controls,

            "trajectory": trajectory,

            "build_ms": build_ms,

            "solve_ms": solve_ms,

            "objective": float(result["f"])
        }

    def accept(self, controls):

        self.guess = np.column_stack([

            controls[:, 1:],

            controls[:, -1]
        ])


# =====================================================
# 7. TOMATO APPROACH TARGET
# =====================================================

def choose_target(environment, tomato_id, stand_off):

    for tomato in environment["tomatoes"]:

        if tomato["id"] != tomato_id:

            continue

        center = np.asarray(

            tomato["center_m"], dtype=float
        )

        # Approach from the robot side (-X).
        # This is a flange position target,
        # not a validated harvesting TCP pose.

        target = center+np.array([

            -stand_off,

            0.0,

            0.0
        ])

        return target, center

    raise KeyError(

        f"Tomato {tomato_id} not found."
    )


# =====================================================
# 8. GUI VISUALIZATION
# =====================================================

def draw_target(target, center, tomato_id):

    baseline.create_target_marker(target)

    p.addUserDebugLine(

        target.tolist(),

        center.tolist(),

        lineColorRGB=[1, 0.6, 0.1],

        lineWidth=2
    )

    p.addUserDebugText(

        tomato_id,

        (center+[0, 0, 0.06]).tolist(),

        textColorRGB=[1, 0.2, 0.1],

        textSize=1.5
    )


def draw_active_obstacles(database, active, old_ids):

    for item in old_ids:

        p.removeUserDebugItem(item)

    new_ids = []

    corners = [

        (0, 0, 0), (0, 0, 1),

        (0, 1, 0), (0, 1, 1),

        (1, 0, 0), (1, 0, 1),

        (1, 1, 0), (1, 1, 1)
    ]

    for index in sorted(active):

        item = database.items[index]

        lo = item["lower"]
        hi = item["upper"]

        points = [

            np.where(np.asarray(c), hi, lo)

            for c in corners
        ]

        for i in range(8):

            for j in range(i+1, 8):

                if sum(

                    a != b

                    for a, b in zip(

                        corners[i],

                        corners[j]
                    )

                ) != 1:

                    continue

                debug_id = p.addUserDebugLine(

                    points[i].tolist(),

                    points[j].tolist(),

                    lineColorRGB=[1.0, 0.6, 0.1],

                    lineWidth=1
                )

                new_ids.append(debug_id)

    return new_ids


# =====================================================
# 9. SAVE AND PLOT RESULTS
# =====================================================

def save_results(
    Q, U, positions, errors,
    solver_times, cycle_times,
    active_counts, objectives,
    target, center, status,
    database, tomato_id
):

    Q = np.asarray(Q)

    U = np.asarray(U).reshape(-1, 6)

    positions = np.asarray(positions)

    errors = np.asarray(errors)

    solver_times = np.asarray(solver_times)

    cycle_times = np.asarray(cycle_times)

    active_counts = np.asarray(active_counts)

    objectives = np.asarray(objectives)

    T = np.arange(len(Q))*DT

    Tu = np.arange(len(U))*DT

    summary = {

        "controller": "Rigid Obstacle NMPC V4",

        "status": status,

        "target_id": tomato_id,

        "target_m": target.tolist(),

        "tomato_center_m": center.tolist(),

        "environment_objects": database.count,

        "prediction_steps": N,

        "dt_s": DT,

        "initial_error_mm": float(errors[0]*1000),

        "final_error_mm": float(errors[-1]*1000),

        "executed_steps": len(U),

        "simulated_duration_s": len(U)*DT,

        "mean_active_obstacles": (

            float(active_counts.mean())

            if len(active_counts) else None
        ),

        "max_active_obstacles": (

            int(active_counts.max())

            if len(active_counts) else None
        ),

        "mean_solver_time_ms": (

            float(solver_times.mean())

            if len(solver_times) else None
        ),

        "mean_control_cycle_ms": (

            float(cycle_times.mean())

            if len(cycle_times) else None
        ),

        "cycle_deadline_misses": int(

            np.count_nonzero(cycle_times > DT*1000)
        ),

        "leaves_treated_as_rigid": True,

        "sampled_validation_only": True,

        "occupancy_validation": False,

        "camera_attachment_validated": False,

        "real_robot_safety_validated": False
    }

    (OUTPUT/"rigid_summary.json").write_text(

        json.dumps(summary, indent=4),

        encoding="utf-8"
    )

    np.savez_compressed(

        OUTPUT/"rigid_trajectory.npz",

        q_rad=Q,

        u_rad_s=U,

        position_m=positions,

        error_m=errors,

        solver_time_ms=solver_times,

        cycle_time_ms=cycle_times,

        active_obstacles=active_counts,

        objective=objectives,

        target_m=target,

        time_s=T
    )

    np.savetxt(

        OUTPUT/"rigid_tracking.csv",

        np.column_stack([

            T,

            positions,

            errors*1000,

            np.rad2deg(Q)
        ]),

        delimiter=",",

        header=(

            "time_s,x_m,y_m,z_m,error_mm,"

            "q1_deg,q2_deg,q3_deg,"

            "q4_deg,q5_deg,q6_deg"
        ),

        comments=""
    )

    fig, axes = plt.subplots(

        2, 3,

        figsize=(18, 10),

        layout="constrained"
    )

    for i, name in enumerate(["X", "Y", "Z"]):

        axes[0, 0].plot(

            T,

            positions[:, i],

            label=name
        )

        axes[0, 0].axhline(

            target[i],

            linestyle="--",

            alpha=0.5
        )

    axes[0, 0].set_title("A. Position Tracking")
    axes[0, 0].set_ylabel("Position (m)")
    axes[0, 0].legend()

    axes[0, 1].plot(T, errors*1000)

    axes[0, 1].axhline(

        GOAL_TOLERANCE*1000,

        color="green",

        linestyle="--"
    )

    axes[0, 1].set_title("B. Tracking Error")
    axes[0, 1].set_ylabel("Error (mm)")

    for i in range(6):

        axes[0, 2].plot(

            T,

            np.rad2deg(Q[:, i]),

            label=f"q{i+1}"
        )

    axes[0, 2].set_title("C. Joint Positions")
    axes[0, 2].set_ylabel("Angle (deg)")
    axes[0, 2].legend(ncol=2)

    axes[1, 0].plot(

        Tu,

        solver_times,

        label="IPOPT"
    )

    axes[1, 0].plot(

        Tu,

        cycle_times,

        label="Optimization + validation"
    )

    axes[1, 0].axhline(

        DT*1000,

        color="red",

        linestyle="--",

        label="100 ms reference"
    )

    axes[1, 0].set_title("D. Computation Time")
    axes[1, 0].set_ylabel("Time (ms)")
    axes[1, 0].legend()

    axes[1, 1].plot(

        Tu,

        active_counts,

        marker="."
    )

    axes[1, 1].set_title(

        f"E. Local Obstacles / {database.count}"
    )

    axes[1, 1].set_ylabel("Active obstacles")

    axes[1, 2].plot(Tu, objectives)

    axes[1, 2].set_title("F. NMPC Objective")
    axes[1, 2].set_ylabel("Cost")

    for ax in axes.ravel():

        ax.set_xlabel("Simulated time (s)")
        ax.grid(alpha=0.25)

    fig.suptitle(

        "NTU LCL | TM5-900 Rigid Obstacle NMPC",

        fontsize=17
    )

    fig.savefig(

        OUTPUT/"rigid_performance.png",

        dpi=220
    )

    # End-effector trajectory with reconstructed
    # obstacle centers.

    fig2 = plt.figure(figsize=(12, 10))

    ax = fig2.add_subplot(111, projection="3d")

    colors = {

        "rigid": "#65717c",

        "tomatoes": "#d43d32",

        "soft": "#659c54",

        "fallback": "#65717c",

        "unclassified": "#c6a34b"
    }

    for category, color in colors.items():

        items = [

            m for m in database.items

            if m["category"] == category
        ]

        if not items:

            continue

        centers = np.asarray([

            (m["lower"]+m["upper"])/2

            for m in items
        ])

        ax.scatter(

            centers[:, 0],

            centers[:, 1],

            centers[:, 2],

            s=8,

            alpha=0.25,

            color=color,

            label=category
        )

        if category == "rigid":

            for item in items:

                param = item["parameters"]

                pts = np.vstack([

                    param[:3],

                    param[3:6]
                ])

                ax.plot(

                    pts[:, 0],

                    pts[:, 1],

                    pts[:, 2],

                    color=color,

                    linewidth=3
                )

    ax.plot(

        positions[:, 0],

        positions[:, 1],

        positions[:, 2],

        color="#397fc1",

        linewidth=3,

        label="Executed trajectory"
    )

    ax.scatter(

        *positions[0],

        color="green",

        s=70,

        label="Start"
    )

    ax.scatter(

        *target,

        color="orange",

        marker="*",

        s=180,

        label="Approach target"
    )

    ax.scatter(

        *center,

        color="red",

        s=100,

        label="Target tomato"
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    ax.set_xlim(-0.4, 1.15)
    ax.set_ylim(-0.65, 0.65)
    ax.set_zlim(0, 1.3)

    ax.set_box_aspect([1.55, 1.30, 1.30])

    ax.view_init(elev=20, azim=-145)

    ax.legend(fontsize=8)

    ax.set_title(

        "NTU LCL | Greenhouse Approach Trajectory"
    )

    fig2.savefig(

        OUTPUT/"rigid_trajectory.png",

        dpi=220,

        bbox_inches="tight"
    )

    print("\n===== FINAL RESULTS =====")

    for key, value in summary.items():

        print(f"{key}: {value}")

    return fig, fig2


# =====================================================
# 10. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--gui", action="store_true"
    )

    parser.add_argument(

        "--plot", action="store_true"
    )

    parser.add_argument(

        "--show-active", action="store_true"
    )

    parser.add_argument(

        "--target", default="T1"
    )

    parser.add_argument(

        "--stand-off",

        type=float,

        default=STAND_OFF
    )

    parser.add_argument(

        "--max-steps",

        type=int,

        default=100
    )

    args = parser.parse_args()

    if args.stand_off <= 0 or args.max_steps <= 0:

        parser.error("Invalid experiment parameters.")

    if not args.plot:

        plt.switch_backend("Agg")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    fk, metadata = baseline.load_fk()

    capsule_fk, _, capsules = sc.load_kinematics()

    environment = sc.load_environment()

    functions, collision_metadata = (

        load_collision_functions()
    )

    if Path(

        collision_metadata["source"]

    ).resolve() != Path(

        environment["source"]

    ).resolve():

        raise RuntimeError(

            "Collision and environment sources differ."
        )

    database = EnvironmentDatabase(environment)

    selector = LocalObstacleSelector(

        capsule_fk,

        capsules,

        database
    )

    target, tomato_center = choose_target(

        environment,

        args.target,

        args.stand_off
    )

    client = p.connect(
        p.GUI if args.gui else p.DIRECT,
        options=(
            "--background_color_red=0.90 "
            "--background_color_green=0.92 "
            "--background_color_blue=0.94"
        )
    )

    if client < 0:

        raise RuntimeError("PyBullet connection failed.")

    try:

        # Original greenhouse simulation.

        scene.scene()

        hard_ids = list(scene.HARD_IDS)

        if len(hard_ids) < 2:

            raise RuntimeError(

                "Expected greenhouse floor and planter."
            )

        ground = hard_ids[0]

        robot = p.loadURDF(

            str(rcm.URDF_PATH),

            basePosition=[0, 0, 0],

            useFixedBase=True,

            flags=p.URDF_USE_SELF_COLLISION
        )

        (

            joints, names,

            lower, upper,

            velocity, links

        ) = baseline.get_robot_info(robot)

        if names != metadata["joint_names"]:

            raise RuntimeError("Joint order mismatch.")

        baseline.set_q(robot, joints, HOME)


        # ORIGINAL GREENHOUSE APPEARANCE

        for link in range(
            -1, p.getNumJoints(robot)
        ):

            color = (
                scene.ROBOT_COLOR
                if link >= 0
                else [0.28, 0.31, 0.34, 1]
            )

            p.changeVisualShape(
                robot,
                link,
                rgbaColor=color,
                specularColor=[0.22, 0.22, 0.22]
            )

        scene.ROBOT_LOGOS.clear()
        scene.LABEL_IDS.clear()

        base_validator = baseline.CollisionValidator(

            robot,

            joints,

            links,

            lower,

            upper,

            ground
        )

        validator = EnvironmentValidator(

            database,

            selector,

            functions,

            robot,

            joints,

            links,

            base_validator,

            hard_ids[1:]
        )

        valid, violations, reason = (

            validator.check_prediction(

                np.vstack([HOME, HOME])
            )
        )

        print("\n===== HOME VALIDATION =====")

        print(reason)

        if not valid:

            print("Violated obstacles:", len(violations))

            raise RuntimeError("Home rejected: "+reason)

        print("\n===== TARGET =====")

        print("Tomato:", args.target)

        print("Center:", tomato_center)

        print("Approach target:", target)

        print("Environment objects:", database.count)


        if args.gui:

            p.configureDebugVisualizer(
                p.COV_ENABLE_GUI, 0
            )

            p.configureDebugVisualizer(
                p.COV_ENABLE_SHADOWS, 1
            )

            p.configureDebugVisualizer(
                lightPosition=[-3, -2, 5]
            )

            scene.setup_camera(
                SimpleNamespace(
                    yaw=-145,
                    pitch=-15,
                    distance=1.35
                )
            )

            p.configureDebugVisualizer(
                p.COV_ENABLE_RENDERING, 1
            )

            time.sleep(0.2)

            try:

                eye, right, _ = (
                    scene.camera_geometry()
                )

                scene.project_logo(
                    robot,
                    eye,
                    right
                )

                scene.update_robot_logos()

                print("NTU LCL logo: initialized")

            except Exception as error:

                print("Logo warning:", error)

            draw_target(
                target,
                tomato_center,
                args.target
            )

        controller = RigidNMPC(

            fk,

            lower,

            upper,

            velocity,

            database,

            functions
        )

        controller.initialize_pair_functions(
            capsule_fk,
            capsules
        )

        q = HOME.copy()

        previous_u = np.zeros(6)

        current_position = baseline.position(fk, q)

        Q = [q.copy()]

        U = []

        positions = [current_position.copy()]

        errors = [

            float(np.linalg.norm(

                current_position-target
            ))
        ]

        solver_times = []
        cycle_times = []
        active_counts = []
        objectives = []

        prediction_ids = []
        active_ids = []

        status = "MAX_STEPS"


        print("\n===== WARM START =====", flush=True)

        nominal_controller = baseline.NMPCController(
            fk,
            lower,
            upper,
            velocity
        )

        try:

            nominal_result = nominal_controller.solve(
                q,
                target,
                previous_u
            )

            nominal_q = nominal_result["trajectory"]

            nominal_u = (
                np.diff(nominal_q, axis=0).T
                / DT
            )

            controller.guess = (
                nominal_u[:, :N].copy()
            )

            print(
                "Baseline warm start: PASS",
                flush=True
            )

        except RuntimeError as exc:

            print(
                "Warm start failed:",
                exc,
                flush=True
            )

            controller.guess = np.zeros((6, N))

        print("\n===== RIGID NMPC CONTROL =====")

        for step in range(args.max_steps):

            if errors[-1] <= GOAL_TOLERANCE:

                status = "GOAL_REACHED"
                break

            cycle_start = perf_counter()

            nominal = controller.predict(

                q,

                controller.guess
            )

            controller.active_pairs = (
                selector.select_pairs(nominal)
            )

            active = {
                obstacle
                for link, obstacle in
                controller.active_pairs
            }

            print(
                "Selected obstacles:",
                len(active),
                "| Link-obstacle pairs:",
                len(controller.active_pairs),
                "| All-link equivalent:",
                7*len(active),
                flush=True
            )


            print(
                f"Step {step+1:03d} | "
                f"Selected obstacles: {len(active)} | "
                f"Collision constraints: {len(controller.active_pairs)*N*controller.substeps}",
                flush=True
            )

            accepted = False

            total_solver_ms = 0.0

            for attempt in range(MAX_REPLANS):

                print(
                    f"Optimization attempt {attempt+1} | "
                    f"Substeps: {controller.substeps}",
                    flush=True
                )


                try:

                    result = controller.solve(

                        q,

                        target,

                        previous_u,

                        active
                    )

                except RuntimeError as exc:

                    status = "SOLVER_FAILED"

                    print("Solver failed:", exc)

                    break

                total_solver_ms += result["solve_ms"]

                trajectory = result["trajectory"]

                # Disable rendering during collision validation.
                if args.gui:
                    p.configureDebugVisualizer(
                        p.COV_ENABLE_RENDERING, 0
                    )

                try:
                    valid, violations, reason = (
                        validator.check_prediction(
                            trajectory
                        )
                    )

                finally:
                    if args.gui:
                        scene.update_robot_logos()

                        p.configureDebugVisualizer(
                            p.COV_ENABLE_RENDERING, 1
                        )

                if valid:

                    accepted = True

                    break

                if reason == "Environment clearance violation":

                    # Conservatively add every link for
                    # any obstacle that failed validation.
                    required_pairs = {
                        (link, obstacle)
                        for obstacle in violations
                        for link in range(7)
                    }

                    additional_pairs = (
                        required_pairs
                        - controller.active_pairs
                    )

                    if additional_pairs:

                        controller.active_pairs.update(
                            additional_pairs
                        )

                        active.update(violations)

                        print(
                            "Replan: added",
                            len(additional_pairs),
                            "link-obstacle pairs",
                            flush=True
                        )

                    elif controller.substeps < MAX_SUBSTEPS:

                        controller.substeps = min(
                            MAX_SUBSTEPS,
                            controller.substeps*2
                        )

                        print(
                            "Replan: collision sampling ->",
                            controller.substeps,
                            flush=True
                        )

                    else:

                        status = "COLLISION_REJECTED"

                        print(
                            "Maximum sampling reached.",
                            flush=True
                        )

                        break

                    controller.guess = (
                        result["controls"].copy()
                    )

                else:

                    status = "COLLISION_REJECTED"

                    print(reason)

                    break

            if not accepted:

                if status == "MAX_STEPS":

                    status = "REPLAN_LIMIT"

                print("No accepted motion. Stopping.")

                break

            cycle_ms = (

                perf_counter()-cycle_start

            )*1000

            if args.gui:

                prediction_ids = (

                    baseline.draw_prediction(

                        fk,

                        trajectory,

                        prediction_ids
                    )
                )

                if args.show_active:

                    active_ids = draw_active_obstacles(

                        database,

                        active,

                        active_ids
                    )

            u = result["controls"][:, 0]

            q_next = trajectory[1]


            motion_steps = max(
                1,
                int(np.ceil(
                    np.max(np.abs(q_next-q))
                    / PATH_STEP
                ))
            )

            for motion_step in range(
                1, motion_steps+1
            ):

                alpha = motion_step/motion_steps

                q_intermediate = (
                    q + alpha*(q_next-q)
                )

                baseline.set_q(
                    robot,
                    joints,
                    q_intermediate
                )

                if args.gui:

                    scene.update_robot_logos()

                    time.sleep(DT/motion_steps)

            q = baseline.get_q(robot, joints)

            current_position = baseline.position(fk, q)

            if args.gui:

                p.addUserDebugLine(

                    positions[-1].tolist(),

                    current_position.tolist(),

                    lineColorRGB=[0.1, 0.4, 1.0],

                    lineWidth=4
                )

            controller.accept(result["controls"])

            previous_u = u.copy()

            error = float(np.linalg.norm(

                current_position-target
            ))

            Q.append(q.copy())
            U.append(u.copy())

            positions.append(current_position.copy())

            errors.append(error)

            solver_times.append(total_solver_ms)

            cycle_times.append(cycle_ms)

            active_counts.append(len(active))

            print(
                "Accepted collision constraints:",
                len(controller.active_pairs)
                * N * controller.substeps,
                flush=True
            )


            objectives.append(result["objective"])

            print(

                f"Step {step+1:03d} | "

                f"Error: {error*1000:8.3f} mm | "
                f"Pairs: {len(controller.active_pairs):4d} | "

                f"Active: {len(active):4d}/"

                f"{database.count} | "

                f"Solver: {total_solver_ms:8.2f} ms | "

                f"Cycle: {cycle_ms:8.2f} ms",

                flush=True
            )

        if errors[-1] <= GOAL_TOLERANCE:

            status = "GOAL_REACHED"

        figures = save_results(

            Q, U, positions, errors,

            solver_times, cycle_times,

            active_counts, objectives,

            target, tomato_center,

            status, database, args.target
        )

        print("\nResults:", OUTPUT.resolve())

        print(

            "Offline kinematic experiment only. "

            "Unknown-space safety not validated."
        )

        if args.plot:

            plt.show()

        if args.gui:

            try:

                input(

                    "\nPress Enter to close PyBullet..."
                )

            except EOFError:

                pass

        for figure in figures:

            plt.close(figure)

    finally:

        p.disconnect(client)


if __name__ == "__main__":

    main()
