import json
from pathlib import Path

import numpy as np
import pybullet as p

import nmpc_tcp_v4_fast as m
import nmpc_baseline as baseline
import local_geometry_refinement as ref
import symbolic_collision as sc
import tm5_greenhouse_scene as scene
import virtual_tool as vt

TARGET = "T2"
TOOL = 7
MAX_OVERLAP = 0.030
MAX_FORCE = 0.8

MODES = [
    "RIGID",
    "SOFT_CLEARANCE",
    "RIGID_SOFT"
]

source = Path(
    "results/rigid_soft_comparison/T2/comparison.json"
)

data = json.loads(source.read_text())

tcp, direction, fk, radii, meta = m.load_models()

db, ti, center, radius, _, _ = (
    ref.create_environment(TARGET)
)

models = sc.load_environment()["soft"]

centers = np.array([
    x["center_m"] for x in models
])

stiffness = {}

for i, item in enumerate(db.items):

    if item["category"] != "soft":
        continue

    c = np.asarray(
        item["parameters"]
    ).reshape(-1)[:3]

    errors = np.linalg.norm(centers-c, axis=1)
    j = int(np.argmin(errors))

    assert errors[j] < 1e-7
    assert np.count_nonzero(errors < 1e-7) == 1

    k = float(models[j]["stiffness_N_per_m"])

    assert np.isfinite(k) and k > 0

    stiffness[i] = k

assert len(stiffness) == len(models)


class MixedCollision(m.CollisionModel):

    mode = "RIGID"

    def margin(self, link, obstacle, solver=False):

        if (
            link == TOOL
            and obstacle in stiffness
        ):

            if self.mode == "SOFT_CLEARANCE":

                return 0.001 if solver else 0.0

            if self.mode == "RIGID_SOFT":

                allowed = min(
                    MAX_OVERLAP,
                    MAX_FORCE/stiffness[obstacle]
                )

                return -allowed + (
                    0.001 if solver else 0.0
                )

        return super().margin(
            link, obstacle, solver=solver
        )


functions = m.create_pair_functions(fk, radii)

collision = MixedCollision(
    db, fk, radii, functions, ti
)

p.connect(p.DIRECT)

try:

    scene.scene()

    robot = p.loadURDF(
        str(scene.URDF),
        useFixedBase=True,
        flags=p.URDF_USE_SELF_COLLISION
    )

    joints, names, lower, upper, vel, links = (
        baseline.get_robot_info(robot)
    )

    assert list(names) == meta["joint_names"]

    flange = links["flange"]

    baseline.set_q(robot, joints, m.HOME)

    tool = vt.create_tool(robot, flange)
    adapter = vt.ADAPTER_IDS[tool]

    validator = m.FullValidator(
        robot, joints, flange,
        tool, adapter, links,
        np.asarray(lower),
        np.asarray(upper),
        collision
    )


    import time
    import casadi as ca

    STEP = 0.20
    CHECK_STEP = np.radians(2.0)
    TIME_LIMIT = 60.0
    MAX_ITER = 1000

    lower = np.asarray(lower)
    upper = np.asarray(upper)

    rows = data["modes"]["RIGID_SOFT"]["ranked_candidates"]

    goals = []
    goal_rows = []

    for row in rows:

        q = np.asarray(row["q_rad"])

        if any(
            np.linalg.norm(q-g) < 0.001
            for g in goals
        ):
            continue

        goals.append(q)
        goal_rows.append(row)

    if not goals:
        raise RuntimeError("No goal configurations")

    # Report previous path violations
    old_path = Path(
        "results/rigid_soft_path_comparison/T2/"
        "path_comparison.json"
    )

    if old_path.exists():

        from collections import Counter

        old = json.loads(old_path.read_text())

        print("\n===== PREVIOUS PATH BLOCKERS =====")

        for mode in MODES:

            counter = Counter(
                v["category"]
                for row in old["modes"][mode]["results"]
                for v in row["violations"]
            )

            print(mode, dict(counter))

    def state_valid(q):

        if np.any(q < lower) or np.any(q > upper):
            return False

        violations, _ = collision.evaluate(q)

        if violations:
            return False

        validator.set_q(q)

        ok, _ = validator.actual_geometry_valid()

        return bool(ok)


    def edge_valid(a, b, deadline):

        n = max(
            1,
            int(np.ceil(
                np.max(np.abs(b-a))/CHECK_STEP
            ))
        )

        for i in range(1, n+1):

            if time.monotonic() >= deadline:
                return False

            q = a + (b-a)*(i/n)

            if not state_valid(q):
                return False

        return True


    class Tree:

        def __init__(self, roots, start_tree):

            self.nodes = [
                np.asarray(q).copy()
                for q in roots
            ]

            self.parents = [-1]*len(roots)
            self.start_tree = start_tree

        def nearest(self, q):

            distances = np.linalg.norm(
                np.asarray(self.nodes)-q,
                axis=1
            )

            return int(np.argmin(distances))

        def trace(self, index):

            path = []

            while index >= 0:

                path.append(self.nodes[index])

                index = self.parents[index]

            return path[::-1]


    def extend(tree, target, deadline):

        index = tree.nearest(target)
        q = tree.nodes[index]

        delta = target-q
        distance = np.linalg.norm(delta)

        if distance < 1e-9:
            return index, True

        q_new = q + delta*min(
            1.0, STEP/distance
        )

        if not edge_valid(q, q_new, deadline):
            return None, False

        tree.nodes.append(q_new)
        tree.parents.append(index)

        return (
            len(tree.nodes)-1,
            distance <= STEP
        )


    def connect(tree, target, deadline):

        while time.monotonic() < deadline:

            index, reached = extend(
                tree, target, deadline
            )

            if index is None:
                return None

            if reached:
                return index

        return None


    def plan(mode):

        collision.mode = mode

        rng = np.random.default_rng(42)

        start_time = time.monotonic()
        deadline = start_time + TIME_LIMIT

        if not state_valid(m.HOME):
            return None, "HOME_INVALID"

        valid_goals = [
            q for q in goals if state_valid(q)
        ]

        if not valid_goals:
            return None, "NO_VALID_GOALS"

        A = Tree([m.HOME], True)
        B = Tree(valid_goals, False)

        points = np.vstack([
            m.HOME, valid_goals
        ])

        local_low = np.maximum(
            lower, points.min(axis=0)-0.8
        )

        local_high = np.minimum(
            upper, points.max(axis=0)+0.8
        )

        for iteration in range(MAX_ITER):

            if time.monotonic() >= deadline:
                break

            r = rng.random()

            if r < 0.15:

                sample = B.nodes[
                    rng.integers(len(B.nodes))
                ]

            elif r < 0.85:

                sample = rng.uniform(
                    local_low, local_high
                )

            else:

                sample = rng.uniform(
                    lower, upper
                )

            ia, _ = extend(
                A, sample, deadline
            )

            if ia is not None:

                ib = connect(
                    B, A.nodes[ia], deadline
                )

                if ib is not None:

                    pa = A.trace(ia)
                    pb = B.trace(ib)

                    if A.start_tree:

                        path = np.asarray(
                            pa + pb[::-1][1:]
                        )

                    else:

                        path = np.asarray(
                            pb + pa[::-1][1:]
                        )

                    print(
                        mode,
                        "| Candidate path:",
                        len(path),
                        "waypoints",
                        "| Full validation...",
                        flush=True
                    )

                    ok, violations, reason = (
                        validator.validate_prediction(
                            path
                        )
                    )

                    if ok:

                        return path, "PASS"

                    print(
                        "Rejected:", reason,
                        flush=True
                    )

            A, B = B, A

            if (iteration+1) % 25 == 0:

                print(
                    mode,
                    "| Iteration:", iteration+1,
                    "| Nodes:", len(A.nodes)+len(B.nodes),
                    "| Elapsed:",
                    round(time.monotonic()-start_time,1),
                    "s",
                    flush=True
                )

        return None, "SEARCH_BUDGET_EXHAUSTED"


    def sample_path(path):

        samples = [path[0]]

        for a, b in zip(path[:-1], path[1:]):

            n = max(
                1,
                int(np.ceil(
                    np.max(np.abs(b-a))
                    / np.radians(0.5)
                ))
            )

            for i in range(1, n+1):

                samples.append(
                    a+(b-a)*(i/n)
                )

        return np.asarray(samples)


    def path_metrics(path):

        samples = sample_path(path)

        positions = np.asarray([
            np.asarray(tcp(q)).reshape(3)
            for q in samples
        ])

        max_force = 0.0
        max_overlap = 0.0
        contact_samples = 0

        for q in samples:

            A, B = collision.geometry(q)
            broad = collision.distance_matrix(q)

            touched = False

            for index, k in stiffness.items():

                if broad[TOOL, index] > 0.010:
                    continue

                item = db.items[index]

                d = float(functions["box"](
                    ca.DM(A[:,TOOL]),
                    ca.DM(B[:,TOOL]),
                    float(radii[TOOL]),
                    ca.DM(
                        np.asarray(
                            item["parameters"]
                        ).reshape(-1)
                    )
                ))

                overlap = max(0.0, -d)

                if overlap > 0:

                    touched = True

                    max_overlap = max(
                        max_overlap, overlap
                    )

                    max_force = max(
                        max_force, k*overlap
                    )

            contact_samples += int(touched)

        return {

            "waypoints": len(path),

            "validation_samples": len(samples),

            "tcp_path_length_m": float(
                np.linalg.norm(
                    np.diff(positions, axis=0),
                    axis=1
                ).sum()
            ),

            "joint_path_length_rad": float(
                np.linalg.norm(
                    np.diff(path, axis=0),
                    axis=1
                ).sum()
            ),

            "max_overlap_mm": max_overlap*1000,

            "max_force_proxy_N": max_force,

            "contact_samples": contact_samples
        }



    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=MODES,
        default="RIGID_SOFT"
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=0
    )

    args = parser.parse_args()

    MODE = args.mode

    collision.mode = MODE

    N = 3
    DT = 0.1

    W_Q = 40.0
    W_TCP = 100.0
    W_DIR = 10.0
    W_U = 0.05
    W_DU = 0.5
    W_FORCE = 10.0
    W_TERMINAL = 100.0

    VMAX = np.minimum(
        np.asarray(vel).reshape(6),
        0.35
    )

    if np.any(VMAX <= 0):
        raise RuntimeError("Invalid velocity limits")

    # =================================================
    # REFERENCE TRAJECTORY
    # =================================================

    reference_dir = Path(
        "results/rrt_smoothed/T2"
    )

    reference_summary = json.loads(
        (reference_dir/"comparison.json").read_text()
    )

    goal = reference_summary["modes"][MODE]["goal"]

    desired = np.asarray(goal["direction"])
    target = np.asarray(goal["target_m"])

    with np.load(
        reference_dir/(MODE+"_path.npz")
    ) as saved:

        waypoints = saved["q_rad"].copy()

    # Generate quintic reference internally.
    # This reference will NOT be executed directly.

    reference = [waypoints[0].copy()]

    for qa, qb in zip(
        waypoints[:-1],
        waypoints[1:]
    ):

        delta = qb-qa

        duration = max(
            DT,
            np.max(
                1.875*np.abs(delta)/VMAX
            ),
            np.sqrt(
                5.773503*np.max(np.abs(delta))/0.70
            )
        )

        n = int(np.ceil(duration/DT))

        for j in range(1,n+1):

            t = j/n

            s = (
                10*t**3
                -15*t**4
                +6*t**5
            )

            reference.append(qa+s*delta)

    QREF = np.asarray(reference)

    print("\n===== NMPC REFERENCE =====")
    print("Mode:", MODE)
    print("Reference samples:", len(QREF))
    print("Reference duration:", (len(QREF)-1)*DT)

    # =================================================
    # BUILD RECEDING-HORIZON OPTIMIZER
    # =================================================

    solver_cache = {}

    def build_solver(pairs):

        key = tuple(sorted(pairs))

        if key in solver_cache:
            return solver_cache[key]

        U = ca.MX.sym("U",6,N)

        P = ca.MX.sym(
            "P",
            12+6*N
        )

        q = P[:6]

        previous_u = P[6:12]

        J = 0
        G = []
        LBG = []
        UBG = []

        groups = []

        for (link, kind), indices in (
            collision.grouped_pairs(pairs).items()
        ):

            count = len(indices)

            parameters = ca.DM(
                db.parameters(indices)
            )

            margins = [

                collision.margin(
                    link, obs, solver=True
                )

                for obs in indices
            ]

            groups.append((

                link,
                indices,
                count,

                functions[kind].map(count),

                parameters,
                margins

            ))

        def add_constraints(qs):

            nonlocal J

            G.append(qs)

            LBG.extend(lower.tolist())
            UBG.extend(upper.tolist())

            if not groups:
                return

            A, B = fk(qs)

            for (
                link,
                indices,
                count,
                function,
                parameters,
                margins
            ) in groups:

                distances = ca.vec(

                    function(

                        ca.repmat(
                            A[:,link],1,count
                        ),

                        ca.repmat(
                            B[:,link],1,count
                        ),

                        ca.DM.ones(1,count)
                        *float(radii[link]),

                        parameters
                    )
                )

                G.append(distances)

                LBG.extend(margins)
                UBG.extend([np.inf]*count)

                # Actual soft-contact cost in NLP.

                if (
                    MODE == "RIGID_SOFT"
                    and link == TOOL
                ):

                    for j, obs in enumerate(indices):

                        if obs not in stiffness:
                            continue

                        overlap = ca.fmax(
                            0,
                            -distances[j]
                        )

                        force = (
                            stiffness[obs]*overlap
                        )

                        J += (
                            DT/2
                            * W_FORCE
                            * force**2
                        )

        for k in range(N):

            u = U[:,k]

            qr = P[
                12+6*k:
                18+6*k
            ]

            # Two collision substeps
            # within each prediction step.

            add_constraints(
                q+0.5*DT*u
            )

            q = q+DT*u

            add_constraints(q)

            J += (

                W_Q*ca.sumsqr(q-qr)

                + W_TCP*ca.sumsqr(
                    tcp(q)-tcp(qr)
                )

                + W_DIR*ca.sumsqr(
                    direction(q)-direction(qr)
                )

                + W_U*ca.sumsqr(u)

                + W_DU*ca.sumsqr(
                    u-previous_u
                )
            )

            previous_u = u

        J += W_TERMINAL*ca.sumsqr(
            q-qr
        )

        problem = {

            "x": ca.vec(U),

            "p": P,

            "f": J,

            "g": ca.vertcat(*G)
        }

        options = {

            "ipopt.print_level": 0,

            "print_time": False,

            "ipopt.max_iter": 100,

            "ipopt.max_cpu_time": 10.0,

            "ipopt.tol": 1e-5,

            "ipopt.acceptable_tol": 1e-4,

            "ipopt.acceptable_constr_viol_tol": 1e-6,

            "ipopt.hessian_approximation":
                "limited-memory"
        }

        solver = ca.nlpsol(
            "tracking_solver",
            "ipopt",
            problem,
            options
        )

        result = (
            solver,
            np.asarray(LBG),
            np.asarray(UBG)
        )

        # Prevent unlimited solver-cache growth.

        if len(solver_cache) >= 8:
            solver_cache.clear()

        solver_cache[key] = result

        return result

    def select_precise(*paths):

        candidates = set()

        samples = []

        for path in paths:

            path = np.asarray(path)

            samples.extend(path)

            samples.extend(
                (path[:-1]+path[1:])/2
            )

            candidates.update(
                collision.select_pairs(path)
            )

        keep = {(TOOL, ti)}

        for (link, kind), indices in (
            collision.grouped_pairs(candidates).items()
        ):

            count = len(indices)

            function = collision.mapped_function(
                kind, count
            )

            parameters = ca.DM(
                db.parameters(indices)
            )

            thresholds = np.asarray([
                max(
                    0.0,
                    collision.margin(
                        link, obs, solver=True
                    )
                ) + 0.010
                for obs in indices
            ])

            selected = np.zeros(
                count, dtype=bool
            )

            for qs in samples:

                A, B = collision.geometry(qs)

                d = np.asarray(
                    function(
                        ca.repmat(
                            ca.DM(A[:,link]),1,count
                        ),
                        ca.repmat(
                            ca.DM(B[:,link]),1,count
                        ),
                        ca.DM.ones(1,count)
                        *float(radii[link]),
                        parameters
                    )
                ).reshape(-1)

                selected |= (
                    d <= thresholds
                )

            for j, obs in enumerate(indices):

                if selected[j]:
                    keep.add((link,obs))

        return keep

    def predict(q,U):

        return np.vstack([

            q,

            q+DT*np.cumsum(
                U.T,
                axis=0
            )
        ])

    # =================================================
    # INITIAL STATE
    # =================================================

    q = QREF[0].copy()
    previous_u = np.zeros(6)

    resume_dir = (
        Path("results/nmpc_tracking/T2")
        / MODE
    )

    resume_summary = json.loads(
        (resume_dir/"rigid_summary.json").read_text()
    )

    with np.load(
        resume_dir/"rigid_trajectory.npz"
    ) as saved:

        old_Q = saved["q_rad"].copy()
        old_U = saved["u_rad_s"].copy()

        assert np.allclose(
            saved["target_m"],target
        )

        assert np.allclose(
            np.diff(saved["time_s"]),DT
        )

    assert len(old_Q) == len(old_U)+1
    assert len(old_U) > 0
    assert np.isfinite(old_Q).all()
    assert np.isfinite(old_U).all()

    assert resume_summary["mode"] == MODE

    assert resume_summary["nmpc_executed"]

    start_step = len(old_U)

    q = old_Q[-1].copy()
    previous_u = old_U[-1].copy()

    print("\\n===== RESUME NMPC =====")
    print("Previous accepted steps:",start_step)
    print("Reference index:",start_step)
    print("Start joints:",np.rad2deg(q))
    print("Original selection buffer:",m.LOCAL_BUFFER)

    validator.set_q(q)

    if not state_valid(q):
        raise RuntimeError("Initial state invalid")

    q_history = list(old_Q.copy())
    u_history = list(old_U.copy())

    solver_times = []
    cycle_times = []

    status = "MAX_STEPS"

    max_steps = (

        start_step+args.max_steps

        if args.max_steps > 0

        else len(QREF)+30
    )

    print("\n===== TRUE RECEDING-HORIZON NMPC =====")

    # =================================================
    # MPC CLOSED LOOP
    # =================================================

    for step in range(start_step,max_steps):

        cycle_start = time.monotonic()

        indices = np.minimum(

            np.arange(
                step+1,
                step+N+1
            ),

            len(QREF)-1
        )

        refs = QREF[indices]

        params = np.r_[
            q,
            previous_u,
            refs.reshape(-1)
        ]

        guess = np.clip(

            np.diff(

                np.vstack([q,refs]),

                axis=0

            ).T/DT,

            -VMAX[:,None],

            VMAX[:,None]
        )


        active = select_precise(
            predict(q,guess),
            np.vstack([q,refs])
        )

        accepted = False
        interrupted = False

        cycle_solver_ms = 0.0

        for attempt in range(3):

            solver, lbg, ubg = build_solver(active)

            print(

                f"Step {step+1:03d} | "

                f"Attempt {attempt+1} | "

                f"Pairs {len(active)} | "

                f"Constraints {len(lbg)}",

                flush=True
            )

            t0 = time.monotonic()

            try:

                sol = solver(

                    x0=guess.reshape(
                        -1,order="F"
                    ),

                    p=params,

                    lbx=np.tile(-VMAX,N),

                    ubx=np.tile(VMAX,N),

                    lbg=lbg,

                    ubg=ubg
                )

            except KeyboardInterrupt:

                interrupted = True
                break

            except RuntimeError as error:

                print("Solver error:",error)
                break

            solve_ms = (
                time.monotonic()-t0
            )*1000

            cycle_solver_ms += solve_ms

            stats = solver.stats()

            return_status = stats["return_status"]

            print(

                "IPOPT:",return_status,

                "| Time:",round(solve_ms,2),"ms",

                flush=True
            )

            if return_status == "NonIpopt_Exception_Thrown":

                interrupted = True
                break

            if not stats["success"]:

                guess *= 0.5
                continue

            U = np.asarray(
                sol["x"]
            ).reshape(6,N,order="F")

            g = np.asarray(sol["g"]).reshape(-1)

            if (
                not np.isfinite(U).all()
                or not np.isfinite(g).all()
                or np.any(g < lbg-1e-6)
                or np.any(g > ubg+1e-6)
                or np.any(
                    np.abs(U)>VMAX[:,None]+1e-7
                )
            ):

                print("Numerical validation failed")
                continue

            trajectory = predict(q,U)

            if MODE == "RIGID_SOFT":

                new_pairs = select_precise(
                    trajectory
                ) - active

                new_soft = {
                    (link,obs)
                    for link,obs in new_pairs
                    if link == TOOL
                    and obs in stiffness
                }

                if new_soft:

                    active.update(new_soft)
                    guess = U.copy()

                    print(
                        "Added soft-cost pairs:",
                        len(new_soft)
                    )

                    continue

            valid, violations, reason = (

                validator.validate_prediction(
                    trajectory
                )
            )

            if not valid:

                print("Rejected:",reason)

                active.update(violations)

                guess = U*0.5

                continue

            # Execute ONLY the first optimized input.
            # Never substitute the reference trajectory.

            u = U[:,0].copy()

            q = q+DT*u

            validator.set_q(q)

            previous_u = u

            q_history.append(q.copy())

            u_history.append(u.copy())

            solver_times.append(cycle_solver_ms)

            cycle_times.append(
                (time.monotonic()-cycle_start)*1000
            )

            accepted = True

            error = np.linalg.norm(
                np.asarray(tcp(q)).reshape(3)
                -target
            )*1000

            tracking_error = np.linalg.norm(
                q-refs[0]
            )

            angle = np.degrees(

                np.arccos(

                    np.clip(

                        np.dot(

                            np.asarray(
                                direction(q)
                            ).reshape(3),

                            desired
                        ),

                        -1,1
                    )
                )
            )

            _,gap = collision.evaluate(q)

            speed = np.max(np.abs(u))

            print(

                f"Accepted {step+1:03d} | "

                f"Goal error {error:.3f} mm | "

                f"Tracking {tracking_error:.5f} rad | "

                f"Direction {angle:.3f} deg | "

                f"Gap {gap*1000:.3f} mm | "

                f"Velocity {speed:.4f}",

                flush=True
            )

            if (

                error <= 3.0

                and angle <= 5.0

                and 0 <= gap <= 0.003

                and speed <= 0.01
            ):

                status = "GOAL_REACHED"

            break

        if interrupted:

            status = "INTERRUPTED"
            break

        if not accepted:

            status = "NO_ACCEPTED_CONTROL"
            break

        if status == "GOAL_REACHED":
            break

    # =================================================
    # SAVE ACTUAL MPC TRAJECTORY
    # =================================================

    Q = np.asarray(q_history)

    U = np.asarray(
        u_history
    ).reshape(-1,6)

    P = np.asarray([

        np.asarray(tcp(q)).reshape(3)

        for q in Q
    ])

    _,final_gap = collision.evaluate(Q[-1])

    final_direction = np.asarray(
        direction(Q[-1])
    ).reshape(3)

    final_angle = np.degrees(

        np.arccos(

            np.clip(

                np.dot(
                    final_direction,
                    desired
                ),

                -1,1
            )
        )
    )

    metrics = path_metrics(Q)

    output = Path(

        "results/nmpc_tracking_v2/T2"

    )/MODE

    # Keep short tests separate from full experiments.

    if args.max_steps > 0:

        output = output/(
            "test_"+str(args.max_steps)
        )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(

        output/"rigid_trajectory.npz",

        q_rad=Q,

        u_rad_s=U,

        position_m=P,

        time_s=np.arange(len(Q))*DT,

        target_m=target
    )

    summary = {

        "controller": "Trajectory Tracking NMPC V1 + V2",
        "resumed_from_previous": True,
        "previous_steps": start_step,
        "continuation_steps": len(U)-start_step,
        "precise_pair_filter": True,
        "precise_buffer_m": 0.010,

        "target_id": TARGET,

        "mode": MODE,

        "status": status,

        "nmpc_executed": bool(len(U)),

        "reference_executed_directly": False,

        "prediction_horizon": N,

        "executed_steps": len(U),

        "simulated_duration_s": len(U)*DT,

        "final_error_mm": float(
            np.linalg.norm(P[-1]-target)*1000
        ),

        "final_direction_error_deg":
            float(final_angle),

        "final_target_clearance_mm":
            float(final_gap)*1000,

        "final_velocity_rad_s":
            float(np.max(np.abs(U[-1])))
            if len(U) else 0.0,

        "continuation_mean_solver_time_ms":
            float(np.mean(solver_times))
            if solver_times else None,

        "continuation_mean_control_cycle_ms":
            float(np.mean(cycle_times))
            if cycle_times else None,

        "sampled_validation_only": True,

        "physical_force_validated": False,

        "real_robot_safety_validated": False,

        **metrics
    }

    if len(U):

        summary["mean_solver_time_ms"] = (
            resume_summary["mean_solver_time_ms"]
            * start_step
            + sum(solver_times)
        )/len(U)

        summary["mean_control_cycle_ms"] = (
            resume_summary["mean_control_cycle_ms"]
            * start_step
            + sum(cycle_times)
        )/len(U)

    (output/"rigid_summary.json").write_text(

        json.dumps(summary,indent=2)
    )

    print("\n===== NMPC FINAL RESULTS =====")

    print(json.dumps(summary,indent=2))

    print("Saved:",output)

finally:
    p.disconnect()
