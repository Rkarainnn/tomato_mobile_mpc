import json
from pathlib import Path

import numpy as np
import pybullet as p

import nmpc_tcp_v4_fast as m
import nmpc_baseline as baseline
import collision_driven_refinement as ref
import symbolic_collision as sc
import tm5_greenhouse_scene as scene
import virtual_tool as vt

TARGET = "T3"
TOOL = 7
MAX_OVERLAP = 0.030
MAX_FORCE = 0.8

MODES = [
    "RIGID",
    "SOFT_CLEARANCE",
    "RIGID_SOFT"
]

source = Path(
    "results/goal_collision_refined/T3/comparison.json"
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
        "results/collision_refined_rigid_soft_path_comparison/T3/"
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



    INPUT = Path("results/collision_refined_rrt_rigid_soft/T3")
    OUTPUT = Path("results/collision_refined_rrt_smoothed/T3")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    W_FORCE = 10.0
    MAX_TRIALS = 40

    original = json.loads(
        (INPUT/"comparison.json").read_text()
    )

    def score(metrics):

        return (
            metrics["joint_path_length_rad"]
            + W_FORCE*metrics["max_force_proxy_N"]**2
        )

    summary = {}

    print("\n===== PATH OPTIMIZATION =====")

    for mode in MODES:

        collision.mode = mode

        source = INPUT/(mode+"_path.npz")

        if original["modes"][mode]["status"] != "PASS":
            continue

        with np.load(source) as data:
            path = data["q_rad"].copy()
            target = data["target_m"].copy()

        before = path_metrics(path)

        current = before
        accepted = 0
        trials = 0

        rng = np.random.default_rng(42)

        t0 = time.monotonic()
        deadline = t0 + 30.0

        print("\n=====", mode, "=====")
        print("Initial nodes:", len(path))

        for trial in range(MAX_TRIALS):

            if len(path) <= 2:
                break

            if time.monotonic() >= deadline:
                break

            trials += 1

            if trial == 0:

                i, j = 0, len(path)-1

            else:

                i, j = sorted(
                    rng.choice(
                        len(path), 2,
                        replace=False
                    )
                )

            if j-i < 2:
                continue

            # Fast collision screening
            if not edge_valid(
                path[i], path[j], deadline
            ):
                continue

            shortcut = np.vstack([
                path[:i+1],
                path[j:]
            ])

            # Full sampled collision validation
            ok, violations, reason = (
                validator.validate_prediction(
                    shortcut
                )
            )

            if not ok:
                continue

            metrics = path_metrics(shortcut)

            if score(metrics) >= score(current)-1e-9:
                continue

            path = shortcut
            current = metrics
            accepted += 1

            print(
                "Accepted shortcut:",
                accepted,
                "| Nodes:", len(path),
                "| TCP length:",
                round(current["tcp_path_length_m"],4),
                "| Force:",
                round(current["max_force_proxy_N"],4),
                flush=True
            )

        ok, violations, reason = (
            validator.validate_prediction(path)
        )

        if not ok:
            raise RuntimeError(
                "Final path rejected: "+str(reason)
            )

        result = {
            "status": "PASS",
            "trials": trials,
            "accepted_shortcuts": accepted,
            "optimization_time_s":
                time.monotonic()-t0,
            "before": before,
            "after": current,
            "cost_before": score(before),
            "cost_after": score(current),
            "goal": original["modes"][mode]["goal"]
        }

        summary[mode] = result

        np.savez_compressed(
            OUTPUT/(mode+"_path.npz"),
            q_rad=path,
            target_m=target
        )

        print("Nodes:",
              before["waypoints"],
              "->", current["waypoints"])

        print("TCP length:",
              before["tcp_path_length_m"],
              "->", current["tcp_path_length_m"])

        print("Joint length:",
              before["joint_path_length_rad"],
              "->", current["joint_path_length_rad"])

        print("Max overlap:",
              current["max_overlap_mm"], "mm")

        print("Force proxy:",
              current["max_force_proxy_N"], "N")

        (OUTPUT/"comparison.json").write_text(
            json.dumps({
                "target_id": TARGET,
                "method": "Shortcut smoothing",
                "force_weight": W_FORCE,
                "sampled_validation_only": True,
                "physical_force_validated": False,
                "modes": summary
            }, indent=2)
        )

    print("\n===== OPTIMIZATION COMPLETE =====")
    print("Saved:", OUTPUT)

finally:
    p.disconnect()
