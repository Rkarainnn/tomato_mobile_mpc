
import argparse
import json
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

import robot_environment as re


# =====================================================
# 1. CONFIGURATION
# =====================================================

FK_DIR = Path("results/symbolic_kinematics")

MODEL_PATH = Path(
    "results/robot_collision_model_v2/"
    "robot_collision_model_v2.json"
)

OUTPUT = Path("results/symbolic_collision")

HOME_DEG = np.array([
    0, -45, 90, 0, 45, 0
], dtype=float)

SAFETY_MARGIN = 0.020

SELF_MARGIN = 0.003

GROUND_MARGIN = 0.020

LOCAL_DISTANCE = 0.150

SOFT_FORCE_WEIGHT = 1.0

REFERENCE_FORCE_LIMIT = 1.0

NUM_SEGMENT_SAMPLES = 33

EPS = 1e-12

RANDOM_SEED = 21


# =====================================================
# 2. LOAD UTILITIES
# =====================================================

def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


def load_kinematics():

    metadata = load_json(
        FK_DIR / "kinematics_metadata.json"
    )

    if not metadata[
        "sampled_validation_passed"
    ]:

        raise RuntimeError(
            "Symbolic FK validation did not pass."
        )

    required = [

        "fk.casadi",

        "ee_position.casadi",

        "jacobian.casadi",

        "all_link_fk.casadi",

        "capsule_fk.casadi",

        "capsule_jacobian.casadi"
    ]

    for name in required:

        if not (FK_DIR / name).is_file():

            raise FileNotFoundError(
                FK_DIR / name
            )

    model = load_json(MODEL_PATH)

    capsules = model["capsules"]

    ids = [
        m["id"] for m in capsules
    ]

    if ids != metadata["capsule_ids"]:

        raise RuntimeError(
            "Capsule ordering mismatch."
        )

    if len(capsules) != 7:

        raise RuntimeError(
            "Expected seven V2 capsules."
        )

    radii = np.asarray([
        m["radius_m"]
        for m in capsules
    ])

    if not np.allclose(

        radii,

        metadata["capsule_radii_m"],

        rtol=0,

        atol=1e-12
    ):

        raise RuntimeError(
            "Capsule radius mismatch."
        )

    fk = ca.Function.load(
        str(FK_DIR / "capsule_fk.casadi")
    )

    ee_fk = ca.Function.load(
        str(FK_DIR / "ee_position.casadi")
    )

    return fk, ee_fk, capsules


# =====================================================
# 3. SYMBOLIC BASIC GEOMETRY
# =====================================================

def clamp(x, lower, upper):

    return ca.fmin(
        ca.fmax(x, lower),
        upper
    )


def safe_norm(x):

    # Regularized lower bound of the norm.

    return (

        ca.sqrt(
            ca.dot(x, x) + EPS
        )

        - np.sqrt(EPS)
    )


def point_segment_distance(point, a, b):

    direction = b-a

    length2 = ca.dot(
        direction,
        direction
    )

    t = ca.dot(

        point-a,

        direction

    ) / ca.fmax(length2, EPS)

    t = clamp(t, 0.0, 1.0)

    closest = a+t*direction

    return safe_norm(
        point-closest
    )


def point_aabb_distance(point, center, half):

    difference = point-center

    outside = ca.fmax(

        ca.fabs(difference)-half,

        0.0
    )

    return safe_norm(outside)


# =====================================================
# 4. SEGMENT SAMPLING
# =====================================================

def segment_samples(a, b):

    samples = []

    for t in np.linspace(

        0.0,

        1.0,

        NUM_SEGMENT_SAMPLES
    ):

        samples.append(

            (1.0-t)*a+t*b
        )

    return samples


def sampling_margin(a, b):

    # Every point on the segment is at most
    # half a sampling interval away from
    # one of the sample points.

    length_upper = ca.sqrt(

        ca.dot(b-a, b-a)+EPS
    )

    return (

        length_upper

        / (2*(NUM_SEGMENT_SAMPLES-1))
    )


# =====================================================
# 5. CAPSULE TO CAPSULE
# =====================================================

def capsule_capsule_lower_bound(

    a, b, radius,

    c, d, obstacle_radius
):

    values = []

    for point in segment_samples(a, b):

        distance = point_segment_distance(

            point,

            c,

            d
        )

        values.append(distance)

    minimum = ca.mmin(

        ca.vertcat(*values)
    )

    return (

        minimum

        - sampling_margin(a, b)

        - radius

        - obstacle_radius
    )


# =====================================================
# 6. CAPSULE TO SPHERE
# =====================================================

def capsule_sphere_lower_bound(

    a, b, radius,

    center, obstacle_radius
):

    return (

        point_segment_distance(

            center,

            a,

            b
        )

        - radius

        - obstacle_radius
    )


# =====================================================
# 7. CAPSULE TO AABB
# =====================================================

def capsule_aabb_lower_bound(

    a, b, radius,

    center, half
):

    values = []

    for point in segment_samples(a, b):

        distance = point_aabb_distance(

            point,

            center,

            half
        )

        values.append(distance)

    minimum = ca.mmin(

        ca.vertcat(*values)
    )

    return (

        minimum

        - sampling_margin(a, b)

        - radius
    )


# =====================================================
# 8. CAPSULE TO GROUND
# =====================================================

def capsule_ground_distance(

    a, b, radius, ground_z
):

    return (

        ca.fmin(a[2], b[2])

        - radius

        - ground_z
    )


# =====================================================
# 9. BUILD SYMBOLIC COLLISION FUNCTIONS
# =====================================================

class SymbolicCollision:

    def __init__(self, fk, capsules):

        self.capsules = capsules

        self.n = len(capsules)

        q = ca.SX.sym("q", 6)

        A, B = fk(q)

        # Rigid capsule parameters:
        # c[3], d[3], radius

        rigid = ca.SX.sym("rigid", 7)

        # Sphere parameters:
        # center[3], radius

        sphere = ca.SX.sym("sphere", 4)

        # Box parameters:
        # center[3], half_extents[3]

        box = ca.SX.sym("box", 6)

        stiffness = ca.SX.sym("stiffness")

        ground_z = ca.SX.sym("ground_z")

        rigid_distances = []

        sphere_distances = []

        box_distances = []

        ground_distances = []

        for i, model in enumerate(capsules):

            a = A[:, i]
            b = B[:, i]

            radius = float(
                model["radius_m"]
            )

            rigid_distances.append(

                capsule_capsule_lower_bound(

                    a, b, radius,

                    rigid[:3],

                    rigid[3:6],

                    rigid[6]
                )
            )

            sphere_distances.append(

                capsule_sphere_lower_bound(

                    a, b, radius,

                    sphere[:3],

                    sphere[3]
                )
            )

            box_distances.append(

                capsule_aabb_lower_bound(

                    a, b, radius,

                    box[:3],

                    box[3:6]
                )
            )

            ground_distances.append(

                capsule_ground_distance(

                    a, b, radius,

                    ground_z
                )
            )

        dr = ca.vertcat(*rigid_distances)

        dt = ca.vertcat(*sphere_distances)

        db = ca.vertcat(*box_distances)

        dg = ca.vertcat(*ground_distances)

        # Soft contact proxy

        overlap = ca.fmax(-db, 0.0)

        force = stiffness*overlap

        force_cost = (

            SOFT_FORCE_WEIGHT

            * ca.dot(force, force)
        )

        self.rigid = ca.Function(

            "rigid_clearance",

            [q, rigid],

            [dr]
        )

        self.tomato = ca.Function(

            "tomato_clearance",

            [q, sphere],

            [dt]
        )

        self.box = ca.Function(

            "box_clearance",

            [q, box],

            [db]
        )

        self.ground = ca.Function(

            "ground_clearance",

            [q, ground_z],

            [dg]
        )

        self.soft = ca.Function(

            "soft_contact",

            [q, box, stiffness],

            [db, overlap, force, force_cost]
        )

        self.rigid_jacobian = ca.Function(

            "rigid_jacobian",

            [q, rigid],

            [ca.jacobian(dr, q)]
        )

        self.tomato_jacobian = ca.Function(

            "tomato_jacobian",

            [q, sphere],

            [ca.jacobian(dt, q)]
        )

        self.box_jacobian = ca.Function(

            "box_jacobian",

            [q, box],

            [ca.jacobian(db, q)]
        )

        self.soft_gradient = ca.Function(

            "soft_cost_gradient",

            [q, box, stiffness],

            [ca.gradient(force_cost, q)]
        )

    def export(self, output):

        functions = {

            "rigid_clearance": self.rigid,

            "tomato_clearance": self.tomato,

            "box_clearance": self.box,

            "ground_clearance": self.ground,

            "soft_contact": self.soft,

            "rigid_jacobian": self.rigid_jacobian,

            "tomato_jacobian":
                self.tomato_jacobian,

            "box_jacobian": self.box_jacobian,

            "soft_cost_gradient":
                self.soft_gradient
        }

        for name, function in functions.items():

            function.save(

                str(output / f"{name}.casadi")
            )


# =====================================================
# 10. OBSTACLE PARAMETER CONVERSION
# =====================================================

def rigid_parameters(model):

    return np.asarray(

        model["endpoint_a_m"]

        + model["endpoint_b_m"]

        + [model["collision_radius_m"]],

        dtype=float
    )


def tomato_parameters(model):

    return np.asarray(

        model["center_m"]

        + [max(model["semi_axes_m"])],

        dtype=float
    )


def box_parameters(model):

    return np.asarray(

        model["center_m"]

        + model["half_extents_m"],

        dtype=float
    )


# =====================================================
# 11. LOAD ENVIRONMENT MODELS
# =====================================================

def load_environment():

    source = re.find_source()

    directory = (

        source

        / "integrated_environment_v2"
    )

    environment = load_json(

        directory / "environment_model.json"
    )

    if environment.get(

        "coordinate_frame"

    ) != "robot_base":

        raise RuntimeError(
            "Environment coordinate mismatch."
        )

    rigid = environment["rigid_capsules"]

    tomatoes = environment["tomatoes"]

    soft = environment["soft_regions"]

    fallback = environment.get(

        "unresolved_rigid_boxes", []
    )

    # Unclassified geometry:
    # group observed semantic points into
    # conservative 40 mm fallback boxes.

    unknown_boxes = []

    with np.load(

        source / "semantic_map.npz",

        allow_pickle=False

    ) as data:

        points = data["points"]

        labels = data["labels"].reshape(-1)

    unclassified = points[labels == 0]

    if len(unclassified):

        voxel = 0.040

        keys = np.unique(

            np.floor(

                unclassified / voxel

            ).astype(np.int64),

            axis=0
        )

        for i, key in enumerate(keys):

            center = (

                key+0.5

            )*voxel

            unknown_boxes.append({

                "id": f"UC{i:04d}",

                "center_m": center.tolist(),

                "half_extents_m": [

                    voxel/2+0.008

                ]*3
            })

    print("\n===== ENVIRONMENT =====")

    print("Source:", source.resolve())

    print("Rigid capsules:", len(rigid))

    print("Tomatoes:", len(tomatoes))

    print("Soft regions:", len(soft))

    print("Rigid fallback boxes:", len(fallback))

    print(

        "Unclassified fallback boxes:",

        len(unknown_boxes)
    )

    return {

        "source": source,

        "rigid": rigid,

        "tomatoes": tomatoes,

        "soft": soft,

        "fallback": fallback,

        "unclassified": unknown_boxes
    }


# =====================================================
# 12. NUMERIC ROBOT CAPSULES
# =====================================================

def numeric_capsules(fk, capsules, q):

    A, B = fk(q)

    A = np.asarray(A).T

    B = np.asarray(B).T

    result = []

    for i, model in enumerate(capsules):

        result.append({

            "id": model["id"],

            "link_name": model["link_name"],

            "endpoint_a_m": A[i].tolist(),

            "endpoint_b_m": B[i].tolist(),

            "radius_m": model["radius_m"]
        })

    return result


# =====================================================
# 13. DISTANCE VALIDATION
# =====================================================

def compare_distance(

    category,

    link,

    obstacle,

    symbolic,

    exact,

    pose
):

    symbolic = float(symbolic)

    exact = float(exact)

    return {

        "pose": pose,

        "category": category,

        "link": link,

        "obstacle": obstacle,

        "symbolic_mm": symbolic*1000,

        "exact_mm": exact*1000,

        "conservatism_mm": (

            exact-symbolic

        )*1000,

        "upper_bound_violation": bool(

            symbolic > exact+1e-8
        )
    }


def validate_pose(

    collision,

    fk,

    capsules,

    environment,

    q,

    pose
):

    robots = numeric_capsules(

        fk,

        capsules,

        q
    )

    records = []

    groups = [

        (

            "Rigid",

            environment["rigid"],

            collision.rigid,

            rigid_parameters,

            re.capsule_distance
        ),

        (

            "Tomato",

            environment["tomatoes"],

            collision.tomato,

            tomato_parameters,

            re.tomato_distance
        ),

        (

            "Soft",

            environment["soft"],

            collision.box,

            box_parameters,

            re.capsule_box_distance
        ),

        (

            "Rigid fallback",

            environment["fallback"],

            collision.box,

            box_parameters,

            re.capsule_box_distance
        ),

        (

            "Unclassified",

            environment["unclassified"],

            collision.box,

            box_parameters,

            re.capsule_box_distance
        )
    ]

    for category, obstacles, function, params, reference in groups:

        if not obstacles:

            continue

        # Batch evaluation over obstacles.

        parameters = np.column_stack([

            params(o)

            for o in obstacles
        ])

        mapped = function.map(

            len(obstacles)
        )

        Q = np.repeat(

            q.reshape(6, 1),

            len(obstacles),

            axis=1
        )

        distances = np.asarray(

            mapped(Q, parameters)
        )

        for j, obstacle in enumerate(obstacles):

            for i, robot in enumerate(robots):

                symbolic = distances[i, j]

                exact = reference(

                    robot,

                    obstacle
                )

                records.append(

                    compare_distance(

                        category,

                        robot["link_name"],

                        obstacle["id"],

                        symbolic,

                        exact,

                        pose
                    )
                )

    return records


# =====================================================
# 14. FINITE DIFFERENCE JACOBIAN
# =====================================================

def finite_difference(

    function,

    q,

    parameter,

    h=1e-6
):

    result = np.asarray(

        function(q, parameter)

    ).reshape(-1)

    J = np.zeros(

        (len(result), len(q))
    )

    for i in range(len(q)):

        qp = q.copy()

        qm = q.copy()

        qp[i] += h

        qm[i] -= h

        fp = np.asarray(

            function(qp, parameter)

        ).reshape(-1)

        fm = np.asarray(

            function(qm, parameter)

        ).reshape(-1)

        J[:, i] = (

            fp-fm

        )/(2*h)

    return J


def validate_gradients(

    collision,

    environment,

    q
):

    records = []

    tests = [

        (

            "Rigid",

            collision.rigid,

            collision.rigid_jacobian,

            environment["rigid"],

            rigid_parameters
        ),

        (

            "Tomato",

            collision.tomato,

            collision.tomato_jacobian,

            environment["tomatoes"],

            tomato_parameters
        ),

        (

            "Soft",

            collision.box,

            collision.box_jacobian,

            environment["soft"],

            box_parameters
        )
    ]

    for category, f, jf, models, params in tests:

        for model in models[:10]:

            parameter = params(model)

            J = np.asarray(

                jf(q, parameter)
            )

            J_ref = finite_difference(

                f,

                q,

                parameter
            )

            error = float(

                np.max(np.abs(J-J_ref))
            )

            records.append({

                "category": category,

                "obstacle": model["id"],

                "max_error": error,

                "finite": bool(

                    np.isfinite(J).all()
                )
            })

    return records


# =====================================================
# 15. SYNTHETIC CONTACT GRADIENT TEST
# =====================================================

def validate_soft_contact(

    collision,

    fk,

    capsules,

    q
):

    A, B = fk(q)

    A = np.asarray(A)

    B = np.asarray(B)

    # Synthetic box around the last capsule.
    # This is only a function test,
    # not a physical environment modification.

    center = (

        A[:, -1]+B[:, -1]

    )/2

    box = np.concatenate([

        center,

        [0.025, 0.025, 0.025]
    ])

    stiffness = 20.0

    d, overlap, force, cost = (

        collision.soft(

            q,

            box,

            stiffness
        )
    )

    gradient = np.asarray(

        collision.soft_gradient(

            q,

            box,

            stiffness
        )

    ).reshape(-1)

    return {

        "synthetic_test": True,

        "maximum_force_proxy_N": float(

            np.max(np.asarray(force))
        ),

        "cost": float(cost),

        "gradient_finite": bool(

            np.isfinite(gradient).all()
        ),

        "gradient_norm": float(

            np.linalg.norm(gradient)
        )
    }


# =====================================================
# 16. HOME DISTANCE AND FORCE ANALYSIS
# =====================================================

def home_analysis(

    collision,

    environment,

    q,

    capsules,

    records
):

    summary = {}

    categories = [

        "Rigid",

        "Tomato",

        "Soft",

        "Rigid fallback",

        "Unclassified"
    ]

    for category in categories:

        matches = [

            r for r in records

            if r["category"] == category
        ]

        if not matches:

            continue

        nearest = min(

            matches,

            key=lambda r: r["symbolic_mm"]
        )

        summary[category] = nearest

        print(

            f"{category:16s} | "

            f'{nearest["link"]} / '

            f'{nearest["obstacle"]} | '

            f'{nearest["symbolic_mm"]:.3f} mm'
        )

    local = [

        r for r in records

        if r["symbolic_mm"]

        <= LOCAL_DISTANCE*1000
    ]

    forces = []

    for leaf in environment["soft"]:

        parameter = box_parameters(leaf)

        stiffness = float(

            leaf["stiffness_N_per_m"]
        )

        d, overlap, force, cost = (

            collision.soft(

                q,

                parameter,

                stiffness
            )
        )

        forces.extend(

            np.asarray(force).reshape(-1).tolist()
        )

    ground = np.asarray(

        collision.ground(q, 0.0)

    ).reshape(-1)

    ground_results = []

    for i, model in enumerate(capsules):

        ground_results.append({

            "link": model["link_name"],

            "distance_mm": float(

                ground[i]*1000
            ),

            "mounting_review_required": bool(

                model["link_name"] == "link_0"
            )
        })

    return {

        "nearest": summary,

        "local_pairs": len(local),

        "total_pairs": len(records),

        "maximum_force_proxy_N": float(

            max(forces, default=0.0)
        ),

        "ground_results": ground_results
    }


# =====================================================
# 17. BENCHMARK
# =====================================================

def benchmark(

    collision,

    environment,

    q
):

    tests = []

    if environment["rigid"]:

        tests.append((

            "Rigid clearance (7 links)",

            collision.rigid,

            [

                q,

                rigid_parameters(

                    environment["rigid"][0]
                )
            ]
        ))

    if environment["tomatoes"]:

        tests.append((

            "Tomato clearance (7 links)",

            collision.tomato,

            [

                q,

                tomato_parameters(

                    environment["tomatoes"][0]
                )
            ]
        ))

    if environment["soft"]:

        leaf = environment["soft"][0]

        tests.append((

            "Soft clearance (7 links)",

            collision.box,

            [q, box_parameters(leaf)]
        ))

        tests.append((

            "Soft contact + cost",

            collision.soft,

            [

                q,

                box_parameters(leaf),

                leaf["stiffness_N_per_m"]
            ]
        ))

        tests.append((

            "Soft cost gradient",

            collision.soft_gradient,

            [

                q,

                box_parameters(leaf),

                leaf["stiffness_N_per_m"]
            ]
        ))

    result = {}

    for name, function, args in tests:

        function(*args)

        start = perf_counter()

        for _ in range(1000):

            function(*args)

        elapsed = perf_counter()-start

        # Mean time of 1000 evaluations, in ms.

        result[name] = float(elapsed)

    return result


# =====================================================
# 18. VALIDATION FIGURE
# =====================================================

def plot_validation(

    records,

    gradient_records,

    timings
):

    fig, axes = plt.subplots(

        2, 2,

        figsize=(16, 11),

        layout="constrained"
    )

    categories = [

        "Rigid",

        "Tomato",

        "Soft",

        "Unclassified"
    ]

    colors = [

        "#65717c",

        "#d43d32",

        "#659c54",

        "#c6a34b"
    ]

    ax = axes[0, 0]

    for category, color in zip(categories, colors):

        matches = [

            r for r in records

            if r["category"] == category
        ]

        ax.scatter(

            [r["exact_mm"] for r in matches],

            [r["symbolic_mm"] for r in matches],

            s=6,

            alpha=0.30,

            color=color,

            label=category
        )

    values = [

        r[key]

        for r in records

        for key in ["exact_mm", "symbolic_mm"]
    ]

    low = min(values)

    high = max(values)

    ax.plot(

        [low, high],

        [low, high],

        "k--",

        label="Exact agreement"
    )

    ax.set_xlabel("Exact reference distance (mm)")

    ax.set_ylabel("Symbolic lower bound (mm)")

    ax.set_title("A. Distance Validation")

    ax.legend(fontsize=8)

    # Conservatism distribution

    ax = axes[0, 1]

    for category, color in zip(categories, colors):

        errors = [

            r["conservatism_mm"]

            for r in records

            if r["category"] == category
        ]

        if errors:

            ax.hist(

                errors,

                bins=40,

                alpha=0.45,

                color=color,

                label=category
            )

    ax.set_xlabel("Exact - symbolic distance (mm)")

    ax.set_ylabel("Count")

    ax.set_title("B. Conservative Distance Error")

    ax.legend(fontsize=8)

    # Jacobian errors

    ax = axes[1, 0]

    errors = [

        r["max_error"]

        for r in gradient_records
    ]

    ax.plot(

        np.arange(len(errors)),

        errors,

        color="#547fb5",

        marker=".",

        markersize=4
    )

    ax.axhline(

        1e-4,

        color="#d89b45",

        linestyle="--",

        label="Diagnostic tolerance"
    )

    ax.set_xlabel("Gradient test index")

    ax.set_ylabel("Maximum component error")

    ax.set_title("C. Gradient Validation")

    ax.legend(fontsize=8)

    # Benchmark

    ax = axes[1, 1]

    bars = ax.barh(

        list(timings.keys()),

        list(timings.values()),

        color="#659c54"
    )

    ax.bar_label(

        bars,

        fmt="%.4f ms",

        padding=3,

        fontsize=8
    )

    ax.set_xlim(

        0,

        max(timings.values())*1.45
    )

    ax.set_xlabel("Mean evaluation time (ms)")

    ax.set_title("D. CasADi Collision Evaluation")

    for ax in axes.ravel():

        ax.grid(alpha=0.20)

    fig.suptitle(

        "NTU LCL | Symbolic Collision Constraints",

        fontsize=17
    )

    fig.savefig(

        OUTPUT / "symbolic_collision_validation.png",

        dpi=220
    )

    return fig


# =====================================================
# 19. SOFT CONTACT RESPONSE FIGURE
# =====================================================

def plot_soft_response():

    delta = np.linspace(0.0, 0.060, 200)

    stiffness_values = [

        5.0,

        12.2,

        20.0,

        40.0
    ]

    fig, axes = plt.subplots(

        1, 2,

        figsize=(14, 6),

        layout="constrained"
    )

    for k in stiffness_values:

        force = k*delta

        axes[0].plot(

            delta*1000,

            force,

            label=f"k = {k:g} N/m"
        )

        axes[1].plot(

            delta*1000,

            SOFT_FORCE_WEIGHT*force**2,

            label=f"k = {k:g} N/m"
        )

    axes[0].axhline(

        REFERENCE_FORCE_LIMIT,

        color="#d43d32",

        linestyle="--",

        label="Illustrative 1 N limit"
    )

    axes[0].set_title("A. Hypothetical Force Response")

    axes[0].set_ylabel("Force proxy (N)")

    axes[1].set_title("B. NMPC Soft Contact Cost")

    axes[1].set_ylabel("Squared force proxy (N²)")

    for ax in axes:

        ax.set_xlabel("Geometric overlap (mm)")

        ax.grid(alpha=0.25)

        ax.legend()

    fig.suptitle(

        "NTU LCL | Assumed Linear Spring Model",

        fontsize=16
    )

    fig.savefig(

        OUTPUT / "soft_contact_response.png",

        dpi=220
    )

    return fig


# =====================================================
# 20. CLOSEST DISTANCE COMPARISON
# =====================================================

def plot_home(records):

    categories = [

        "Rigid",

        "Tomato",

        "Soft",

        "Unclassified"
    ]

    fig, axes = plt.subplots(

        2, 2,

        figsize=(16, 10),

        layout="constrained"
    )

    for ax, category in zip(axes.ravel(), categories):

        matches = [

            r for r in records

            if r["category"] == category
        ]

        matches.sort(

            key=lambda r: r["symbolic_mm"]
        )

        matches = matches[:10]

        if not matches:

            ax.set_title(category+" | No objects")

            continue

        names = [

            r["link"]+" / "+r["obstacle"]

            for r in matches
        ]

        y = np.arange(len(matches))

        ax.barh(

            y-0.17,

            [r["exact_mm"] for r in matches],

            height=0.32,

            label="Exact numeric",

            color="#659c54"
        )

        ax.barh(

            y+0.17,

            [r["symbolic_mm"] for r in matches],

            height=0.32,

            label="Symbolic lower bound",

            color="#547fb5"
        )

        ax.axvline(0, color="black")

        ax.axvline(

            SAFETY_MARGIN*1000,

            color="#d89b45",

            linestyle="--"
        )

        ax.set_yticks(y, names)

        ax.invert_yaxis()

        ax.set_xlabel("Clearance (mm)")

        ax.set_title(category+" | Closest pairs")

        ax.legend(fontsize=8)

        ax.grid(axis="x", alpha=0.2)

    fig.suptitle(

        "NTU LCL | Symbolic vs Numeric Clearance",

        fontsize=17
    )

    fig.savefig(

        OUTPUT / "home_clearance_comparison.png",

        dpi=220
    )

    return fig


# =====================================================
# 21. SAVE CSV
# =====================================================

def save_csv(path, records):

    if not records:

        return

    with open(

        path,

        "w",

        newline="",

        encoding="utf-8"

    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(records[0].keys())
        )

        writer.writeheader()

        writer.writerows(records)


# =====================================================
# 22. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--random-tests",

        type=int,

        default=5
    )

    parser.add_argument(

        "--plot",

        action="store_true"
    )

    args = parser.parse_args()

    if args.random_tests < 0:

        parser.error(

            "Random tests must be nonnegative."
        )

    if not args.plot:

        plt.switch_backend("Agg")

    OUTPUT.mkdir(

        parents=True,

        exist_ok=True
    )

    re.test_distance_functions()

    fk, ee_fk, capsules = load_kinematics()

    environment = load_environment()

    print("\n===== BUILD SYMBOLIC COLLISION =====")

    start = perf_counter()

    collision = SymbolicCollision(

        fk,

        capsules
    )

    print(

        "Build time:",

        round(perf_counter()-start, 4),

        "s"
    )

    q_home = np.deg2rad(HOME_DEG)

    poses = [

        ("home", q_home)
    ]

    rng = np.random.default_rng(RANDOM_SEED)

    # Static mathematical test configurations.
    # No robot motion is executed.

    for i in range(args.random_tests):

        q = q_home + rng.uniform(

            -np.deg2rad(25),

            np.deg2rad(25),

            size=6
        )

        poses.append((

            f"random_{i:03d}",

            q
        ))

    records = []

    gradient_records = []

    print("\n===== DISTANCE VALIDATION =====")

    for name, q in poses:

        start = perf_counter()

        rows = validate_pose(

            collision,

            fk,

            capsules,

            environment,

            q,

            name
        )

        records.extend(rows)

        violations = sum(

            r["upper_bound_violation"]

            for r in rows
        )

        gradients = validate_gradients(

            collision,

            environment,

            q
        )

        for row in gradients:

            row["pose"] = name

        gradient_records.extend(gradients)

        print(

            f"{name:12s} | "

            f"Pairs: {len(rows):6d} | "

            f"Bound violations: {violations} | "

            f"Time: {perf_counter()-start:.3f} s",

            flush=True
        )

    home_records = [

        r for r in records

        if r["pose"] == "home"
    ]

    print("\n===== HOME CLEARANCE =====")

    summary = home_analysis(

        collision,

        environment,

        q_home,

        capsules,

        home_records
    )

    print("\n===== GROUND CLEARANCE =====")

    for row in summary["ground_results"]:

        print(

            row["link"],

            f'{row["distance_mm"]:.3f} mm',

            "(mounting review)"

            if row["mounting_review_required"]

            else ""
        )

    contact_test = validate_soft_contact(

        collision,

        fk,

        capsules,

        q_home
    )

    timings = benchmark(

        collision,

        environment,

        q_home
    )

    violations = int(sum(

        r["upper_bound_violation"]

        for r in records
    ))

    max_conservatism = float(max(

        r["conservatism_mm"]

        for r in records
    ))

    max_gradient_error = float(max(

        r["max_error"]

        for r in gradient_records
    ))

    finite_gradients = bool(all(

        r["finite"]

        for r in gradient_records
    ))

    finite_distances = bool(all(

        np.isfinite(r["symbolic_mm"])

        and np.isfinite(r["exact_mm"])

        for r in records
    ))

    # Piecewise distance functions can be
    # nonsmooth at changes of closest feature.

    passed = bool(

        violations == 0

        and finite_distances

        and finite_gradients

        and max_gradient_error <= 1e-4

        and contact_test["gradient_finite"]
    )

    metadata = {

        "robot": "TM5-900",

        "coordinate_frame": "robot_base",

        "source": str(

            environment["source"].resolve()
        ),

        "robot_model": str(

            MODEL_PATH.resolve()
        ),

        "robot_capsules": len(capsules),

        "segment_samples": NUM_SEGMENT_SAMPLES,

        "tested_configurations": len(poses),

        "tested_distance_pairs": len(records),

        "distance_bound_violations": violations,

        "maximum_conservatism_mm":
            max_conservatism,

        "maximum_gradient_error":
            max_gradient_error,

        "finite_gradients": finite_gradients,

        "distance_validation_passed": passed,

        "external_safety_margin_m":
            SAFETY_MARGIN,

        "self_reference_margin_m":
            SELF_MARGIN,

        "ground_reference_margin_m":
            GROUND_MARGIN,

        "local_distance_m":
            LOCAL_DISTANCE,

        "soft_contact_test": contact_test,

        "home_summary": summary,

        "evaluation_time_ms": timings,

        "self_collision_checked": False,

        "occupancy_checked": False,

        "camera_attachment_validated": False,

        "physical_contact_calibrated": False,

        "motion_safety_validated": False
    }

    save_csv(

        OUTPUT / "distance_validation.csv",

        records
    )

    save_csv(

        OUTPUT / "gradient_validation.csv",

        gradient_records
    )

    with open(

        OUTPUT / "collision_metadata.json",

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            metadata,

            f,

            indent=4,

            allow_nan=False
        )

    if passed:

        collision.export(OUTPUT)

    else:

        print(

            "WARNING: Validation failed. "

            "Do not use existing exports."
        )

    print("\n===== FINAL RESULTS =====")

    print(

        "Tested configurations:",

        len(poses)
    )

    print(

        "Distance pairs:",

        len(records)
    )

    print(

        "Bound violations:",

        violations
    )

    print(

        "Maximum conservative error (mm):",

        max_conservatism
    )

    print(

        "Maximum gradient error:",

        max_gradient_error
    )

    print(

        "Finite gradients:",

        finite_gradients
    )

    print(

        "Home local pairs:",

        summary["local_pairs"]
    )

    print(

        "Home maximum force proxy (N):",

        summary["maximum_force_proxy_N"]
    )

    print(

        "Synthetic contact gradient finite:",

        contact_test["gradient_finite"]
    )

    print(

        "Validation:",

        "PASS" if passed else "FAIL"
    )

    print("\n===== BENCHMARK =====")

    for name, value in timings.items():

        print(

            f"{name:30s}: {value:.5f} ms"
        )

    figures = [

        plot_validation(

            records,

            gradient_records,

            timings
        ),

        plot_soft_response(),

        plot_home(home_records)
    ]

    print("\nResults:", OUTPUT.resolve())

    print(

        "Mathematical validation only. "

        "Motion safety not validated."
    )

    if args.plot:

        plt.show()

    for figure in figures:

        plt.close(figure)


if __name__ == "__main__":

    main()
