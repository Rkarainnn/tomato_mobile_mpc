
import argparse
import time
import numpy as np
import casadi as ca
import pybullet as p
import pybullet_data
import matplotlib.pyplot as plt

# ==============================
# 1. Simulation parameters
# ==============================

parser = argparse.ArgumentParser()
parser.add_argument(
    "--mode",
    choices=["avoid", "contact"],
    default="avoid"
)
args = parser.parse_args()

DT = 0.1
N = 15
MAX_SPEED = 0.25

K_LEAF = 20.0
F_MAX = 1.0

START = np.array([0.45, -0.30, 0.65])
GOAL = np.array([0.45, 0.30, 0.65])

LEAF = np.array([0.45, 0.0, 0.65])
LEAF_R = 0.10
ARM_R = 0.025

HARD = np.array([0.70, 0.0, 0.60])
HARD_R = 0.04

# ==============================
# 2. PyBullet environment
# ==============================

p.connect(p.GUI)
p.setAdditionalSearchPath(
    pybullet_data.getDataPath()
)

p.setGravity(0, 0, -9.81)
p.loadURDF("plane.urdf")

p.resetDebugVisualizerCamera(
    cameraDistance=1.8,
    cameraYaw=45,
    cameraPitch=-25,
    cameraTargetPosition=[0.35, 0, 0.5]
)

p.configureDebugVisualizer(
    p.COV_ENABLE_GUI, 0
)

robot = p.loadURDF(
    "kuka_iiwa/model.urdf",
    useFixedBase=True
)

EE = 6

def sphere(position, radius, color):
    visual = p.createVisualShape(
        p.GEOM_SPHERE,
        radius=radius,
        rgbaColor=color
    )

    return p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=visual,
        basePosition=position
    )

# Tomato target
sphere(GOAL, 0.045, [0.9, 0.1, 0.1, 1])

# Virtual flexible leaf region
sphere(LEAF, LEAF_R, [0.1, 0.8, 0.1, 0.55])

# Hard obstacle: greenhouse support
collision = p.createCollisionShape(
    p.GEOM_CYLINDER,
    radius=HARD_R,
    height=1.2
)

visual = p.createVisualShape(
    p.GEOM_CYLINDER,
    radius=HARD_R,
    length=1.2,
    rgbaColor=[0.5, 0.5, 0.5, 1]
)

hard_id = p.createMultiBody(
    baseMass=0,
    baseCollisionShapeIndex=collision,
    baseVisualShapeIndex=visual,
    basePosition=HARD
)

p.addUserDebugText(
    "Tomato target", GOAL + [0, 0, 0.08],
    [1, 0, 0], 1.3
)

p.addUserDebugText(
    "Soft leaf region", LEAF + [0, 0, 0.15],
    [0, 0.6, 0], 1.3
)

p.addUserDebugText(
    "Hard obstacle", HARD + [0, 0, 0.65],
    [0.2, 0.2, 0.2], 1.3
)

# ==============================
# 3. Inverse kinematics
# ==============================

lower = []
upper = []

for j in range(7):
    info = p.getJointInfo(robot, j)
    lower.append(info[8])
    upper.append(info[9])

lower = np.array(lower)
upper = np.array(upper)

def joint_position():
    return np.array([
        p.getJointState(robot, j)[0]
        for j in range(7)
    ])

def set_joints(q):
    for j in range(7):
        p.resetJointState(
            robot, j, float(q[j])
        )

def ee_position():
    return np.array(
        p.getLinkState(
            robot, EE,
            computeForwardKinematics=True
        )[4]
    )

def solve_ik(target):
    return np.array(
        p.calculateInverseKinematics(
            robot,
            EE,
            target.tolist(),
            lowerLimits=lower.tolist(),
            upperLimits=upper.tolist(),
            jointRanges=(upper-lower).tolist(),
            restPoses=joint_position().tolist(),
            maxNumIterations=150,
            residualThreshold=0.0001
        )[:7]
    )

def safe_move(target):

    q_old = joint_position()
    q_new = solve_ik(target)

    if np.any(q_new < lower) or np.any(q_new > upper):
        return False

    # Check interpolated joint configurations
    for alpha in np.linspace(0, 1, 12)[1:]:

        q = q_old + alpha * (q_new - q_old)
        set_joints(q)
        p.performCollisionDetection()

        contacts = p.getClosestPoints(
            robot, hard_id, distance=0.01
        )

        if contacts:
            set_joints(q_old)
            return False

    if np.linalg.norm(ee_position() - target) > 0.03:
        set_joints(q_old)
        return False

    return True

set_joints(
    np.array([0, 0.7, 0, -1.4, 0, 0.8, 0])
)

if not safe_move(START):
    print("Initial IK or collision check failed.")
    p.disconnect()
    raise SystemExit

# ==============================
# 4. MPC optimization model
# ==============================

opti = ca.Opti()

X = opti.variable(3, N + 1)
U = opti.variable(3, N)

x0 = opti.parameter(3)
ref = opti.parameter(3)
u_previous = opti.parameter(3)

opti.subject_to(X[:, 0] == x0)

Q = 30.0
R = 0.3
S = 0.5
P = 100.0

W_FORCE = 0.05
J = 0

def predicted_force(position):
    distance = ca.sqrt(
        ca.sumsqr(position - LEAF) + 1e-8
    )

    delta = ca.fmax(
        0, LEAF_R + ARM_R - distance
    )

    return K_LEAF * delta

for k in range(N):

    # Prediction model
    opti.subject_to(
        X[:, k+1] == X[:, k] + DT * U[:, k]
    )

    # Velocity constraint
    opti.subject_to(
        ca.sumsqr(U[:, k]) <= MAX_SPEED**2
    )

    # Tracking cost
    J += Q * ca.sumsqr(X[:, k+1] - ref)

    # Control input cost
    J += R * ca.sumsqr(U[:, k])

    # Smoothness cost
    if k == 0:
        du = U[:, k] - u_previous
    else:
        du = U[:, k] - U[:, k-1]

    J += S * ca.sumsqr(du)

    # Hard obstacle avoidance
    hard_distance_sq = (
        (X[0, k+1] - HARD[0])**2
        + (X[1, k+1] - HARD[1])**2
    )

    opti.subject_to(
        hard_distance_sq >=
        (HARD_R + ARM_R + 0.03)**2
    )

    # Leaf contact model
    F = predicted_force(X[:, k+1])

    if args.mode == "avoid":

        # No end-effector leaf contact
        opti.subject_to(
            ca.sumsqr(X[:, k+1] - LEAF)
            >= (LEAF_R + ARM_R + 0.01)**2
        )

    else:

        # Allow limited leaf contact
        opti.subject_to(F <= F_MAX)

        J += W_FORCE * F**2

    # Simplified Cartesian workspace
    opti.subject_to(
        opti.bounded(0.25, X[0, k+1], 0.75)
    )

    opti.subject_to(
        opti.bounded(-0.45, X[1, k+1], 0.45)
    )

    opti.subject_to(
        opti.bounded(0.35, X[2, k+1], 0.90)
    )

# Terminal cost
J += P * ca.sumsqr(X[:, N] - ref)

opti.minimize(J)

opti.solver(
    "ipopt",
    {"print_time": False},
    {
        "print_level": 0,
        "max_iter": 200,
        "tol": 1e-4
    }
)

# ==============================
# 5. Reference waypoints
# ==============================

if args.mode == "avoid":

    waypoints = [
        np.array([0.45, -0.16, 0.83]),
        np.array([0.45, 0.16, 0.83]),
        GOAL
    ]

else:

    # Partial contact near leaf boundary
    waypoints = [
        np.array([0.45, -0.16, 0.75]),
        np.array([0.45, 0.16, 0.75]),
        GOAL
    ]

# ==============================
# 6. Closed-loop MPC
# ==============================

trajectory = [ee_position()]
forces = []
errors = []
solve_times = []

last_u = np.zeros(3)
waypoint_id = 0
success = False

def leaf_force_numpy(position):

    distance = np.linalg.norm(position - LEAF)

    delta = max(
        0.0,
        LEAF_R + ARM_R - distance
    )

    return K_LEAF * delta

print("Simulation mode:", args.mode)

for step in range(300):

    current = ee_position()

    target = waypoints[waypoint_id]

    if np.linalg.norm(current - target) < 0.015:

        if waypoint_id == len(waypoints) - 1:
            print("Target reached!")
            success = True
            break

        waypoint_id += 1
        target = waypoints[waypoint_id]

    opti.set_value(x0, current)
    opti.set_value(ref, target)
    opti.set_value(u_previous, last_u)

    # Initial guess
    guess = np.linspace(
        current, target, N + 1
    ).T

    opti.set_initial(X, guess)
    opti.set_initial(U, np.zeros((3, N)))

    try:

        t0 = time.perf_counter()
        sol = opti.solve()

        elapsed = time.perf_counter() - t0

        u = np.array(
            sol.value(U[:, 0])
        ).reshape(3)

    except RuntimeError as e:

        print("MPC solver failed:", e)
        break

    next_position = current + DT * u

    if not safe_move(next_position):
        print("IK or hard collision check failed.")
        break

    actual = ee_position()
    force = leaf_force_numpy(actual)

    p.addUserDebugLine(
        current.tolist(),
        actual.tolist(),
        [0.1, 0.4, 1]
        if args.mode == "avoid"
        else [1, 0.5, 0],
        lineWidth=3
    )

    trajectory.append(actual.copy())
    forces.append(force)
    errors.append(np.linalg.norm(actual - GOAL))
    solve_times.append(elapsed)

    last_u = u

    print(
        f"Step {step:03d} | "
        f"Error: {errors[-1]:.3f} m | "
        f"Force: {force:.3f} N"
    )

    # Kinematic playback
    time.sleep(DT)

# ==============================
# 7. Evaluation
# ==============================

trajectory = np.array(trajectory)

length = np.sum(
    np.linalg.norm(
        np.diff(trajectory, axis=0), axis=1
    )
)

print("\n===== MPC Results =====")
print("Mode:", args.mode)
print("Success:", success)
print(f"Path length: {length:.4f} m")
print(f"Maximum leaf force: {max(forces, default=0):.4f} N")

if solve_times:
    print(
        f"Mean solver time: "
        f"{np.mean(solve_times)*1000:.2f} ms"
    )



# ==============================
# 8. Plot results
# ==============================

fig = plt.figure(figsize=(12, 8))

ax = fig.add_subplot(221, projection="3d")

ax.plot(
    trajectory[:, 0],
    trajectory[:, 1],
    trajectory[:, 2],
    label="End-effector trajectory"
)

ax.scatter(*GOAL, color="red", s=80, label="Tomato")
ax.scatter(*LEAF, color="green", s=80, label="Leaf")

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.set_title("MPC trajectory")
ax.legend()

ax2 = fig.add_subplot(222)
ax2.plot(np.arange(len(forces))*DT, forces)
ax2.axhline(F_MAX, linestyle="--", color="red")
ax2.set_title("Estimated leaf contact force")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Force (N)")
ax2.grid()

ax3 = fig.add_subplot(223)
ax3.plot(np.arange(len(errors))*DT, errors)
ax3.set_title("Distance to tomato")
ax3.set_xlabel("Time (s)")
ax3.set_ylabel("Error (m)")
ax3.grid()

ax4 = fig.add_subplot(224)
ax4.plot(np.array(solve_times)*1000)
ax4.set_title("MPC solver time")
ax4.set_xlabel("Step")
ax4.set_ylabel("Time (ms)")
ax4.grid()

plt.tight_layout()
plt.savefig(f"arm_mpc_{args.mode}.png", dpi=150)
plt.show()
print("Simulation finished. Close the PyBullet window to exit.")

while p.isConnected():
    time.sleep(0.05)