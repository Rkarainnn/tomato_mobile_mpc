import json
import time
from pathlib import Path

import numpy as np
import casadi as ca

# Load existing mission models and validators
# without executing the RRT planning loop.

source = Path("plan_mission_rgbd.py").read_text()

anchor = "\ncurrent = HOME.copy()"

assert anchor in source

namespace = {
    "__name__": "mission_models",
    "__file__": "plan_mission_rgbd.py"
}

exec(
    compile(
        source.split(anchor,1)[0],
        "mission_models",
        "exec"
    ),
    namespace
)

g = namespace

MISSION = g["OUT"]

OUT = MISSION.parent/"mission_nmpc_execution"
OUT.mkdir(parents=True,exist_ok=True)

rows = json.loads(
    (MISSION/"summary.json").read_text()
)

assert len(rows)==len(g["saved"])
assert all(
    x["status"]=="MISSION_PATH_CANDIDATE"
    for x in rows
)

DT = 0.1
N = 5
VMAX = 0.35
AMAX = 0.70
MARGIN = 0.020

tcp = g["tcp"]

# ==========================================
# 1. Nonlinear MPC optimization problem
# ==========================================

S = ca.MX.sym("s",N+1)
V = ca.MX.sym("v",N+1)
U = ca.MX.sym("a",N)

P = ca.MX.sym("parameters",17)

s0 = P[0]
v0 = P[1]
length = P[2]

qa = P[3:9]
unit = P[9:15]

terminal_min = P[15]
previous_a = P[16]

q_goal = qa+length*unit
tcp_goal = tcp(q_goal)

objective = 0

constraints = [
    S[0]-s0,
    V[0]-v0,
    V[N]
]

for k in range(N):

    constraints.extend([
        S[k+1]-S[k]-DT*V[k]
        -0.5*DT**2*U[k],

        V[k+1]-V[k]-DT*U[k]
    ])

    qk = qa+S[k+1]*unit

    old_a = (
        previous_a if k==0
        else U[k-1]
    )

    objective += (
        40*ca.sumsqr(qk-q_goal)
        +100*ca.sumsqr(tcp(qk)-tcp_goal)
        +0.02*U[k]**2
        +0.02*(U[k]-old_a)**2
        -2*S[k+1]
    )

objective += (
    100*(length-S[N])**2
)

constraints.append(
    S[N]-terminal_min
)

solver = ca.nlpsol(
    "mission_nmpc",
    "ipopt",
    {
        "x":ca.vertcat(S,V,U),
        "p":P,
        "f":objective,
        "g":ca.vertcat(*constraints)
    },
    {
        "ipopt.print_level":0,
        "ipopt.max_iter":100,
        
        "ipopt.tol":1e-10,
        "ipopt.constr_viol_tol":1e-10,
        "ipopt.acceptable_tol":1e-9,
        "ipopt.acceptable_constr_viol_tol":1e-10,
        "ipopt.bound_relax_factor":0.0,
        "ipopt.honor_original_bounds":"yes",

        "print_time":False
    }
)

lbg = np.zeros(
    len(constraints)
)

ubg = lbg.copy()
ubg[-1] = np.inf

# ==========================================
# 2. State and experiment logging
# ==========================================

q = np.asarray(
    g["HOME"],float
).copy()

q_history = [q.copy()]
dq_history = [np.zeros(6)]
acc_history = [np.zeros(6)]

solve_times = []
validation_times = []

phase_history = ["HOME"]

events = []
reports = []

target_now = ""
phase_now = ""

def save_result(status):

    np.savez_compressed(
        OUT/"controlled_trajectory.npz",

        q_rad=np.asarray(q_history),

        dq_rad_s=np.asarray(
            dq_history
        ),

        ddq_rad_s2=np.asarray(
            acc_history
        ),

        time_s=DT*np.arange(
            len(q_history)
        ),

        phase=np.asarray(
            phase_history
        ),

        solver_time_ms=np.asarray(
            solve_times
        ),

        validation_time_ms=np.asarray(
            validation_times
        )
    )

    result = {
        "status":status,

        "controller":
            "path_constrained_nmpc",

        "completed_targets":
            len(g["picked"]),

        "optimized_steps":
            len(solve_times),

        "duration_s":
            DT*(len(q_history)-1),

        "mean_solver_ms":
            float(np.mean(solve_times))
            if solve_times else None,

        "max_solver_ms":
            float(np.max(solve_times))
            if solve_times else None,

        "mean_validation_ms":
            float(np.mean(validation_times))
            if validation_times else None,

        "max_velocity_rad_s":
            float(np.max(
                np.abs(dq_history)
            )),

        "max_acceleration_rad_s2":
            float(np.max(
                np.abs(acc_history)
            )),

        "physical_execution":False,
        "physical_grasp_validated":False,
        "physical_release_validated":False,

        "events":events,
        "phases":reports
    }

    (OUT/"summary.json").write_text(
        json.dumps(result,indent=2)
    )

    return result

# ==========================================
# 3. Solve one NMPC control step
# ==========================================

def solve_step(a,d,L,s,v,old_a):

    remaining = L-s

    k = np.arange(N+1)

    vmin = np.maximum(
        v-AMAX*k*DT,0
    )

    vmax = np.minimum.reduce([
        v+AMAX*k*DT,
        np.full(N+1,VMAX),
        AMAX*(N-k)*DT
    ])

    vmin[0] = v
    vmax[0] = v

    def travel(velocity):

        return DT*np.sum(
            (
                velocity[:-1]
                +velocity[1:]
            )/2
        )

    dmin = travel(vmin)
    dmax = travel(vmax)

    if remaining<dmin-1e-7:

        raise RuntimeError(
            "Insufficient braking distance"
        )

    end_travel = min(
        remaining,dmax
    )

    ratio = np.clip(
        (end_travel-dmin)
        /max(dmax-dmin,1e-12),
        0,1
    )

    vg = (
        vmin+ratio*(vmax-vmin)
    )

    sg = np.r_[
        s,
        s+np.cumsum(
            DT*(vg[:-1]+vg[1:])/2
        )
    ]

    ug = np.diff(vg)/DT

    terminal = (
        L
        if remaining<=dmax+1e-9
        else 0.0
    )

    lower = np.r_[
        np.zeros(N+1),
        np.zeros(N+1),
        np.full(N,-AMAX)
    ]

    upper = np.r_[
        np.full(N+1,L),
        np.full(N+1,VMAX),
        np.full(N,AMAX)
    ]

    start = time.perf_counter()

    solution = solver(
        x0=np.r_[sg,vg,ug],

        p=np.r_[
            s,v,L,a,d,
            terminal,old_a
        ],

        lbx=lower,
        ubx=upper,
        lbg=lbg,
        ubg=ubg
    )

    elapsed = (
        time.perf_counter()-start
    )*1000

    if not solver.stats()["success"]:

        raise RuntimeError(
            "NMPC solver failed: "
            +solver.stats()["return_status"]
        )

    x = np.asarray(
        solution["x"]
    ).reshape(-1)

    acceleration = float(
        x[2*(N+1)]
    )

    return acceleration,elapsed

# ==========================================
# 4. Execute each validated path segment
# ==========================================

def execute_path(path,validator,phase):

    global q,phase_now

    phase_now = phase

    path = np.asarray(path,float)

    if not np.allclose(
        path[0],q,atol=1e-7
    ):
        raise RuntimeError(
            "Mission discontinuity"
        )

    if not validator(q):
        raise RuntimeError(
            "Phase starting state blocked"
        )

    first = len(q_history)-1

    print(
        "\nNMPC:",target_now,phase,
        "| Waypoints:",len(path),
        flush=True
    )

    for goal in path[1:]:

        a = q.copy()
        delta = goal-a

        L = float(
            np.abs(delta).max()
        )

        if L<1e-8:
            continue

        d = delta/L

        s = 0.0
        v = 0.0
        old_a = 0.0

        for iteration in range(2000):

            if (
                L-s<1e-8
                and abs(v)<1e-7
            ):
                break

            u,solver_ms = solve_step(
                a,d,L,s,v,old_a
            )

            sn = (
                s+DT*v
                +0.5*DT**2*u
            )

            vn = v+DT*u

            if (
                sn<s-1e-8
                or sn>L+1e-8
                or vn< -1e-8
                or vn>VMAX+1e-8
                or abs(u)>AMAX+1e-8
            ):
                print(
                    "\n===== CONTROL DIAGNOSTICS =====",
                    flush=True
                )

                print("Segment length:",repr(L))
                print("Previous progress:",repr(s))
                print("Previous velocity:",repr(v))
                print("Acceleration:",repr(u))
                print("Next progress:",repr(sn))
                print("Next velocity:",repr(vn))
                print("Progress overshoot:",sn-L)
                print("Velocity overshoot:",vn-VMAX)
                print("Acceleration overshoot:",abs(u)-AMAX)

                print(
                    "Violation:",
                    {
                        "reverse":sn<s-1e-8,
                        "position":sn>L+1e-8,
                        "negative_velocity":vn< -1e-8,
                        "velocity":vn>VMAX+1e-8,
                        "acceleration":abs(u)>AMAX+1e-8
                    },
                    flush=True
                )

                raise RuntimeError(
                    "Control limit violated"
                )

            # Numerical roundoff only.

            sn = float(
                np.clip(sn,s,L)
            )

            vn = float(
                np.clip(vn,0,VMAX)
            )

            q_next = a+sn*d

            begin = time.perf_counter()

            # Dense validation of executed motion.

            count = max(
                1,
                int(np.ceil(
                    np.abs(q_next-q).max()
                    /np.deg2rad(0.1)
                ))
            )

            for t in np.linspace(
                0,1,count+1
            )[1:]:

                sample = (
                    q+t*(q_next-q)
                )

                if not validator(sample):

                    raise RuntimeError(
                        "Online collision rejected: "
                        +target_now+" "+phase
                    )

            validation_ms = (
                time.perf_counter()-begin
            )*1000

            # Advance integrated controller state.
            # This is not reference playback.

            q = q_next.copy()

            s = sn
            v = vn
            old_a = u

            q_history.append(q.copy())
            dq_history.append(v*d)
            acc_history.append(u*d)

            solve_times.append(solver_ms)

            validation_times.append(
                validation_ms
            )

            phase_history.append(
                target_now+"_"+phase
            )

            if len(solve_times)%25==0:

                print(
                    "Step:",len(solve_times),
                    "| Remaining rad:",
                    round(L-s,5),
                    "| Solver ms:",
                    round(solver_ms,2),
                    "| Validation ms:",
                    round(validation_ms,2),
                    flush=True
                )

        else:

            raise RuntimeError(
                "NMPC segment iteration limit"
            )

    report = {
        "target":target_now,
        "phase":phase,

        "start_sample":first,
        "end_sample":len(q_history)-1,

        "duration_s":
            DT*(len(q_history)-1-first),

        "status":"NMPC_PASS"
    }

    reports.append(report)

    save_result("RUNNING")

    print(
        "NMPC PHASE PASS:",
        target_now,phase,
        flush=True
    )

# ==========================================
# 5. Extraction-specific validation
# ==========================================

def extraction_validator(collision):

    previous = None

    escape = getattr(
        collision,
        "escape_pairs",
        {}
    )

    def valid(state):

        nonlocal previous

        bad,values = (
            collision.evaluate(state)
        )

        if bad:

            print(
                "Extraction blockers:",
                sorted(
                    bad.items(),
                    key=lambda x:x[1]
                )[:5]
            )

            return False

        if not g["self_valid"](state):
            return False

        if previous is not None:

            if set(previous)!=set(values):
                return False

            for key,distance in values.items():

                if key in escape:

                    floor = escape[key][
                        "minimum_clearance"
                    ]

                else:

                    floor = min(
                        previous[key],
                        MARGIN
                    )

                if distance<floor-1e-7:
                    return False

        previous = values.copy()

        return True

    return valid

# ==========================================
# 6. Continuous task state machine
# ==========================================

try:

    for row in rows:

        tid = row["target"]
        target_now = tid

        alpha = float(
            row.get("cut_alpha",1.0)
        )

        strategy = row["strategy"]

        if alpha<1.0:

            if abs(alpha-0.6)>1e-8:

                raise RuntimeError(
                    "Unsupported saved cut model"
                )

            env = g["env17"]
            builder = g["builder17"]

            for old in rows:

                if (
                    old["target"] in g["picked"]
                    and old.get("cut_alpha",1.0)>=1
                ):

                    env.remaining_stems.pop(
                        old["target"],None
                    )

        else:

            env = g["env14"]
            builder = g["builder14"]

        with np.load(
            MISSION/f"{tid}_mission.npz"
        ) as data:

            approach = data[
                "approach_q_rad"
            ]

            extraction = data[
                "extraction_q_rad"
            ]

            transport = data[
                "transport_q_rad"
            ]

        payload = builder.build(
            tid,extraction[0]
        )

        pre_db = g["add_task_geometry"](
            env.build(picked=g["picked"])
        )

        pre_collision = g["GeneralCollision"](
            pre_db,builder,g["radii"],
            g["lower"],g["upper"],
            payload=None
        )

        pre_valid = g["make_validator"](
            pre_collision,
            target=env.targets[tid],
            builder=builder
        )

        execute_path(
            approach,
            pre_valid,
            "APPROACH"
        )

        # Virtual grasp geometry gate.

        center = np.asarray(
            env.targets[tid]["center_m"]
        )

        axes = np.asarray(
            env.targets[tid]["semi_axes_m"]
        )

        position = np.asarray(
            tcp(q)
        ).reshape(3)

        gap = float(
            g["ellipsoid_signed_distance"](
                position[None,:],
                center,axes
            )[0]
        )

        axis = np.asarray(
            g["direction"](q)
        ).reshape(3)

        towards = center-position

        angle = np.degrees(
            np.arccos(
                np.clip(
                    np.dot(axis,towards)
                    /(
                        np.linalg.norm(axis)
                        *np.linalg.norm(towards)
                    ),
                    -1,1
                )
            )
        )

        print(
            "Virtual grasp gate:",
            tid,
            "| Gap mm:",round(gap*1000,3),
            "| Angle deg:",round(angle,3)
        )

        if not (
            0<=gap<=0.005
            and angle<=5.0
            and np.max(
                np.abs(dq_history[-1])
            )<=0.01
        ):

            raise RuntimeError(
                "Virtual grasp gate rejected"
            )

        events.append({
            "target":tid,
            "event":"VIRTUAL_GRASP",
            "sample":len(q_history)-1,
            "gap_mm":gap*1000
        })

        post_db = g["add_task_geometry"](
            env.build(
                picked=g["picked"]+[tid],
                active_cut=tid
            )
        )

        if strategy=="RIGID":

            collision = g["GeneralCollision"](
                post_db,builder,g["radii"],
                g["lower"],g["upper"],
                payload=payload
            )

        else:

            collision = g["SemanticCollisionV15"](
                post_db,builder,g["radii"],
                g["lower"],g["upper"],
                payload=payload,
                initial_q=q.copy(),
                strategy=strategy
            )

        execute_path(
            extraction,
            extraction_validator(collision),
            "EXTRACTION"
        )

        bad,cut = collision.evaluate(q)

        if bad or any(
            x<MARGIN-1e-7
            for x in cut.values()
        ):

            raise RuntimeError(
                "Extraction final clearance failed"
            )

        transport_db = g["add_task_geometry"](
            env.build(
                picked=g["picked"]+[tid]
            )
        )

        transport_db = (
            g["preserve_refined_geometry"](
                post_db,transport_db
            )
        )

        collision = g["GeneralCollision"](
            transport_db,builder,g["radii"],
            g["lower"],g["upper"],
            payload=payload
        )

        execute_path(
            transport,
            g["make_validator"](collision),
            "TRANSPORT"
        )

        # Virtual release validation.
        # No claim of physical falling dynamics.

        release = g["release_payload"](
            payload,builder,q,transport_db
        )

        if release is None:

            raise RuntimeError(
                "Virtual release rejected"
            )

        drop,objects = release

        events.append({
            "target":tid,
            "event":"VIRTUAL_RELEASE",
            "sample":len(q_history)-1,
            "drop_m":float(drop)
        })

        g["picked"].append(tid)
        g["placed"].extend(objects)

        save_result("RUNNING")

        print(
            "TARGET NMPC PASS:",tid,
            flush=True
        )

    target_now = "MISSION"

    db = g["add_task_geometry"](
        g["env17"].build(
            picked=g["picked"]
        )
    )

    collision = g["GeneralCollision"](
        db,g["builder17"],g["radii"],
        g["lower"],g["upper"],
        payload=None
    )

    with np.load(
        MISSION/"return_home.npz"
    ) as data:

        home_path = data["q_rad"]

    execute_path(
        home_path,
        g["make_validator"](collision),
        "RETURN_HOME"
    )

    result = save_result(
        "NMPC_KINEMATIC_MISSION_PASS"
    )

    print("\n===== NMPC MISSION RESULT =====")

    for key,value in result.items():

        if key not in ["phases","events"]:
            print(key,":",value)

    print("Output:",OUT)

except BaseException as error:

    save_result("STOPPED")

    print(
        "\nNMPC STOPPED:",
        target_now,phase_now,
        str(error),
        flush=True
    )

    raise

finally:

    g["p"].disconnect()
