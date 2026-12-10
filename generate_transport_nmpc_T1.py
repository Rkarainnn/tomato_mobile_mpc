from pathlib import Path

source = Path(
    "harvest_transport_T1.py"
).read_text()

source = source.replace(
    'OUT = R/"harvest_transport_rrt/T1"',
    'OUT = R/"harvest_transport_nmpc/T1"'
)

start = source.index(
    "    start_bad = transport_violations("
)

prefix = source[:start]

# Reuse the symbolic collision functions
# from the successful extraction NMPC.

old_nmpc = Path(
    "harvest_extraction_nmpc_T1_v4.py"
).read_text()

a = old_nmpc.index(
    "    def symbolic_parts(q):"
)

b = old_nmpc.index(
    "    # Select nearby obstacle pairs.",
    a
)

symbolic_code = old_nmpc[a:b]

body = r'''
    # =============================================
    # TRANSPORT SHORTCUT AND NMPC
    # =============================================

    DT = 0.1
    N = 5

    VMAX = np.minimum(
        np.abs(np.asarray(vel)).reshape(6),
        0.35
    )

    AMAX = 0.70

    SUBSTEPS = 4

    TOL = 1e-6

    import casadi as ca

    def joint_length(path):

        return float(
            np.linalg.norm(
                np.diff(path,axis=0),
                axis=1
            ).sum()
        )

    def tcp_length(path):

        xyz = np.asarray([
            np.asarray(tcp(q)).reshape(3)
            for q in path
        ])

        return float(
            np.linalg.norm(
                np.diff(xyz,axis=0),
                axis=1
            ).sum()
        )

    raw_dir = R/"harvest_transport_rrt/T1"

    raw_result = json.loads(
        (raw_dir/"summary.json").read_text()
    )

    assert (
        raw_result["status"]
        == "TRANSPORT_PATH_SUCCESS"
    )

    with np.load(
        raw_dir/"path.npz"
    ) as data:

        raw = data["q_rad"].copy()

    assert np.allclose(raw[0],q_start)
    assert np.allclose(raw[-1],q_goal)

    assert state_valid(raw[0])
    assert state_valid(raw[-1])

    # =============================================
    # 1. SHORTCUT PATH SMOOTHING
    # =============================================

    print("\n===== TRANSPORT SHORTCUT =====")

    smooth = [raw[0].copy()]

    i = 0

    while i<len(raw)-1:

        selected = None

        for j in range(
            len(raw)-1,i,-1
        ):

            if edge_valid(
                raw[i],raw[j],FINAL_STEP
            ):

                selected = j
                break

        if selected is None:

            raise RuntimeError(
                "Original path validation failed"
            )

        smooth.append(
            raw[selected].copy()
        )

        i = selected

    smooth = np.asarray(smooth)

    for i in range(1,len(smooth)):

        assert edge_valid(
            smooth[i-1],
            smooth[i],
            FINAL_STEP
        )

    raw_length = joint_length(raw)
    smooth_length = joint_length(smooth)

    print("Raw waypoints:",len(raw))
    print("Smooth waypoints:",len(smooth))

    print(
        "Raw joint length:",
        round(raw_length,6),"rad"
    )

    print(
        "Smooth joint length:",
        round(smooth_length,6),"rad"
    )

    print(
        "Reduction:",
        round(
            100*(1-smooth_length/raw_length),2
        ),"%"
    )

    np.savez_compressed(
        OUT/"smoothed_path.npz",
        q_rad=smooth
    )

    # =============================================
    # 2. QUINTIC TIME PARAMETERIZATION
    # =============================================

    def quintic(x):

        x = np.clip(x,0,1)

        return (
            10*x**3
            -15*x**4
            +6*x**5
        )

    durations = []

    qref = [smooth[0].copy()]

    for i in range(1,len(smooth)):

        delta = smooth[i]-smooth[i-1]

        T = max(
            DT,
            float(
                np.max(
                    1.875*np.abs(delta)/VMAX
                )
            ),
            float(
                np.sqrt(
                    5.773503
                    *np.max(np.abs(delta))
                    /AMAX
                )
            )
        )

        T = np.ceil(T/DT)*DT

        durations.append(float(T))

        steps = int(round(T/DT))

        for k in range(1,steps+1):

            s = quintic(k/steps)

            qref.append(
                smooth[i-1]+s*delta
            )

    qref = np.asarray(qref)

    np.savez_compressed(
        OUT/"nominal_reference.npz",
        q_rad=qref,
        time_s=np.arange(len(qref))*DT
    )

    print("\n===== TIME PARAMETERIZATION =====")

    print("Reference samples:",len(qref))

    print(
        "Nominal duration:",
        round(sum(durations),3),"s"
    )

    # =============================================
    # 3. LOCAL OBSTACLE PAIR SELECTION
    # =============================================

    def select_segment_pairs(qa,qb):

        pairs = set()

        for s in np.linspace(0,1,17):

            q = qa+s*(qb-qa)

            parts = get_parts(q)

            for j,(name,a,b,r) in enumerate(parts):

                lo = np.minimum(a,b)-r
                hi = np.maximum(a,b)+r

                broad = np.linalg.norm(
                    np.maximum(
                        np.maximum(
                            LO-hi,lo-HI
                        ),0
                    ),
                    axis=1
                )

                for k in np.flatnonzero(
                    broad<0.040
                ):

                    pairs.add((j,int(k)))

        return sorted(pairs)

    # =============================================
    # 4. REUSABLE SEGMENT NMPC
    # =============================================

    def build_segment_solver(
        qa,qb,pairs,segment
    ):

        delta = qb-qa

        moving = np.abs(delta)>1e-10

        assert moving.any()

        vmax = float(np.min(
            VMAX[moving]
            /np.abs(delta[moving])
        ))

        amax = float(np.min(
            AMAX/np.abs(delta[moving])
        ))

        # Nonlinear collision function
        # parameterized by path progress.

        z = ca.MX.sym("z")

        qsym = (
            ca.DM(qa)+ca.DM(delta)*z
        )

        parts = symbolic_parts(qsym)

        expressions = []

        for j,k in pairs:

            name,a,b,r = parts[j]

            expressions.append(
                symbolic_distance(
                    a,b,r,items[k]
                )
            )

        D = None

        if expressions:

            D = ca.Function(
                "transport_distance_"+str(segment),
                [z],
                [ca.vertcat(*expressions)]
            )

        opti = ca.Opti()

        S0 = opti.parameter()
        V0 = opti.parameter()

        REF = opti.parameter(N)

        V = opti.variable(N)

        opti.subject_to(
            opti.bounded(0,V,vmax)
        )

        S = [S0]

        cost = 0

        for k in range(N):

            old_v = (
                V0 if k==0
                else V[k-1]
            )

            opti.subject_to(
                opti.bounded(
                    -amax*DT,
                    V[k]-old_v,
                    amax*DT
                )
            )

            s_next = S[-1]+DT*V[k]

            opti.subject_to(
                opti.bounded(0,s_next,1)
            )

            for f in np.linspace(
                0,1,SUBSTEPS+1
            )[1:]:

                zs = (
                    S[-1]
                    +float(f)*(s_next-S[-1])
                )

                if D is not None:

                    opti.subject_to(
                        D(zs)>=MARGIN-1e-7
                    )

            u = ca.DM(delta)*V[k]

            du = (
                ca.DM(delta)
                *(V[k]-old_v)
            )

            cost += (
                40*(s_next-REF[k])**2
                +0.05*ca.sumsqr(u)
                +0.5*ca.sumsqr(du)
            )

            S.append(s_next)

        # Keep a stopping option within the horizon.

        opti.subject_to(V[N-1]==0)

        cost += (
            100*(S[-1]-REF[N-1])**2
            -0.1*S[-1]
        )

        opti.minimize(cost)

        opti.solver(
            "ipopt",
            {"print_time":False},
            {
                "print_level":0,
                "max_iter":100,
                "tol":1e-7,
                "acceptable_tol":1e-5,
                "acceptable_constr_viol_tol":1e-7,
                "hessian_approximation":
                    "limited-memory"
            }
        )

        return (
            opti,S0,V0,REF,V,
            vmax,amax
        )

    # =============================================
    # 5. CLOSED-LOOP TRANSPORT SIMULATION
    # =============================================

    q = q_start.copy()

    previous_u = np.zeros(6)

    trajectory = [q.copy()]
    controls = []

    history = []
    build_times = []

    status = "TRANSPORT_NMPC_SUCCESS"

    failure = None

    completed_segments = 0

    print("\n===== TRANSPORT NMPC =====")

    for i in range(1,len(smooth)):

        qa = q.copy()
        qb = smooth[i].copy()

        delta = qb-qa

        pairs = select_segment_pairs(qa,qb)

        t0 = time.perf_counter()

        solver = build_segment_solver(
            qa,qb,pairs,i
        )

        build_ms = (
            time.perf_counter()-t0
        )*1000

        build_times.append(build_ms)

        (
            opti,S0,V0,REF,V,
            vmax,amax
        ) = solver

        print(
            "\nSegment",i,
            "/",len(smooth)-1,
            "| Pairs:",len(pairs),
            "| Build:",round(build_ms,1),"ms",
            flush=True
        )

        s = 0.0
        v = 0.0

        guess = np.zeros(N)

        T = durations[i-1]

        segment_success = False

        max_steps = (
            int(np.ceil(T/DT))*4+100
        )

        for k in range(max_steps):

            refs = quintic(
                (k+np.arange(1,N+1))
                *DT/T
            )

            opti.set_value(S0,s)
            opti.set_value(V0,v)
            opti.set_value(REF,refs)

            opti.set_initial(V,guess)

            t0 = time.perf_counter()

            try:

                sol = opti.solve()

                plan = np.asarray(
                    sol.value(V)
                ).reshape(N)

            except RuntimeError as exc:

                status = "SOLVER_FAILED"
                failure = str(exc)[-1000:]

                break

            solve_ms = (
                time.perf_counter()-t0
            )*1000

            v_next = float(plan[0])

            s_next = s+DT*v_next

            u = delta*v_next

            q_next = q+DT*u

            accel = (
                u-previous_u
            )/DT

            if (
                not np.isfinite(u).all()
                or v_next < -1e-8
                or s_next > 1+1e-8
                or np.any(
                    np.abs(u)>VMAX+1e-7
                )
                or np.any(
                    np.abs(accel)>AMAX+1e-6
                )
            ):

                status = "CONTROL_LIMIT_FAILED"
                break

            # Independent full collision check.
            # Includes payload, robot and basket.

            t0 = time.perf_counter()

            valid = edge_valid(
                q,q_next,FINAL_STEP
            )

            validation_ms = (
                time.perf_counter()-t0
            )*1000

            if not valid:

                status = "VALIDATION_FAILED"

                failure = {
                    "segment":i,
                    "step":k+1
                }

                break

            q = q_next
            s = s_next
            v = v_next

            previous_u = u.copy()

            trajectory.append(q.copy())
            controls.append(u.copy())

            history.append({
                "step":len(controls),
                "segment":i,
                "progress":float(s),
                "solver_ms":solve_ms,
                "validation_ms":validation_ms,
                "selected_pairs":len(pairs),
                "max_velocity_rad_s":
                    float(np.max(np.abs(u))),
                "max_acceleration_rad_s2":
                    float(np.max(np.abs(accel)))
            })

            guess = np.r_[plan[1:],0]

            if (
                len(controls)%10==0
                or s>=1-1e-7
            ):

                print(
                    "Step:",len(controls),
                    "| Progress:",
                    round(100*s,3),"%",
                    "| Solver:",
                    round(solve_ms,1),"ms",
                    flush=True
                )

            if (
                s>=1-1e-7
                and np.max(
                    np.abs(q-qb)
                )<1e-7
            ):

                # Verified stationary hold between
                # segments; no resetting joint state.

                hold = np.zeros(6)

                if np.any(
                    np.abs(previous_u)/DT
                    >AMAX+1e-6
                ):

                    status = "STOP_LIMIT_FAILED"
                    break

                if not state_valid(q):

                    status = "FINAL_HOLD_FAILED"
                    break

                controls.append(hold)

                trajectory.append(q.copy())

                previous_u = hold

                segment_success = True

                completed_segments += 1

                print(
                    "Segment",i,"COMPLETE"
                )

                break

        if not segment_success:

            if status=="TRANSPORT_NMPC_SUCCESS":

                status = "MAX_STEPS_REACHED"

            break

    # =============================================
    # 6. FINAL VALIDATION AND RESULTS
    # =============================================

    trajectory = np.asarray(trajectory)

    controls = np.asarray(
        controls
    ).reshape(-1,6)

    goal_joint_error = float(
        np.max(np.abs(q-q_goal))
    )

    goal_tcp_error = float(
        np.linalg.norm(
            np.asarray(tcp(q)).reshape(3)
            -np.asarray(tcp(q_goal)).reshape(3)
        )
    )

    final_bad = transport_violations(q)

    final_velocity = float(
        np.max(np.abs(previous_u))
    )

    if status=="TRANSPORT_NMPC_SUCCESS":

        if (
            completed_segments!=len(smooth)-1
            or goal_joint_error>1e-6
            or final_bad
            or final_velocity>0.01
        ):

            status = "FINAL_GOAL_FAILED"

    np.savez_compressed(
        OUT/"trajectory.npz",
        q_rad=trajectory,
        u_rad_s=controls,
        time_s=np.arange(
            len(trajectory)
        )*DT
    )

    result = {
        "target":"T1",
        "status":status,
        "raw_waypoints":len(raw),
        "smooth_waypoints":len(smooth),
        "raw_joint_length_rad":raw_length,
        "smooth_joint_length_rad":smooth_length,
        "executed_joint_length_rad":
            joint_length(trajectory),
        "executed_tcp_length_m":
            tcp_length(trajectory),
        "nominal_duration_s":
            float(sum(durations)),
        "simulation_time_s":
            len(controls)*DT,
        "optimized_motion_steps":len(history),
        "completed_segments":
            completed_segments,
        "total_segments":len(smooth)-1,
        "goal_joint_error_rad":
            goal_joint_error,
        "goal_tcp_error_mm":
            goal_tcp_error*1000,
        "final_velocity_rad_s":
            final_velocity,
        "final_violations":len(final_bad),
        "mean_solver_ms":float(np.mean([
            h["solver_ms"] for h in history
        ])) if history else None,
        "mean_validation_ms":float(np.mean([
            h["validation_ms"] for h in history
        ])) if history else None,
        "mean_segment_build_ms":
            float(np.mean(build_times))
            if build_times else None,
        "nmpc_executed":bool(history),
        "path_constrained":True,
        "physical_contact_validated":False,
        "fruit_released":False,
        "failure":failure
    }

    (OUT/"summary.json").write_text(
        json.dumps(result,indent=2)
    )

    (OUT/"history.json").write_text(
        json.dumps(history,indent=2)
    )

    print("\n===== TRANSPORT NMPC RESULT =====")

    print(json.dumps(result,indent=2))

finally:
    p.disconnect()
'''

filename = Path(
    "harvest_transport_nmpc_T1.py"
)

filename.write_text(
    prefix+symbolic_code+body
)

print("Generated:",filename)
