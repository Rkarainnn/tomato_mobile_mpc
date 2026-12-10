from pathlib import Path

source = Path(
    "harvest_extraction_T1_v4.py"
).read_text()

source = source.replace(
    'OUT = R/"harvest_extraction_v4/T1"',
    'OUT = R/"harvest_extraction_nmpc/T1"'
)

start = source.index(
    "    # Search the reverse path"
)

end = source.index(
    "finally:\n    p.disconnect()",start
)

replacement = '''
    # ================================================
    # PAYLOAD EXTRACTION NMPC
    # ================================================

    import time

    DT = 0.1
    N = 3
    MAX_STEPS = 80

    VMAX = np.minimum(
        np.abs(np.asarray(vel)),0.35
    )

    WQ = 100.0
    WU = 0.05
    WDU = 0.5
    WE = 100.0

    with np.load(
        R/"harvest_extraction_v5/T1/accepted_path.npz"
    ) as data:

        reference = data["q_rad"].copy()

    assert len(reference)>1

    assert np.max(
        np.abs(reference[0]-q_pick)
    )<1e-7

    if bad:
        raise RuntimeError(
            "Initial non-interface state blocked"
        )

    def symbolic_parts(q):

        A,B = fk(q)

        parts = [
            (
                f"robot_{i}",
                A[:,i],
                B[:,i],
                float(radii[i])
            )
            for i in range(9)
        ]

        pos = fp(q)
        rot = fr(q)

        for part in compact["parts"]:

            a = pos+rot@ca.DM(
                part["a_local_m"]
            )

            b = pos+rot@ca.DM(
                part["b_local_m"]
            )

            parts.append((
                part["name"],
                a,b,
                float(part["radius_m"])
            ))

        return parts

    def symbolic_distance(a,b,r,item):

        v = np.asarray(
            item["parameters"]
        ).reshape(-1)

        t = ca.DM(
            np.linspace(0,1,33)
            .reshape(1,33)
        )

        samples = (
            ca.repmat(a,1,33)
            +(b-a)@t
        )

        if item["kind"]=="box":

            center = ca.DM(v[:3])
            half = ca.DM(v[3:6])

            delta = ca.fmax(
                ca.fabs(
                    samples-ca.repmat(center,1,33)
                )-ca.repmat(half,1,33),
                0
            )

            dist = ca.sqrt(
                ca.sum1(delta**2)+1e-12
            )-1e-6

        elif item["kind"]=="tomato":

            center = ca.DM(v[:3])

            delta = (
                samples-ca.repmat(center,1,33)
            )

            dist = ca.sqrt(
                ca.sum1(delta**2)+1e-12
            )-1e-6-v[3]

        elif item["kind"]=="rigid":

            oa = ca.DM(v[:3])
            ob = ca.DM(v[3:6])

            ab = ob-oa

            relative = (
                samples-ca.repmat(oa,1,33)
            )

            t2 = ca.fmin(
                ca.fmax(
                    ab.T@relative
                    /(ca.dot(ab,ab)+1e-12),
                    0
                ),1
            )

            delta = relative-ab@t2

            dist = ca.sqrt(
                ca.sum1(delta**2)+1e-12
            )-1e-6-v[6]

        else:
            raise ValueError(item["kind"])

        length = ca.sqrt(
            ca.sumsqr(b-a)+1e-12
        )

        return (
            ca.mmin(dist)-r-length/64
        )

    # Select nearby obstacle pairs.
    # Mandatory interface pairs always included.

    def select_pairs(states):

        pairs = set()

        for q in states:

            for j,(name,a,b,r) in enumerate(
                get_parts(q)
            ):

                lo = np.minimum(a,b)-r
                hi = np.maximum(a,b)+r

                broad = np.linalg.norm(
                    np.maximum(
                        np.maximum(
                            LO-hi,lo-HI
                        ),0
                    ),axis=1
                )

                for i in np.flatnonzero(
                    broad<0.050
                ):

                    pairs.add((j,int(i)))

                if j>=9:

                    for i,item in enumerate(items):

                        if (
                            item["category"]
                            =="cut_interface"
                        ):

                            pairs.add((j,i))

        return sorted(pairs)

    def build_solver(q0,previous_u,refs,pairs):

        opti = ca.Opti()

        U = opti.variable(6,N)

        Q = [ca.DM(q0)]

        objective = 0

        for k in range(N):

            uk = U[:,k]

            q_next = Q[-1]+DT*uk

            opti.subject_to(
                opti.bounded(
                    -ca.DM(VMAX),
                    uk,
                    ca.DM(VMAX)
                )
            )

            opti.subject_to(
                opti.bounded(
                    ca.DM(lower),
                    q_next,
                    ca.DM(upper)
                )
            )

            q_mid = (
                Q[-1]+q_next
            )/2

            parts0 = symbolic_parts(Q[-1])
            partsm = symbolic_parts(q_mid)
            parts1 = symbolic_parts(q_next)

            for j,i in pairs:

                item = items[i]

                name,a,b,r = parts0[j]

                d0 = symbolic_distance(
                    a,b,r,item
                )

                _,a,b,r = partsm[j]

                dm = symbolic_distance(
                    a,b,r,item
                )

                _,a,b,r = parts1[j]

                d1 = symbolic_distance(
                    a,b,r,item
                )

                interface = (
                    j>=9
                    and item["category"]
                    =="cut_interface"
                )

                if interface:

                    opti.subject_to(
                        dm>=ca.fmin(
                            d0,MARGIN
                        )-1e-7
                    )

                    opti.subject_to(
                        d1>=ca.fmin(
                            dm,MARGIN
                        )-1e-7
                    )

                    objective += (
                        WE*ca.fmax(
                            MARGIN-d1,0
                        )**2
                    )

                else:

                    opti.subject_to(dm>=MARGIN)
                    opti.subject_to(d1>=MARGIN)

            old_u = (
                ca.DM(previous_u)
                if k==0 else U[:,k-1]
            )

            objective += (
                WQ*ca.sumsqr(
                    q_next-ca.DM(refs[k])
                )
                +WU*ca.sumsqr(uk)
                +WDU*ca.sumsqr(uk-old_u)
            )

            Q.append(q_next)

        objective += 200*ca.sumsqr(
            Q[-1]-ca.DM(refs[-1])
        )

        opti.minimize(objective)

        guess = np.diff(
            np.vstack([q0,refs]),
            axis=0
        ).T/DT

        guess = np.clip(
            guess,
            -VMAX[:,None],
            VMAX[:,None]
        )

        opti.set_initial(U,guess)

        opti.solver(
            "ipopt",
            {"print_time":False},
            {
                "print_level":0,
                "max_iter":100,
                "max_cpu_time":10.0,
                "tol":1e-6,
                "acceptable_tol":1e-4,
                "hessian_approximation":
                    "limited-memory"
            }
        )

        sol = opti.solve()

        return np.asarray(
            sol.value(U)
        ).reshape(6,N)

    def validate_step(q,u,old_cut):

        q_next = q+DT*u

        if np.any(
            np.abs(u)>VMAX+1e-7
        ):
            return False,None,"velocity"

        n = max(
            2,
            int(np.ceil(
                np.max(
                    np.abs(q_next-q)
                )/np.deg2rad(0.25)
            ))
        )

        previous = old_cut.copy()

        for t in np.linspace(0,1,n+1)[1:]:

            trial = q+t*(q_next-q)

            violations,cut = evaluate(trial)

            if violations:

                return (
                    False,None,
                    list(violations)[:5]
                )

            for key,d in cut.items():

                required = min(
                    previous[key],MARGIN
                )

                if d<required-1e-6:

                    return (
                        False,None,key
                    )

            previous = cut

        return True,previous,None

    q = q_pick.copy()

    previous_u = np.zeros(6)
    current_cut = initial_cut.copy()

    trajectory = [q.copy()]
    controls = []
    history = []

    status = "MAX_STEPS_REACHED"

    cursor = 1

    print("\\\\n===== EXTRACTION NMPC =====")

    for step in range(MAX_STEPS):

        refs = np.asarray([
            reference[
                min(cursor+k,len(reference)-1)
            ]
            for k in range(N)
        ])

        pairs = select_pairs(
            np.vstack([q,refs])
        )

        start_time = time.perf_counter()

        try:

            solution = build_solver(
                q,previous_u,refs,pairs
            )

        except RuntimeError as exc:

            status = "SOLVER_FAILED"

            print(str(exc)[-500:])

            break

        solver_ms = (
            time.perf_counter()-start_time
        )*1000

        u = solution[:,0]

        valid,new_cut,reason = validate_step(
            q,u,current_cut
        )

        if not valid:

            status = "VALIDATION_FAILED"

            print("Rejected:",reason)

            break

        q = q+DT*u

        current_cut = new_cut
        previous_u = u.copy()

        trajectory.append(q.copy())
        controls.append(u.copy())

        minimum = min(
            current_cut.values()
        )

        active = sum(
            d<MARGIN-1e-6
            for d in current_cut.values()
        )

        error = np.max(
            np.abs(q-reference[cursor])
        )

        history.append({
            "step":step+1,
            "minimum_clearance_mm":
                float(minimum*1000),
            "active_pairs":int(active),
            "solver_ms":solver_ms,
            "selected_pairs":len(pairs)
        })

        print(
            "Step",step+1,
            "| Min:",round(minimum*1000,3),
            "mm | Active:",active,
            "| Solver:",round(solver_ms,1),
            "ms",
            flush=True
        )

        if error<np.deg2rad(0.1):

            cursor = min(
                cursor+1,
                len(reference)-1
            )

        if (
            active==0
            and np.max(
                np.abs(q-reference[-1])
            )<np.deg2rad(0.1)
            and np.max(np.abs(u))<0.01
        ):

            status = "EXTRACTION_NMPC_SUCCESS"

            break

    np.savez_compressed(
        OUT/"trajectory.npz",
        q_rad=np.asarray(trajectory),
        u_rad_s=np.asarray(controls),
        time_s=np.arange(
            len(trajectory)
        )*DT
    )

    result = {
        "target":"T1",
        "status":status,
        "steps":len(controls),
        "simulation_time_s":
            len(controls)*DT,
        "final_minimum_clearance_mm":
            float(min(current_cut.values())*1000),
        "remaining_interface_pairs":
            int(sum(
                d<MARGIN-1e-6
                for d in current_cut.values()
            )),
        "mean_solver_ms":
            float(np.mean([
                h["solver_ms"]
                for h in history
            ])) if history else None,
        "nmpc_executed":len(controls)>0,
        "physical_contact_validated":False,
        "history":history
    }

    (OUT/"summary.json").write_text(
        json.dumps(result,indent=2)
    )

    print("\\\\n===== EXTRACTION NMPC RESULT =====")

    print(json.dumps({
        k:v for k,v in result.items()
        if k!="history"
    },indent=2))

'''

source = (
    source[:start]
    +replacement
    +source[end:]
)

Path(
    "harvest_extraction_nmpc_T1.py"
).write_text(source)

print("Generated harvest_extraction_nmpc_T1.py")
