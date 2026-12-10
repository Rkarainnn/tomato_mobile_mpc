from pathlib import Path

source = Path(
    "harvest_extraction_T1_v4.py"
).read_text()

source = source.replace(
    'OUT = R/"harvest_extraction_v4/T1"',
    'OUT = R/"harvest_extraction_v5/T1"'
)

start = source.index(
    "    # Search the reverse path"
)

end = source.index(
    "    result = {",start
)

replacement = '''
    # =================================================
    # ADAPTIVE PAYLOAD EXTRACTION
    # =================================================

    from scipy.optimize import linprog

    MAX_STEPS = 160
    DIFF = 0.0001
    TOL = 1e-6

    path = [q_pick.copy()]

    first_failure = list(bad)[:10]

    status = (
        "START_BLOCKED"
        if bad else "NOT_EXTRACTED"
    )

    rng = np.random.default_rng(42)

    interface_items = [
        item for item in items
        if item["category"]=="cut_interface"
    ]

    def cut_values(q):

        values = {}

        for name,a,b,r in get_parts(q):

            if name.startswith("robot_"):
                continue

            for item in interface_items:

                key = name+":"+item["id"]

                values[key] = distance(
                    a,b,r,item
                )

        return values

    keys = sorted(initial_cut)

    def cut_vector(q):

        values = cut_values(q)

        return np.asarray([
            values[k] for k in keys
        ])

    def cut_jacobian(q):

        jac = np.zeros(
            (len(keys),len(q))
        )

        for j in range(len(q)):

            dq = np.zeros(len(q))
            dq[j] = DIFF

            jac[:,j] = (
                cut_vector(q+dq)
                -cut_vector(q-dq)
            )/(2*DIFF)

        return jac

    def deficit(d):

        return np.maximum(
            MARGIN-d,0
        )

    def score(d):

        e = deficit(d)

        return float(
            np.sum(e**2)
        )

    def candidate_directions(q,d,jac):

        candidates = []

        active = d < MARGIN-TOL

        # Maximize minimum predicted
        # separation progress.

        A = []
        B = []

        for i in range(len(d)):

            row = np.zeros(len(q)+1)

            row[:-1] = -jac[i]

            if active[i]:

                row[-1] = 1.0
                bound = 0.0

            else:

                bound = d[i]-MARGIN

            A.append(row)
            B.append(bound)

        bounds = [
            (
                max(-STEP,lower[j]-q[j]),
                min(STEP,upper[j]-q[j])
            )
            for j in range(len(q))
        ]

        bounds.append((0,None))

        cost = np.zeros(len(q)+1)
        cost[-1] = -1

        sol = linprog(
            cost,
            A_ub=np.asarray(A),
            b_ub=np.asarray(B),
            bounds=bounds,
            method="highs"
        )

        if sol.success:

            candidates.append(
                sol.x[:-1]
            )

        # Gradient of total squared
        # clearance deficit.

        gradient = jac.T@deficit(d)

        if np.linalg.norm(gradient)>1e-12:

            candidates.append(gradient)

        # Direction toward the original home.

        candidates.append(
            np.asarray(m.HOME)-q
        )

        # Individual joint alternatives.

        for j in range(len(q)):

            v = np.zeros(len(q))
            v[j] = 1.0

            candidates.extend([v,-v])

        # Additional local alternatives.

        for _ in range(32):

            candidates.append(
                rng.normal(size=len(q))
            )

        return candidates

    history = []

    if not bad:

        q = q_pick.copy()

        for iteration in range(MAX_STEPS):

            d = cut_vector(q)

            if np.all(d>=MARGIN-TOL):

                status = "EXTRACTION_CANDIDATE"
                break

            jac = cut_jacobian(q)

            required = np.minimum(
                d,MARGIN
            )

            old_score = score(d)

            feasible_candidates = []

            for v in candidate_directions(
                q,d,jac
            ):

                norm = np.max(np.abs(v))

                if norm<1e-12:
                    continue

                v = v/norm

                for scale in [
                    1.0,0.5,0.25,0.1
                ]:

                    delta = STEP*scale*v

                    trial = q+delta

                    if (
                        np.any(trial<lower)
                        or np.any(trial>upper)
                    ):
                        continue

                    trial_d = cut_vector(
                        trial
                    )

                    if np.any(
                        trial_d<required-TOL
                    ):
                        continue

                    value = score(trial_d)

                    if value>=old_score-1e-12:
                        continue

                    feasible_candidates.append((
                        value,
                        trial,
                        trial_d
                    ))

            feasible_candidates.sort(
                key=lambda x:x[0]
            )

            accepted = None

            for value,trial,trial_d in (
                feasible_candidates
            ):

                # Validate both midpoint
                # and endpoint.

                mid = (q+trial)/2

                mid_bad,mid_cut = evaluate(mid)

                if mid_bad:

                    first_failure = list(mid_bad)[:10]
                    continue

                mid_d = np.asarray([
                    mid_cut[k] for k in keys
                ])

                if np.any(
                    mid_d<required-TOL
                ):
                    continue

                trial_bad,trial_cut = evaluate(
                    trial
                )

                if trial_bad:

                    first_failure = list(trial_bad)[:10]
                    continue

                final_d = np.asarray([
                    trial_cut[k] for k in keys
                ])

                if np.any(
                    final_d
                    <np.minimum(mid_d,MARGIN)-TOL
                ):
                    continue

                accepted = (
                    trial,final_d
                )

                break

            if accepted is None:

                status = "LOCAL_SEARCH_BLOCKED"
                break

            q,d = accepted

            path.append(q.copy())

            history.append({
                "step":iteration+1,
                "minimum_clearance_mm":
                    float(d.min()*1000),
                "remaining_deficit_mm":
                    float(deficit(d).sum()*1000),
                "active_interface_pairs":
                    int((d<MARGIN-TOL).sum())
            })

            print(
                "Step",iteration+1,
                "| Min:",round(d.min()*1000,3),
                "mm",
                "| Active:",
                int((d<MARGIN-TOL).sum()),
                "| Deficit:",
                round(deficit(d).sum()*1000,3),
                "mm",
                flush=True
            )

            if np.all(d>=MARGIN-TOL):

                status = "EXTRACTION_CANDIDATE"
                break

    if status=="NOT_EXTRACTED":

        status = "MAX_STEPS_REACHED"

    if status=="EXTRACTION_CANDIDATE":

        first_failure = []

    np.savez_compressed(
        OUT/"accepted_path.npz",
        q_rad=np.asarray(path)
    )

    (OUT/"extraction_history.json").write_text(
        json.dumps(history,indent=2)
    )

    final_cut = cut_vector(path[-1])

    print("\\\\n===== ADAPTIVE EXTRACTION =====")

    print("Status:",status)

    print("Accepted samples:",len(path))

    print(
        "Final minimum clearance:",
        round(final_cut.min()*1000,3),"mm"
    )

    print(
        "Remaining active pairs:",
        int((final_cut<MARGIN-TOL).sum())
    )

'''

source = (
    source[:start]
    +replacement
    +source[end:]
)

anchor = '"nmpc_executed":False,'

assert anchor in source

source = source.replace(
    anchor,
    '''
        "final_minimum_clearance_mm":
            float(final_cut.min()*1000),
        "remaining_interface_pairs":
            int((final_cut<MARGIN-TOL).sum()),
        "nmpc_executed":False,
    ''',
    1
)

filename = Path(
    "harvest_extraction_T1_v5.py"
)

filename.write_text(source)

print("Generated:",filename)
