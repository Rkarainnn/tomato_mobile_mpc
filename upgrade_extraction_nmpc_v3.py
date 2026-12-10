from pathlib import Path

source = Path(
    "harvest_extraction_nmpc_T1_v2.py"
).read_text()

source = source.replace(
    'OUT = R/"harvest_extraction_nmpc_v2/T1"',
    'OUT = R/"harvest_extraction_nmpc_v3/T1"'
)

source = source.replace(
    "SOLVER_SUBSTEPS = 4",
    "SOLVER_SUBSTEPS = 8"
)

source = source.replace(
    "VALIDATION_SUBSTEPS = 8",
    "VALIDATION_SUBSTEPS = 16"
)

source = source.replace(
    "MAX_STEPS = 80",
    "MAX_STEPS = 120"
)

# Replace independent joint controls
# with scalar path progress variables.

old = "        U = opti.variable(6,N)"

assert old in source

new = '''
        goal = np.asarray(refs[0])

        delta = goal-np.asarray(q0)

        assert np.max(np.abs(delta))>1e-10

        alpha = opti.variable(N)

        opti.subject_to(
            opti.bounded(0,alpha,1)
        )

        # Complete this local segment
        # within the prediction horizon.

        opti.subject_to(
            ca.sum1(alpha)==1
        )

        finish_segment = (
            np.max(np.abs(delta))
            <=np.deg2rad(0.05)
        )

        if finish_segment:

            opti.subject_to(
                alpha[0]==1
            )

        else:

            opti.subject_to(
                alpha[0]>=0.25
            )

        U = (
            ca.DM(delta)
            @ ca.reshape(alpha,1,N)
        )/DT
'''

source = source.replace(old,new,1)

# Initialize scalar progress variables.

start = source.index(
    "        guess = np.diff("
)

end = source.index(
    "        opti.solver(",start
)

source = (
    source[:start]
    +'''
        guess = np.full(N,1.0/N)

        if finish_segment:

            guess[:] = 0
            guess[0] = 1

        opti.set_initial(
            alpha,guess
        )

'''
    +source[end:]
)

# Improve validation failure diagnostics.

old = '''
                if d<required-1e-6:

                    return (
                        False,None,key
                    )
'''

new = '''
                if d<required-1e-6:

                    return (
                        False,None,{
                            "pair":key,
                            "fraction":float(t),
                            "distance_mm":float(d*1000),
                            "required_mm":float(required*1000),
                            "deficit_mm":
                                float((required-d)*1000)
                        }
                    )
'''

assert old in source

source = source.replace(old,new,1)

# Replace the original execution loop.

start = source.index(
    "    q = q_pick.copy()",
    source.index("    def validate_step(")
)

end = source.index(
    "    np.savez_compressed(",
    start
)

replacement = '''
    q = q_pick.copy()

    previous_u = np.zeros(6)
    current_cut = initial_cut.copy()

    trajectory = [q.copy()]
    controls = []
    history = []

    cursor = 1

    status = "MAX_STEPS_REACHED"

    # Verify the V5 reference using the
    # denser external validator first.

    print("\\\\n===== DENSE REFERENCE CHECK =====")

    reference_valid = True

    check_cut = initial_cut.copy()

    for i in range(1,len(reference)):

        qa = reference[i-1]
        qb = reference[i]

        test_u = (qb-qa)/DT

        valid,next_cut,reason = validate_step(
            qa,test_u,check_cut
        )

        if not valid:

            reference_valid = False

            print(
                "Reference segment:",i,
                "| FAILED:",reason
            )

            break

        check_cut = next_cut

        print(
            "Reference segment:",i,
            "| PASS | Minimum:",
            round(min(check_cut.values())*1000,3),
            "mm"
        )

    if not reference_valid:

        status = "DENSE_REFERENCE_FAILED"

    else:

        print(
            "Dense reference validation: PASS"
        )

        print("\\\\n===== PATH-CONSTRAINED NMPC =====")

        for step in range(MAX_STEPS):

            goal = reference[cursor]

            delta = goal-q

            # Predict along one local segment.

            refs = np.tile(
                goal,(N,1)
            )

            pairs = select_pairs([
                q,
                q+delta/4,
                q+delta/2,
                q+delta*0.75,
                goal
            ])

            print(
                "Solving step:",step+1,
                "| Segment:",cursor,
                "| Pairs:",len(pairs),
                flush=True
            )

            start_time = time.perf_counter()

            try:

                solution = build_solver(
                    q,
                    previous_u,
                    refs,
                    pairs
                )

            except RuntimeError as exc:

                status = "SOLVER_FAILED"

                print(str(exc)[-1000:])

                break

            solver_ms = (
                time.perf_counter()-start_time
            )*1000

            u = solution[:,0]

            if not np.isfinite(u).all():

                status = "INVALID_CONTROL"

                break

            valid,new_cut,reason = validate_step(
                q,u,current_cut
            )

            if not valid:

                status = "VALIDATION_FAILED"

                print(
                    "Rejected control:",reason
                )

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
                np.abs(q-goal)
            )

            history.append({
                "step":step+1,
                "segment":cursor,
                "minimum_clearance_mm":
                    float(minimum*1000),
                "active_pairs":int(active),
                "solver_ms":solver_ms,
                "selected_pairs":len(pairs),
                "joint_error_deg":
                    float(np.rad2deg(error))
            })

            print(
                "Step",step+1,
                "| Segment:",cursor,
                "| Min:",round(minimum*1000,3),
                "mm | Active:",active,
                "| Error:",
                round(np.rad2deg(error),6),
                "deg | Solver:",
                round(solver_ms,1),"ms",
                flush=True
            )

            if error<1e-8:

                if cursor<len(reference)-1:

                    cursor += 1

                else:

                    if active!=0:

                        status = (
                            "TERMINAL_MARGIN_FAILED"
                        )

                        break

                    # Explicit stationary hold.
                    # This is not a replayed motion.

                    hold = np.zeros(6)

                    valid,new_cut,reason = (
                        validate_step(
                            q,hold,current_cut
                        )
                    )

                    if not valid:

                        status = (
                            "FINAL_HOLD_FAILED"
                        )

                        break

                    controls.append(hold)
                    trajectory.append(q.copy())

                    current_cut = new_cut

                    status = (
                        "EXTRACTION_NMPC_SUCCESS"
                    )

                    break

'''

source = (
    source[:start]
    +replacement
    +source[end:]
)

source = source.replace(
    '"nmpc_executed":len(controls)>0,',
    '''
        "nmpc_executed":len(history)>0,
        "reference_dense_validated":
            bool(reference_valid),
        "path_constrained":True,
        "optimized_motion_steps":
            len(history),
        "final_joint_velocity_rad_s":
            float(np.max(np.abs(controls[-1])))
            if controls else None,
    '''
)

filename = Path(
    "harvest_extraction_nmpc_T1_v3.py"
)

filename.write_text(source)

print("Generated:",filename)
