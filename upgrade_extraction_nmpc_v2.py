from pathlib import Path

source = Path(
    "harvest_extraction_nmpc_T1.py"
).read_text()

source = source.replace(
    'OUT = R/"harvest_extraction_nmpc/T1"',
    'OUT = R/"harvest_extraction_nmpc_v2/T1"'
)

# Limit extraction motion to 0.5 degree per step.

anchor = "    WQ = 100.0"

assert anchor in source

source = source.replace(
    anchor,
    '''
    SOLVER_SUBSTEPS = 4
    VALIDATION_SUBSTEPS = 8

    VMAX = np.minimum(
        VMAX,np.deg2rad(0.5)/DT
    )

    print(
        "Extraction velocity limit:",
        VMAX.tolist()
    )

'''+anchor,
    1
)

# Replace midpoint-only collision constraints.

start = source.index(
    "            q_mid = ("
)

end = source.index(
    "            old_u = (",start
)

replacement = '''
            states = [
                Q[-1]+
                (q_next-Q[-1])*s/SOLVER_SUBSTEPS

                for s in range(
                    SOLVER_SUBSTEPS+1
                )
            ]

            geometries = [
                symbolic_parts(state)
                for state in states
            ]

            for j,i in pairs:

                item = items[i]

                interface = (
                    j>=9
                    and item["category"]
                    =="cut_interface"
                )

                distances = []

                for geometry in geometries:

                    name,a,b,r = geometry[j]

                    distances.append(
                        symbolic_distance(
                            a,b,r,item
                        )
                    )

                for s in range(
                    1,SOLVER_SUBSTEPS+1
                ):

                    d0 = distances[s-1]
                    d1 = distances[s]

                    if interface:

                        opti.subject_to(
                            d1>=ca.fmin(
                                d0,MARGIN
                            )-1e-7
                        )

                        objective += (
                            WE/SOLVER_SUBSTEPS
                            *ca.fmax(
                                MARGIN-d1,0
                            )**2
                        )

                    else:

                        opti.subject_to(
                            d1>=MARGIN
                        )

'''

source = (
    source[:start]
    +replacement
    +source[end:]
)

# Increase external validation resolution.

start = source.index(
    "        n = max("
)

end = source.index(
    "        previous = old_cut.copy()",
    start
)

source = (
    source[:start]
    +"        n = VALIDATION_SUBSTEPS\n\n"
    +source[end:]
)

# Verify the optimized command before applying it.
# If rejected, test reduced control amplitudes.

start = source.index(
    "        u = solution[:,0]"
)

end = source.index(
    "        q = q+DT*u",start
)

replacement = '''
        raw_u = solution[:,0]

        accepted = None

        for scale in [
            1.0,0.75,0.5,0.25,0.125
        ]:

            trial_u = raw_u*scale

            if not np.isfinite(trial_u).all():
                continue

            valid,new_cut,reason = (
                validate_step(
                    q,trial_u,current_cut
                )
            )

            if not valid:

                print(
                    "Rejected scale:",
                    scale,
                    "| Reason:",reason
                )

                continue

            accepted = (
                trial_u,new_cut,scale
            )

            break

        if accepted is None:

            status = "VALIDATION_FAILED"

            print(
                "All control scales rejected"
            )

            break

        u,new_cut,accepted_scale = accepted

        if accepted_scale<1:

            print(
                "Backtracking accepted:",
                accepted_scale
            )

'''

source = (
    source[:start]
    +replacement
    +source[end:]
)

# Record accepted control scaling.

anchor = '"selected_pairs":len(pairs)'

assert anchor in source

source = source.replace(
    anchor,
    anchor+''',
            "accepted_scale":float(accepted_scale)
''',
    1
)

# Correct literal newline display.

source = source.replace(
    r'\\n=====',
    r'\n====='
)

filename = Path(
    "harvest_extraction_nmpc_T1_v2.py"
)

filename.write_text(source)

print("Generated:",filename)
