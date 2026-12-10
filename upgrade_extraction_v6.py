from pathlib import Path

source = Path(
    "harvest_extraction_T1_v5.py"
).read_text()

source = source.replace(
    'OUT = R/"harvest_extraction_v5/T1"',
    'OUT = R/"harvest_extraction_v6/T1"'
)

source = source.replace(
    "MAX_STEPS = 160",
    "MAX_STEPS = 240"
)

source = source.replace(
    "for _ in range(32):",
    "for _ in range(128):"
)

source = source.replace(
    "1.0,0.5,0.25,0.1",
    "1.0,0.5,0.25,0.1,0.05,0.025"
)

# Dense validation of every candidate segment.

start = source.index(
    "            accepted = None"
)

end = source.index(
    "            if accepted is None:",
    start
)

replacement = '''
            accepted = None

            DENSE_SUBSTEPS = 32
            DENSE_TOL = 1e-8

            rejected_dense = 0
            rejected_collision = 0

            for value,trial,trial_d in (
                feasible_candidates
            ):

                previous_d = d.copy()

                dense_valid = True

                # Fast interface-only screening.
                # Check every intermediate state.

                for fraction in np.linspace(
                    0,1,DENSE_SUBSTEPS+1
                )[1:]:

                    sample = (
                        q+fraction*(trial-q)
                    )

                    sample_d = cut_vector(sample)

                    required_dense = np.minimum(
                        previous_d,MARGIN
                    )

                    if np.any(
                        sample_d
                        <required_dense-DENSE_TOL
                    ):

                        dense_valid = False
                        rejected_dense += 1
                        break

                    previous_d = sample_d

                if not dense_valid:
                    continue

                # Full environment and self-collision
                # validation of the same segment.

                previous_cut = cut_values(q)

                for fraction in np.linspace(
                    0,1,DENSE_SUBSTEPS+1
                )[1:]:

                    sample = (
                        q+fraction*(trial-q)
                    )

                    sample_bad,sample_cut = (
                        evaluate(sample)
                    )

                    if sample_bad:

                        dense_valid = False

                        rejected_collision += 1

                        first_failure = (
                            list(sample_bad)[:10]
                        )

                        break

                    for key,val in sample_cut.items():

                        if val < (
                            min(
                                previous_cut[key],
                                MARGIN
                            )-DENSE_TOL
                        ):

                            dense_valid = False

                            first_failure = [key]

                            break

                    if not dense_valid:
                        break

                    previous_cut = sample_cut

                if not dense_valid:
                    continue

                final_d = np.asarray([
                    previous_cut[k]
                    for k in keys
                ])

                accepted = (
                    trial,final_d
                )

                break

            print(
                "Dense screening:",
                "| Candidates:",
                len(feasible_candidates),
                "| Interface rejected:",
                rejected_dense,
                "| Collision rejected:",
                rejected_collision,
                flush=True
            )

'''

source = (
    source[:start]
    +replacement
    +source[end:]
)

filename = Path(
    "harvest_extraction_T1_v6.py"
)

filename.write_text(source)

print("Generated:",filename)
