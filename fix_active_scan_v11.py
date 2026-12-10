from pathlib import Path

path = Path("active_scan_v11.py")

source = path.read_text()

Path(
    "active_scan_v11_before_ik_fix.py"
).write_text(source)

start = source.index(
    "        set_q(q)\n\n        solution ="
)

end = source.index(
    "        record = {",
    start
)

replacement = r'''
        # Recover previously validated joint poses.

        candidates = []

        def add_candidate(value, origin):

            arr = np.asarray(value, dtype=float)

            if arr.ndim == 2:

                if arr.shape[1] == 6:
                    arr = arr[-1]

                elif arr.shape[0] == 6:
                    arr = arr[:, -1]

            arr = arr.reshape(-1)

            if len(arr) != 6:
                return

            if not np.isfinite(arr).all():
                return

            candidates.append(
                (arr.copy(), origin)
            )

        for saved in [
            OLD/f"S{i}"/"scan.npz",
            OLD/f"S{i}"/"motion.npz"
        ]:

            if not saved.exists():
                continue

            with np.load(saved) as data:

                print(
                    "Saved fields:",
                    saved.name,
                    data.files
                )

                for key in [
                    "q_rad",
                    "q",
                    "q_goal",
                    "q_goal_rad",
                    "q_path",
                    "joint_positions",
                    "joint_positions_rad",
                    "joint_path",
                    "trajectory",
                    "q_final",
                    "q_target"
                ]:

                    if key in data:

                        add_candidate(
                            data[key],
                            saved.name+":"+key
                        )

        expected_eye = T_wc[:3,3]
        expected_forward = T_wc[:3,2]

        def measure(q_test):

            q_test = np.asarray(q_test)

            if (
                np.any(q_test < lower)
                or np.any(q_test > upper)
            ):

                return False, np.inf, 180.0

            set_q(q_test)

            eye, forward, up = camera.pose()

            pe = float(
                np.linalg.norm(
                    eye-expected_eye
                )
            )

            ae = float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            unit(forward)
                            @ unit(expected_forward),
                            -1, 1
                        )
                    )
                )
            )

            valid = state_valid(q_test)

            return valid, pe, ae

        best = None

        best_score = np.inf

        def consider(q_test, origin):

            global best, best_score

            valid, pe, ae = measure(q_test)

            score = pe/0.008 + ae/8

            if (
                valid
                and pe <= 0.008
                and ae <= 8
                and score < best_score
            ):

                best_score = score

                best = (
                    q_test.copy(),
                    pe,
                    ae,
                    origin
                )

        for candidate, origin in candidates:

            consider(candidate, origin)

        # Fallback: multi-seed IK only when
        # no saved joint pose is acceptable.

        if best is None:

            print("Using multi-seed IK")

            rng = np.random.default_rng(
                42+i
            )

            seeds = [
                q.copy(),
                home.copy()
            ]

            seeds.extend([
                candidate
                for candidate, _ in candidates
            ])

            for _ in range(12):

                seeds.append(
                    np.clip(
                        home+rng.uniform(
                            -0.8, 0.8, size=6
                        ),
                        lower,
                        upper
                    )
                )

            for seed in seeds:

                set_q(seed)

                solution = (
                    p.calculateInverseKinematics(
                        robot,
                        flange,
                        targetPosition=pos.tolist(),
                        targetOrientation=orn.tolist(),
                        lowerLimits=lower.tolist(),
                        upperLimits=upper.tolist(),
                        jointRanges=(
                            upper-lower
                        ).tolist(),
                        restPoses=seed.tolist(),
                        maxNumIterations=1000,
                        residualThreshold=1e-8
                    )
                )

                trial = np.asarray(
                    solution[:6]
                )

                consider(
                    trial,
                    "multi_seed_ik"
                )

        if best is None:

            q_goal = q.copy()

            valid_goal = False

            position_error = 999.0
            angle_error = 180.0

            print("No valid joint pose")

        else:

            (
                q_goal,
                position_error,
                angle_error,
                origin
            ) = best

            valid_goal = True

            print(
                "Selected pose source:",
                origin
            )

        set_q(q)

'''

source = (
    source[:start]
    +replacement
    +source[end:]
)

compile(source,str(path),"exec")

path.write_text(source)

print("V11 IK recovery patch installed")
