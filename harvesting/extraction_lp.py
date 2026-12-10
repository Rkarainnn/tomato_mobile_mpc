import time
import numpy as np

from scipy.optimize import linprog


class LPExtractionPlanner:

    def __init__(self,collision,lower,upper):

        self.collision = collision
        self.lower = np.asarray(lower)
        self.upper = np.asarray(upper)

        self.margin = 0.020
        self.rng = np.random.default_rng(42)

    def plan(self,q_start):

        start = time.perf_counter()

        q = np.asarray(q_start,float).copy()

        bad,cut = self.collision.evaluate(q)

        keys = sorted(cut)

        escape = getattr(
            self.collision,
            "escape_pairs",{}
        )

        strict = np.array([
            k not in escape
            for k in keys
        ],dtype=bool)

        def vector(data):

            return np.array([
                data[k] for k in keys
            ],dtype=float)

        d0 = vector(cut)
        d = d0.copy()

        path = [q.copy()]
        history = []

        # Flexible and semi-flexible contact
        # may vary within the existing limits.

        floors = np.array([
            escape[k]["minimum_clearance"]
            if k in escape
            else min(d0[i],self.margin)
            for i,k in enumerate(keys)
        ])

        def score(x):

            deficit = np.maximum(
                self.margin-x,0
            )

            return float(
                np.linalg.norm(deficit)
            )

        def finish(status):

            return np.asarray(path),{
                "status":status,
                "planner":"contact_aware_lp",
                "initial_violations":len(bad),
                "accepted_samples":len(path),
                "initial_minimum_clearance_mm":
                    float(d0.min()*1000)
                    if len(d0) else None,
                "final_minimum_clearance_mm":
                    float(d.min()*1000)
                    if len(d) else None,
                "remaining_interface_pairs":
                    int((d<self.margin).sum()),
                "history":history,
                "runtime_s":
                    time.perf_counter()-start,
                "nmpc_executed":False,
                "physical_contact_validated":False
            }

        if bad:
            return finish("START_BLOCKED")

        def distance(x):

            return vector(
                self.collision.cut_values(x)
            )

        def edge(qa,qb,da):

            n = max(
                4,
                int(np.ceil(
                    np.max(np.abs(qb-qa))
                    /np.deg2rad(0.1)
                ))
            )

            previous = da.copy()

            for t in np.linspace(
                0,1,n+1
            )[1:]:

                x = qa+t*(qb-qa)

                violations,values = (
                    self.collision.evaluate(x)
                )

                if violations:
                    return None

                dx = vector(values)

                if np.any(dx<floors-1e-8):
                    return None

                # Preserve monotonic separation
                # only for the actual cut interface.

                required = np.minimum(
                    previous,self.margin
                )

                if np.any(
                    dx[strict]
                    <required[strict]-1e-8
                ):
                    return None

                previous = dx

            return previous

        print(
            "LP separation constraints:",
            len(keys)
        )

        print(
            "Strict cut constraints:",
            int(strict.sum())
        )

        print(
            "Variable contact constraints:",
            int((~strict).sum())
        )

        for iteration in range(120):

            if np.all(d>=self.margin-1e-8):

                return finish(
                    "EXTRACTION_CANDIDATE"
                )

            if time.perf_counter()-start>90:

                return finish(
                    "EXTRACTION_TIMEOUT"
                )

            # Numerical clearance Jacobian.

            h = 1e-4

            J = np.zeros(
                (len(keys),6)
            )

            for j in range(6):

                dq = np.zeros(6)
                dq[j] = h

                J[:,j] = (
                    distance(q+dq)
                    -distance(q-dq)
                )/(2*h)

            deficit = np.maximum(
                self.margin-d,0
            )

            required = floors.copy()

            required[strict] = np.minimum(
                d[strict],self.margin
            )

            # Linearized constraint:
            # d + J*dq >= required

            A = -J
            b = d-required

            gradient = J.T@deficit

            objectives = [
                -gradient
            ]

            # Alternative objectives to avoid
            # a single greedy direction.

            for j in np.argsort(d)[:6]:

                objectives.append(
                    -J[j]
                )

            objectives.extend(
                self.rng.normal(size=(8,6))
            )

            accepted = []

            for step in [
                0.5,0.25,0.1
            ]:

                step = np.deg2rad(step)

                bounds = [
                    (
                        max(-step,self.lower[j]-q[j]),
                        min(step,self.upper[j]-q[j])
                    )
                    for j in range(6)
                ]

                for objective in objectives:

                    lp = linprog(
                        objective,
                        A_ub=A,
                        b_ub=b,
                        bounds=bounds,
                        method="highs"
                    )

                    if not lp.success:
                        continue

                    if np.linalg.norm(lp.x)<1e-8:
                        continue

                    for scale in [
                        1.0,0.5,0.25,0.1
                    ]:

                        trial = q+scale*lp.x

                        dt = distance(trial)

                        if np.any(dt<floors-1e-8):
                            continue

                        if np.any(
                            dt[strict]
                            <required[strict]-1e-8
                        ):
                            continue

                        # Small temporary increases
                        # in total deficit are allowed.

                        if score(dt)>score(d)+0.002:
                            continue

                        validated = edge(
                            q,trial,d
                        )

                        if validated is None:
                            continue

                        accepted.append((
                            score(validated),
                            trial,
                            validated
                        ))

                        break

                if accepted:
                    break

            if not accepted:

                return finish(
                    "LP_LOCAL_BLOCKED"
                )

            accepted.sort(
                key=lambda row:row[0]
            )

            _,q,d = accepted[0]

            path.append(q.copy())

            row = {
                "step":iteration+1,
                "minimum_clearance_mm":
                    float(d.min()*1000),
                "remaining_pairs":
                    int((d<self.margin).sum()),
                "deficit_norm":
                    score(d)
            }

            history.append(row)

            print(
                "LP extraction:",
                row,
                flush=True
            )

        return finish(
            "EXTRACTION_ITERATION_LIMIT"
        )
