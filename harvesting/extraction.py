import numpy as np

from scipy.optimize import linprog

from harvesting.config import CONFIG


class ExtractionPlanner:

    def __init__(self,collision):

        self.collision = collision

        self.margin = CONFIG.hard_margin

        self.step = CONFIG.extraction_step

        self.rng = np.random.default_rng(
            CONFIG.random_seed
        )

    def plan(self,q_start):

        collision = self.collision

        q = np.asarray(
            q_start,dtype=float
        ).reshape(6)

        path = [q.copy()]

        history = []

        bad,initial_cut = collision.evaluate(q)

        if bad:

            return np.asarray(path),{
                "status":"START_BLOCKED",
                "initial_violations":len(bad),
                "blockers":[
                    {
                        "pair":key,
                        "distance_mm":float(d*1000)
                    }
                    for key,d in sorted(
                        bad.items(),
                        key=lambda x:x[1]
                    )[:20]
                ]
            }

        if not initial_cut:

            raise RuntimeError(
                "No active cut interface"
            )

        keys = sorted(initial_cut)

        def vector(q):

            values = collision.cut_values(q)

            return np.asarray([
                values[key] for key in keys
            ])

        def deficit(d):

            return np.maximum(
                self.margin-d,0
            )

        def cost(d):

            return float(
                np.sum(deficit(d)**2)
            )

        def jacobian(q):

            J = np.zeros((len(keys),6))

            h = 0.0001

            for j in range(6):

                dq = np.zeros(6)
                dq[j] = h

                J[:,j] = (
                    vector(q+dq)-vector(q-dq)
                )/(2*h)

            return J

        def directions(q,d,J):

            active = d<self.margin-1e-6

            A = []
            B = []

            for i in range(len(d)):

                row = np.zeros(7)

                row[:6] = -J[i]

                if active[i]:

                    row[6] = 1
                    bound = 0.0

                else:

                    bound = d[i]-self.margin

                A.append(row)
                B.append(bound)

            bounds = [
                (
                    max(
                        -self.step,
                        collision.lower[j]-q[j]
                    ),
                    min(
                        self.step,
                        collision.upper[j]-q[j]
                    )
                )
                for j in range(6)
            ]

            bounds.append((0,None))

            c = np.zeros(7)
            c[-1] = -1

            sol = linprog(
                c,
                A_ub=np.asarray(A),
                b_ub=np.asarray(B),
                bounds=bounds,
                method="highs"
            )

            output = []

            if sol.success:

                output.append(sol.x[:6])

            output.append(J.T@deficit(d))

            for j in range(6):

                v = np.zeros(6)
                v[j] = 1

                output.extend([v,-v])

            for _ in range(128):

                output.append(
                    self.rng.normal(size=6)
                )

            return output

        def dense_valid(qa,qb):

            previous = vector(qa)

            samples = np.linspace(
                0,1,
                CONFIG.extraction_substeps+1
            )[1:]

            # First screen only the cut interfaces.

            for s in samples:

                sample = qa+s*(qb-qa)

                current = vector(sample)

                if np.any(
                    current
                    <np.minimum(
                        previous,self.margin
                    )-1e-8
                ):

                    return False

                previous = current

            # Then check all collision geometry.

            previous = vector(qa)

            for s in samples:

                sample = qa+s*(qb-qa)

                violations,cut = (
                    collision.evaluate(sample)
                )

                if violations:

                    return False

                current = np.asarray([
                    cut[key] for key in keys
                ])

                if np.any(
                    current
                    <np.minimum(
                        previous,self.margin
                    )-1e-8
                ):

                    return False

                previous = current

            return True

        status = "MAX_STEPS_REACHED"

        for step in range(
            CONFIG.extraction_max_steps
        ):

            d = vector(q)

            if np.all(
                d>=self.margin-1e-6
            ):

                status = "EXTRACTION_CANDIDATE"
                break

            J = jacobian(q)

            candidates = []

            for v in directions(q,d,J):

                norm = np.max(np.abs(v))

                if norm<1e-12:
                    continue

                v = v/norm

                for scale in [
                    1.0,0.5,0.25,
                    0.1,0.05,0.025
                ]:

                    trial = (
                        q+self.step*scale*v
                    )

                    if (
                        np.any(
                            trial<collision.lower
                        )
                        or np.any(
                            trial>collision.upper
                        )
                    ):

                        continue

                    trial_d = vector(trial)

                    if np.any(
                        trial_d
                        <np.minimum(
                            d,self.margin
                        )-1e-8
                    ):

                        continue

                    value = cost(trial_d)

                    if value>=cost(d)-1e-12:

                        continue

                    candidates.append(
                        (value,trial)
                    )

            candidates.sort(
                key=lambda x:x[0]
            )

            accepted = None

            for _,trial in candidates:

                if dense_valid(q,trial):

                    accepted = trial
                    break

            if accepted is None:

                status = "LOCAL_SEARCH_BLOCKED"
                break

            q = accepted.copy()

            path.append(q)

            d = vector(q)

            row = {
                "step":step+1,
                "minimum_clearance_mm":
                    float(d.min()*1000),
                "active_pairs":int(
                    (d<self.margin-1e-6).sum()
                )
            }

            history.append(row)

            print(
                "Step",step+1,
                "| Min:",
                round(d.min()*1000,3),
                "mm | Active:",
                row["active_pairs"],
                flush=True
            )

            if np.all(
                d>=self.margin-1e-6
            ):

                status = "EXTRACTION_CANDIDATE"
                break

        final = vector(q)

        return np.asarray(path),{
            "status":status,
            "initial_violations":0,
            "accepted_samples":len(path),
            "initial_minimum_clearance_mm":
                float(
                    min(initial_cut.values())*1000
                ),
            "final_minimum_clearance_mm":
                float(final.min()*1000),
            "remaining_interface_pairs":
                int(
                    (final<self.margin-1e-6).sum()
                ),
            "history":history,
            "nmpc_executed":False,
            "physical_contact_validated":False
        }
