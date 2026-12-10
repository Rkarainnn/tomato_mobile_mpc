import time
import numpy as np


class BeamExtractionPlanner:

    def __init__(
        self,collision,lower,upper
    ):

        self.collision = collision
        self.lower = np.asarray(lower)
        self.upper = np.asarray(upper)

        self.rng = np.random.default_rng(42)

        self.margin = 0.020
        self.width = 4
        self.max_depth = 80
        self.time_limit = 90.0

    def plan(self,q_start):

        start = time.perf_counter()

        q_start = np.asarray(
            q_start,float
        ).copy()

        bad,initial = self.collision.evaluate(
            q_start
        )

        keys = sorted(initial)

        escape_keys = set(
            getattr(
                self.collision,
                "escape_pairs",
                {}
            )
        )

        strict = np.array([
            key not in escape_keys
            for key in keys
        ],dtype=bool)

        def vector(values):

            return np.array([
                values[key]
                for key in keys
            ])

        d0 = vector(initial)

        floor = np.minimum(
            d0,self.margin
        )

        def score(d):

            deficit = np.maximum(
                self.margin-d,0
            )

            if not len(deficit):
                return 0.0

            return float(
                deficit.max()
                +np.sqrt(
                    np.mean(deficit**2)
                )
            )

        def report(status,path,d,history):

            return np.asarray(path),{
                "status":status,
                "planner":"beam_search",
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

            return report(
                "START_BLOCKED",
                [q_start],d0,[]
            )

        if score(d0)<=1e-9:

            return report(
                "EXTRACTION_CANDIDATE",
                [q_start],d0,[]
            )

        def distances(q):

            return vector(
                self.collision.cut_values(q)
            )

        def valid_edge(qa,qb,da):

            if (
                np.any(qb<self.lower)
                or np.any(qb>self.upper)
            ):
                return None

            n = max(
                2,
                int(np.ceil(
                    np.max(np.abs(qb-qa))
                    /np.deg2rad(0.25)
                ))
            )

            previous = da.copy()

            for t in np.linspace(
                0,1,n+1
            )[1:]:

                q = qa+t*(qb-qa)

                violations,values = (
                    self.collision.evaluate(q)
                )

                if violations:
                    return None

                d = vector(values)

                # Existing contact must not
                # become worse than at grasp.

                if np.any(d<floor-1e-7):
                    return None

                # True cutting interface
                # remains monotonic.

                required = np.minimum(
                    previous,self.margin
                )

                if np.any(
                    d[strict]
                    <required[strict]-1e-7
                ):
                    return None

                previous = d

            return previous

        beam = [
            (
                score(d0),
                [q_start],
                d0
            )
        ]

        best = beam[0]
        history = []
        visited = set()

        for depth in range(
            self.max_depth
        ):

            if (
                time.perf_counter()-start
                >self.time_limit
            ):
                break

            proposals = []

            for cost,path,d in beam:

                q = path[-1]

                # Joint directions.

                directions = [
                    x.copy()
                    for x in np.eye(6)
                ]

                directions += [
                    -x.copy()
                    for x in np.eye(6)
                ]

                # Clearance objective gradient.

                h = 1e-4

                gradient = np.zeros(6)

                for j in range(6):

                    dq = np.zeros(6)
                    dq[j] = h

                    qa = np.clip(
                        q+dq,
                        self.lower,
                        self.upper
                    )

                    qb = np.clip(
                        q-dq,
                        self.lower,
                        self.upper
                    )

                    gradient[j] = (
                        score(distances(qa))
                        -score(distances(qb))
                    )/(2*h)

                if np.linalg.norm(
                    gradient
                )>1e-10:

                    directions.append(
                        -gradient
                    )

                directions.extend(
                    self.rng.normal(
                        size=(16,6)
                    )
                )

                ranked = []

                for direction in directions:

                    direction = (
                        direction
                        /max(
                            np.abs(direction).max(),
                            1e-12
                        )
                    )

                    for step in [
                        0.25,0.5,1.0,2.0
                    ]:

                        candidate = (
                            q+np.deg2rad(step)
                            *direction
                        )

                        if (
                            np.any(candidate<self.lower)
                            or np.any(candidate>self.upper)
                        ):
                            continue

                        key = tuple(
                            np.round(
                                candidate
                                /np.deg2rad(0.1)
                            ).astype(int)
                        )

                        if key in visited:
                            continue

                        dc = distances(candidate)

                        if np.any(dc<floor-1e-7):
                            continue

                        if np.any(
                            dc[strict]
                            <np.minimum(
                                d[strict],self.margin
                            )-1e-7
                        ):
                            continue

                        ranked.append((
                            score(dc),
                            candidate,
                            key
                        ))

                ranked.sort(
                    key=lambda x:x[0]
                )

                accepted = 0

                for value,candidate,key in ranked[:20]:

                    if (
                        time.perf_counter()-start
                        >self.time_limit
                    ):
                        break

                    dc = valid_edge(
                        q,candidate,d
                    )

                    if dc is None:
                        continue

                    visited.add(key)

                    new_path = path+[candidate]

                    state = (
                        score(dc),
                        new_path,
                        dc
                    )

                    proposals.append(state)

                    accepted += 1

                    if state[0]<best[0]:
                        best = state

                    if np.all(
                        dc>=self.margin-1e-8
                    ):

                        return report(
                            "EXTRACTION_CANDIDATE",
                            new_path,
                            dc,
                            history
                        )

                    if accepted>=3:
                        break

            if not proposals:
                break

            proposals.sort(
                key=lambda x:x[0]
            )

            beam = proposals[:self.width]

            row = {
                "depth":depth+1,
                "minimum_clearance_mm":
                    float(best[2].min()*1000),
                "remaining_pairs":
                    int(
                        (
                            best[2]<self.margin
                        ).sum()
                    )
            }

            history.append(row)

            print(
                "Beam:",
                row,
                flush=True
            )

        return report(
            "BEAM_SEARCH_BLOCKED",
            best[1],
            best[2],
            history
        )
