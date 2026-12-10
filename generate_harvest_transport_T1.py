from pathlib import Path

source = Path(
    "harvest_extraction_T1_v4.py"
).read_text()

source = source.replace(
    'OUT = R/"harvest_extraction_v4/T1"',
    'OUT = R/"harvest_transport_rrt/T1"'
)

start = source.index(
    "    # Search the reverse path"
)

end = source.index(
    "finally:\n    p.disconnect()",start
)

replacement = '''
    # =============================================
    # PAYLOAD-AWARE TRANSPORT RRT-CONNECT
    # =============================================

    import time
    from collections import Counter

    nmpc_dir = (
        R/"harvest_extraction_nmpc_v4/T1"
    )

    nmpc_result = json.loads(
        (nmpc_dir/"summary.json").read_text()
    )

    assert (
        nmpc_result["status"]
        =="EXTRACTION_NMPC_SUCCESS"
    )

    with np.load(
        nmpc_dir/"trajectory.npz"
    ) as data:

        q_start = data["q_rad"][-1].copy()

    basket_config = read(
        "harvest_basket_v2/basket.json"
    )["selected"]

    q_goal = np.asarray(
        basket_config["q_rad"],
        dtype=float
    )

    q_start = np.asarray(
        q_start,dtype=float
    ).reshape(6)

    q_goal = q_goal.reshape(6)

    STEP_RRT = 0.20

    CHECK_STEP = np.deg2rad(0.5)
    FINAL_STEP = np.deg2rad(0.25)

    MAX_ITER = 3000
    TIME_LIMIT = 180.0

    rng = np.random.default_rng(42)

    failure_counts = Counter()

    stats = {
        "state_checks":0,
        "edge_checks":0,
        "iterations":0
    }

    def transport_violations(q):

        q = np.asarray(q)

        stats["state_checks"] += 1

        violations = {}

        if not np.isfinite(q).all():

            return {"nonfinite_state":0.0}

        if (
            np.any(q<lower-1e-9)
            or np.any(q>upper+1e-9)
        ):

            return {"joint_limit":0.0}

        regular,interface = evaluate(q)

        violations.update(regular)

        # The extraction stage is finished.
        # All interface obstacles are now hard.

        for name,d in interface.items():

            if d<MARGIN-1e-6:

                violations[name] = float(d)

        return violations

    def state_valid(q):

        violations = transport_violations(q)

        if violations:

            failure_counts.update(
                violations.keys()
            )

            return False

        return True

    def edge_valid(a,b,resolution=CHECK_STEP):

        stats["edge_checks"] += 1

        delta = b-a

        n = max(
            1,int(np.ceil(
                np.max(np.abs(delta))
                /resolution
            ))
        )

        for fraction in np.linspace(
            0,1,n+1
        )[1:]:

            if not state_valid(
                a+fraction*delta
            ):

                return False

        return True

    def print_violations(label,violations):

        print(
            label,
            "| Violations:",
            len(violations)
        )

        for name,value in list(
            violations.items()
        )[:15]:

            print(
                "  ",name,
                "| Distance:",
                round(float(value)*1000,3),
                "mm"
            )

    start_bad = transport_violations(
        q_start
    )

    goal_bad = transport_violations(
        q_goal
    )

    print("\\n===== TRANSPORT ENDPOINT CHECK =====")

    print_violations(
        "START",start_bad
    )

    print_violations(
        "BASKET GOAL",goal_bad
    )

    print(
        "Start TCP:",
        np.asarray(
            tcp(q_start)
        ).reshape(-1).tolist()
    )

    print(
        "Basket TCP:",
        np.asarray(
            tcp(q_goal)
        ).reshape(-1).tolist()
    )

    result = {
        "target":"T1",
        "start_source":
            str(nmpc_dir/"trajectory.npz"),
        "start_violations":len(start_bad),
        "goal_violations":len(goal_bad),
        "hard_margin_mm":20.0,
        "nmpc_executed":False,
        "physical_contact_validated":False
    }

    path = None

    planning_start = time.perf_counter()

    class Tree:

        def __init__(self,root,label):

            self.nodes = [
                np.asarray(root).copy()
            ]

            self.parents = [-1]
            self.label = label

        def nearest(self,q):

            nodes = np.asarray(
                self.nodes
            )

            return int(
                np.argmin(
                    np.sum(
                        (nodes-q)**2,
                        axis=1
                    )
                )
            )

        def add(self,q,parent):

            self.nodes.append(
                np.asarray(q).copy()
            )

            self.parents.append(parent)

            return len(self.nodes)-1

        def trace(self,index):

            output = []

            while index>=0:

                output.append(
                    self.nodes[index]
                )

                index = self.parents[index]

            return output[::-1]

    def extend(tree,target):

        i = tree.nearest(target)

        q_near = tree.nodes[i]

        delta = target-q_near

        length = np.linalg.norm(delta)

        if length<1e-10:

            return "REACHED",i

        q_new = (
            target.copy()
            if length<=STEP_RRT
            else q_near
            +STEP_RRT*delta/length
        )

        if not edge_valid(q_near,q_new):

            return "TRAPPED",i

        j = tree.add(q_new,i)

        if length<=STEP_RRT:

            return "REACHED",j

        return "ADVANCED",j

    def connect(tree,target):

        for _ in range(200):

            if (
                time.perf_counter()
                -planning_start
                >TIME_LIMIT
            ):

                return "TIMEOUT",None

            status,index = extend(
                tree,target
            )

            if status!="ADVANCED":

                return status,index

        return "TRAPPED",None

    def merge_paths(ta,ia,tb,ib):

        pa = ta.trace(ia)
        pb = tb.trace(ib)

        if ta.label=="START":

            return np.asarray(
                pa+pb[-2::-1]
            )

        return np.asarray(
            pb+pa[-2::-1]
        )

    if start_bad:

        result["status"] = "START_BLOCKED"

    elif goal_bad:

        result["status"] = "BASKET_GOAL_BLOCKED"

    else:

        print("\\n===== TRANSPORT RRT-CONNECT =====")

        # Try the simplest connection first.

        if edge_valid(q_start,q_goal):

            path = np.asarray([
                q_start,q_goal
            ])

            result["planning_method"] = "DIRECT"

            print("Direct path: PASS")

        else:

            ta = Tree(q_start,"START")
            tb = Tree(q_goal,"GOAL")

            local_low = np.maximum(
                lower,
                np.minimum(
                    q_start,q_goal
                )-0.8
            )

            local_high = np.minimum(
                upper,
                np.maximum(
                    q_start,q_goal
                )+0.8
            )

            for iteration in range(MAX_ITER):

                stats["iterations"] = iteration+1

                elapsed = (
                    time.perf_counter()
                    -planning_start
                )

                if elapsed>TIME_LIMIT:

                    break

                probability = rng.random()

                if probability<0.15:

                    q_sample = (
                        tb.nodes[0].copy()
                    )

                elif probability<0.85:

                    q_sample = rng.uniform(
                        local_low,local_high
                    )

                else:

                    q_sample = rng.uniform(
                        lower,upper
                    )

                status,ia = extend(
                    ta,q_sample
                )

                if status!="TRAPPED":

                    target = ta.nodes[ia]

                    status_b,ib = connect(
                        tb,target
                    )

                    if status_b=="REACHED":

                        path = merge_paths(
                            ta,ia,tb,ib
                        )

                        result[
                            "planning_method"
                        ] = "RRT_CONNECT"

                        break

                ta,tb = tb,ta

                if (iteration+1)%25==0:

                    print(
                        "Iteration:",
                        iteration+1,
                        "| Tree nodes:",
                        len(ta.nodes)
                        +len(tb.nodes),
                        "| Elapsed:",
                        round(elapsed,2),"s",
                        flush=True
                    )

        if path is None:

            result["status"] = (
                "TRANSPORT_PATH_NOT_FOUND"
            )

        else:

            assert np.allclose(
                path[0],q_start
            )

            assert np.allclose(
                path[-1],q_goal
            )

            # Validate the complete path again
            # at a finer resolution.

            print("\\n===== FINAL PATH VALIDATION =====")

            valid = True

            for i in range(
                1,len(path)
            ):

                if not edge_valid(
                    path[i-1],
                    path[i],
                    FINAL_STEP
                ):

                    valid = False

                    print(
                        "Segment",i,"FAILED"
                    )

                    break

            result["dense_path_validated"] = (
                bool(valid)
            )

            if not valid:

                result["status"] = (
                    "DENSE_PATH_FAILED"
                )

                np.savez_compressed(
                    OUT/"rejected_candidate.npz",
                    q_rad=path
                )

            else:

                result["status"] = (
                    "TRANSPORT_PATH_SUCCESS"
                )

                result["waypoints"] = len(path)

                result["joint_path_length_rad"] = (
                    float(
                        np.linalg.norm(
                            np.diff(path,axis=0),
                            axis=1
                        ).sum()
                    )
                )

                np.savez_compressed(
                    OUT/"path.npz",
                    q_rad=path
                )

    result["planning_wall_time_s"] = (
        time.perf_counter()-planning_start
    )

    result.update(stats)

    result["frequent_blockers"] = [
        {
            "pair":key,
            "count":int(count)
        }
        for key,count in
        failure_counts.most_common(10)
    ]

    (OUT/"summary.json").write_text(
        json.dumps(result,indent=2)
    )

    print("\\n===== TRANSPORT RESULT =====")

    print(
        json.dumps(result,indent=2)
    )

'''

source = (
    source[:start]
    +replacement
    +source[end:]
)

filename = Path(
    "harvest_transport_T1.py"
)

filename.write_text(source)

print("Generated:",filename)
