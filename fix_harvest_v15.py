from pathlib import Path
import json
import shutil

# ==========================================
# 1. Local RGB-D geometry refinement
# ==========================================

s = Path(
    "harvesting/environment_v14.py"
).read_text()

s = s.replace(
    "class EnvironmentV14",
    "class EnvironmentV15"
)

s = s.replace(
    '"soft","unclassified"',
    '"soft","unclassified","semi_flexible","tension"'
)

# Keep cut interface capsules unchanged.
# Refine other nearby observed geometry.

s = s.replace(
    'xyz/0.005',
    'xyz/0.003'
)

path = Path(
    "harvesting/environment_v15.py"
)

compile(s,str(path),"exec")
path.write_text(s)

# ==========================================
# 2. Tool-to-leaf proximity
# ==========================================

s = Path(
    "harvesting/collision_v14.py"
).read_text()

s = s.replace(
    "class SemanticCollision",
    "class SemanticCollisionV15"
)

anchor = "        return bad,cut"

assert anchor in s

patch = '''
        # Allow reduced positive clearance
        # for the tool near flexible leaves.
        # Do not allow tool penetration.

        if (
            hasattr(self,"item_by_id")
            and self.strategy in [
                "FLEXIBLE","HYBRID"
            ]
        ):

            for pair,d in list(bad.items()):

                if ":" not in pair:
                    continue

                name,oid = pair.split(":",1)

                item = self.item_by_id.get(
                    oid,{}
                )

                if (
                    name=="robot_7"
                    and item.get("category")=="soft"
                    and d>=0.003
                ):

                    bad.pop(pair,None)

'''

s = s.replace(
    anchor,
    patch+anchor,
    1
)

path = Path(
    "harvesting/collision_v15.py"
)

compile(s,str(path),"exec")
path.write_text(s)

# ==========================================
# 3. Preserve successful candidates
# ==========================================

root = Path(
    "results/active_scan_v11/"
    "scan_20261210_154223"
)

old = root/"planning_v14_rgbd"
new = root/"planning_v15_rgbd"

new.mkdir(
    parents=True,exist_ok=True
)

previous = json.loads(
    (old/"summary.json").read_text()
)

saved = {}

for tid,row in previous.items():

    if row["status"] != (
        "PICK_AND_EXTRACTION_CANDIDATE"
    ):
        continue

    source = old/f"{tid}_extraction.npz"

    if not source.exists():
        continue

    shutil.copy2(
        source,
        new/source.name
    )

    saved[tid] = row

(new/"summary.json").write_text(
    json.dumps(saved,indent=2)
)

print(
    "Preserved targets:",
    list(saved)
)

# ==========================================
# 4. Update planner
# ==========================================

s = Path(
    "plan_harvest_v14.py"
).read_text()

s = s.replace(
    "from harvesting.environment_v14 import EnvironmentV14 as EnvironmentV13",
    "from harvesting.environment_v15 import EnvironmentV15 as EnvironmentV13"
)

s = s.replace(
    "from harvesting.collision_v14 import SemanticCollision",
    "from harvesting.collision_v15 import SemanticCollisionV15 as SemanticCollision"
)

s = s.replace(
    'OUT = ROOT/"planning_v14_rgbd"',
    'OUT = ROOT/"planning_v15_rgbd"'
)

s = s.replace(
    "results = {}",
    '''results = json.loads(
    (OUT/"summary.json").read_text()
)''',
    1
)

anchor = (
    "for tid,target in env.targets.items():"
)

assert anchor in s

s = s.replace(
    anchor,
    anchor+'''

    if tid in results:

        if results[tid]["status"] == (
            "PICK_AND_EXTRACTION_CANDIDATE"
        ):

            print(
                "Reuse completed candidate:",
                tid
            )

            continue
''',
    1
)

s = s.replace(
    "    candidates = []",
    """    candidates = []
    payload_blocked = False""",
    1
)

anchor = "                if bad:\n\n                    rejected"

assert anchor in s

patch = '''
                # Payload/environment collision
                # at the grasp pose is invariant
                # to flange IK configuration.

                payload_names = {
                    part.name
                    for part in payload.parts
                }

                environment_ids = {
                    item["id"]
                    for item in db.items
                }

                invariant = {}

                for pair,value in bad.items():

                    if ":" not in pair:
                        continue

                    name,oid = pair.split(":",1)

                    if (
                        name in payload_names
                        and oid in environment_ids
                    ):

                        invariant[pair] = value

                if invariant:

                    payload_blocked = True

                    best_blocked = row

                    print(
                        "Invariant payload blockers:",
                        len(invariant)
                    )

                    for pair,value in sorted(
                        invariant.items(),
                        key=lambda x:x[1]
                    )[:10]:

                        print(
                            pair,
                            round(value*1000,3),
                            "mm"
                        )

                    break

'''

s = s.replace(
    anchor,
    patch+anchor,
    1
)

s = s.replace(
    "if early_selected is not None:\n                break",
    "if early_selected is not None or payload_blocked:\n                break"
)

s = s.replace(
    "if early_selected is not None:\n            break",
    "if early_selected is not None or payload_blocked:\n            break"
)

s = s.replace(
    "V14 HARVEST PLANNING RESULT",
    "V15 HARVEST PLANNING RESULT"
)

path = Path(
    "plan_harvest_v15.py"
)

compile(s,str(path),"exec")
path.write_text(s)

print("V15 planner created")
