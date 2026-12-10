from pathlib import Path

source = Path(
    "harvest_extraction_T1_v2.py"
).read_text()

source = source.replace(
    "import harvest_environment_update as update",
    "import harvest_local_rod_model as update"
)

start = source.index(
    "items = []"
)

end = source.index(
    "# Add basket walls"
)

replacement = '''
items = []

rod_radius = None

for item in db.items:

    item = dict(item)

    if item["id"] == f"LOCAL_ROD_{cut_id}":

        item["id"] = "CUT_BRANCH"
        item["category"] = "cut_interface"

        rod_radius = float(
            np.asarray(
                item["parameters"]
            ).reshape(-1)[6]
        )

    items.append(item)

assert rod_radius is not None

def segment_distance(pts,a,b):

    ab = b-a

    t = np.clip(
        (pts-a)@ab/max(ab@ab,1e-12),
        0,1
    )

    return np.linalg.norm(
        pts-a-t[...,None]*ab,
        axis=-1
    )

'''

source = (
    source[:start]
    +replacement
    +source[end:]
)

source = source.replace(
    'OUT = R/"harvest_extraction_v2/T1"',
    'OUT = R/"harvest_extraction_v3/T1"'
)

Path(
    "harvest_extraction_T1_v3.py"
).write_text(source)

print("Generated harvest_extraction_T1_v3.py")
