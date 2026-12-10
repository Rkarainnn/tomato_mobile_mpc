from pathlib import Path
import ast

original = Path("tm5_greenhouse_scene.py")

source = original.read_text()

tree = ast.parse(source)

# Extract fruit locations directly from
# the original target generator.

targets_function = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "create_targets"
)

variables = {}
targets = []

for node in targets_function.body:

    if isinstance(node, ast.Assign):

        try:
            value = ast.literal_eval(node.value)
        except Exception:
            continue

        for name in node.targets:

            if isinstance(name, ast.Name):
                variables[name.id] = value

    if isinstance(node, ast.Expr):

        call = node.value

        if not isinstance(call, ast.Call):
            continue

        if not isinstance(call.func, ast.Name):
            continue

        if call.func.id != "attach":
            continue

        arg = call.args[0]

        if isinstance(arg, ast.Name):
            center = variables[arg.id]
        else:
            center = ast.literal_eval(arg)

        radius = ast.literal_eval(call.args[1])

        targets.append((center,radius))

assert targets, "No fruit definitions found"

# Change support tie generation.
# Keep the structural steel wires unchanged.

old = '''    # Connection to horizontal support wires
    for z in [0.46, 0.81]:
        a = trunk(y, z)
        b = np.array([
            FRAME_X,
            y,
            z
        ])
        rod(
            a,
            b,
            0.001,
            TRAINING_LINE
        )'''

new = '''    # Fruit-aware support tie generation
    for z in [0.46, 0.81]:

        b = np.array([FRAME_X, y, z])

        found = False

        for offset in [
            0.0, 0.03, -0.03,
            0.06, -0.06,
            0.09, -0.09,
            0.12, -0.12,
            0.15, -0.15
        ]:

            a = trunk(y, z+offset)

            if fruit_safe_segment(a,b,0.001):

                rod(a,b,0.001,TRAINING_LINE)

                SCENE_V10_STATS["ties_created"] += 1

                if abs(offset)>1e-9:

                    SCENE_V10_STATS["ties_adjusted"] += 1

                found = True
                break

        if not found:

            SCENE_V10_STATS["ties_skipped"] += 1'''


# Locate the support tie loop using AST.

plant_node = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "plant"
)

matches = []

for node in ast.walk(plant_node):

    if not isinstance(node, ast.For):
        continue

    try:
        values = ast.literal_eval(node.iter)
    except Exception:
        continue

    if values != [0.46, 0.81]:
        continue

    segment = ast.get_source_segment(
        source, node
    )

    if (
        segment
        and "FRAME_X" in segment
        and "TRAINING_LINE" in segment
    ):
        matches.append(node)

assert len(matches)==1, (
    "Expected one support tie loop, found "
    +str(len(matches))
)

node = matches[0]

lines = source.splitlines(keepends=True)

begin = node.lineno-1
end = node.end_lineno

print("Support tie loop found:")
print("Lines:",begin+1,"to",end)
print("".join(lines[begin:end]))

lines[begin:end] = [
    new.rstrip()+"\n"
]

source = "".join(lines)


# Insert new generation rules immediately
# before the scene builder.

anchor = "def scene():"

assert source.count(anchor)==1

rules = '''
# =====================================================
# V10: FRUIT-AWARE PLANT GENERATION
# =====================================================

FRUIT_LAYOUT_V10 = TARGET_DATA

FRUIT_GENERATION_GAP = 0.003

SCENE_V10_STATS = {
    "ties_created":0,
    "ties_adjusted":0,
    "ties_skipped":0,
    "rods_checked":0,
    "rods_rejected":0,
    "leaves_checked":0,
    "leaves_rejected":0
}


def fruit_safe_segment(a,b,radius):

    for center,r in FRUIT_LAYOUT_V10:

        center = np.asarray(center,float)

        required = (
            1.05*r
            +radius
            +FRUIT_GENERATION_GAP
        )

        distance = point_segment(
            center,a,b
        )

        if distance < required:
            return False

    return True


_original_rod_v10 = rod


def rod(a,b,radius,color=STEM,rigid=False):

    import sys

    caller = sys._getframe(1).f_code.co_name

    # Preserve the actual fruit attachment.
    # Reject inconsistent structural geometry.

    if caller not in ("tomato","attach"):

        SCENE_V10_STATS["rods_checked"] += 1

        if not fruit_safe_segment(a,b,radius):

            if rigid:

                raise RuntimeError(
                    "Rigid structure intersects fruit"
                )

            SCENE_V10_STATS["rods_rejected"] += 1

            return None

    return _original_rod_v10(
        a,b,radius,color,rigid
    )


_original_leaflet_v10 = leaflet


def leaflet(
    base,
    direction,
    side,
    length=0.10,
    width=0.055,
    droop=0.008
):

    global mesh

    original_mesh = mesh

    created = []

    start_count = len(LEAF_REGIONS)

    # Capture the exact generated meshes,
    # without changing their random shape.

    captured = []

    def capture_mesh(
        vertices,
        faces,
        color,
        specular=(0.06,0.08,0.04)
    ):

        vertices = np.asarray(
            vertices,float
        )

        faces = np.asarray(
            faces,int
        ).reshape(-1,3)

        captured.append((
            vertices.copy(),
            faces.copy()
        ))

        body = original_mesh(
            vertices,faces,color,specular
        )

        created.append(body)

        return body

    mesh = capture_mesh

    try:

        result = _original_leaflet_v10(
            base,
            direction,
            side,
            length,
            width,
            droop
        )

    finally:

        mesh = original_mesh

    SCENE_V10_STATS["leaves_checked"] += 1

    valid = True

    # Conservative triangle-centre bound:
    # if the triangle bounding sphere is
    # separated from every fruit, it is safe.

    for vertices,faces in captured:

        tri = vertices[faces]

        mid = tri.mean(axis=1)

        extent = np.linalg.norm(
            tri-mid[:,None,:],
            axis=2
        ).max(axis=1)

        for center,r in FRUIT_LAYOUT_V10:

            center = np.asarray(center)

            d = np.linalg.norm(
                mid-center,
                axis=1
            )

            if np.any(
                d-extent
                <1.05*r+FRUIT_GENERATION_GAP
            ):

                valid = False
                break

        if not valid:
            break

    if not valid:

        for body in created:
            p.removeBody(body)

        del LEAF_REGIONS[start_count:]

        SCENE_V10_STATS["leaves_rejected"] += 1

        return None

    return result


'''

rules = rules.replace(
    "TARGET_DATA",
    repr(targets)
)

source = source.replace(
    anchor,
    rules+anchor,
    1
)

source = source.replace(
    "def scene():",
    '''def scene():

    for key in SCENE_V10_STATS:
        SCENE_V10_STATS[key] = 0''',
    1
)

output = Path("tm5_greenhouse_scene_v10.py")

compile(source,str(output),"exec")

output.write_text(source)

print("Generated:",output)
print("Detected fruit layout:",targets)
