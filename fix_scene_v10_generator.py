from pathlib import Path

path = Path("generate_scene_v10.py")

source = path.read_text()

old = '''assert old in source, "Support tie source not matched"

source = source.replace(old,new,1)'''

replacement = '''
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
    new.rstrip()+"\\\\n"
]

source = "".join(lines)
'''

assert old in source, (
    "Generator patch location not found"
)

backup = Path(
    "generate_scene_v10_before_fix.py"
)

backup.write_text(source)

source = source.replace(
    old,replacement,1
)

compile(source,str(path),"exec")

path.write_text(source)

print("Generator fixed successfully")
