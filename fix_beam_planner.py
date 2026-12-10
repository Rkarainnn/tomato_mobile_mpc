from pathlib import Path
import re

p = Path("plan_harvest_v17.py")
s = p.read_text()

# Replace import.

s = s.replace(
    "from harvesting.extraction import ExtractionPlanner",
    "from harvesting.extraction_beam import BeamExtractionPlanner"
)

# Replace constructor regardless of whitespace.

s, count = re.subn(
    r"\bExtractionPlanner\s*\(\s*collision\s*,?\s*\)",
    "BeamExtractionPlanner(collision, lower, upper)",
    s
)

print("Planner constructors replaced:", count)

if count == 0:
    raise RuntimeError(
        "No ExtractionPlanner constructor found"
    )

# Expand IK seed diversity.

s = s.replace(
    "for _ in range(1):",
    "for _ in range(5):",
    1
)

anchor = "    for yaw in ["

patch = '''
    previous = results.get(tid,{})
    old = previous.get("best_blocked")

    if old is not None:

        q_old = np.asarray(
            old["q_rad"],float
        )

        seeds.insert(
            0,
            np.clip(
                q_old,
                lower+1e-6,
                upper-1e-6
            )
        )

        for _ in range(4):

            seeds.append(
                np.clip(
                    q_old+rng.uniform(
                        -0.6,0.6,size=6
                    ),
                    lower+1e-6,
                    upper-1e-6
                )
            )

    for _ in range(3):

        seeds.append(
            rng.uniform(
                lower+1e-6,
                upper-1e-6
            )
        )

'''

if anchor not in s:
    raise RuntimeError("Yaw search loop not found")

s = s.replace(
    anchor,
    patch+anchor,
    1
)

s = s.replace(
    "0,-60,60,-75,75,-30,30,-90,90",
    "0,-65,65,-75,75,-45,45,-30,30,-90,90"
)

s = s.replace(
    "40,20,0,-20,-40",
    "40,25,55,10,0,-20,-40"
)

s = s.replace(
    '"q_rad":q.tolist(),',
    '''"q_rad":q.tolist(),
                    "cut_alpha":0.6,''',
    1
)

out = Path(
    "plan_harvest_v17_beam.py"
)

compile(s,str(out),"exec")

out.write_text(s)

print("Beam planner successfully created")
print("File:",out)
