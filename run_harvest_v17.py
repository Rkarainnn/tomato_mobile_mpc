import os
import json
import shutil
import subprocess
import sys

from pathlib import Path


root = Path(
    "results/active_scan_v11/"
    "scan_20261210_154223"
)

previous = root/"planning_v16_rgbd"

out = root/"planning_v17_rgbd"

out.mkdir(
    parents=True,
    exist_ok=True
)

results = json.loads(
    (previous/"summary.json").read_text()
)

saved = {}

for tid,row in results.items():

    if row["status"] != (
        "PICK_AND_EXTRACTION_CANDIDATE"
    ):
        continue

    source = previous/f"{tid}_extraction.npz"

    if source.exists():

        shutil.copy2(
            source,out/source.name
        )

        saved[tid] = row
        saved[tid]["cut_alpha"] = 1.0
        saved[tid]["source_model"] = "V16_preserved"

(out/"summary.json").write_text(
    json.dumps(saved,indent=2)
)

source = Path(
    "plan_harvest_v16.py"
).read_text()

source = source.replace(
    "from harvesting.environment_v16 import EnvironmentV16 as EnvironmentV13",
    "from harvesting.adaptive_cut_v17 import AdaptiveEnvironmentV17 as EnvironmentV13"
)

source = source.replace(
    "from harvesting.payload_v16 import PayloadBuilderV16 as PayloadBuilderV13",
    "from harvesting.adaptive_cut_v17 import AdaptivePayloadV17 as PayloadBuilderV13"
)

source = source.replace(
    'OUT = ROOT/"planning_v16_rgbd"',
    'OUT = ROOT/"planning_v17_rgbd"'
)

source = source.replace(
    "V16 HARVEST PLANNING RESULT",
    "V17 HARVEST PLANNING RESULT"
)

path = Path("plan_harvest_v17.py")

compile(source,str(path),"exec")

path.write_text(source)


for alpha in [0.6,0.35]:

    print(
        "\n===== ADAPTIVE CUT SEARCH =====",
        flush=True
    )

    print(
        "Cut ratio:",alpha,
        flush=True
    )

    env = dict(os.environ)

    env["CUT_ALPHA"] = str(alpha)

    process = subprocess.run(
        [sys.executable,"-u",str(path)],
        env=env
    )

    if process.returncode!=0:

        print("Planner execution failed")

        sys.exit(process.returncode)

    results = json.loads(
        (out/"summary.json").read_text()
    )

    for tid,row in results.items():

        if row["status"]==(
            "PICK_AND_EXTRACTION_CANDIDATE"
        ):

            if "cut_alpha" not in row:

                row["cut_alpha"] = alpha
                row["source_model"] = "V17"

    (out/"summary.json").write_text(
        json.dumps(results,indent=2)
    )

    shutil.copy2(
        out/"summary.json",
        out/f"summary_alpha_{alpha}.json"
    )

    completed = [
        tid for tid,row in results.items()

        if row["status"]==
        "PICK_AND_EXTRACTION_CANDIDATE"
    ]

    print(
        "Completed candidates:",
        completed,
        flush=True
    )

    if len(completed)==4:
        break


print("\n===== V17 FINAL RESULT =====")

for tid,row in results.items():

    print(
        tid,
        "|",row["status"],
        "| Cut alpha:",
        row.get("cut_alpha"),
        "| Strategy:",
        (row.get("selected") or {})
        .get("strategy")
    )

print("Output:",out)
