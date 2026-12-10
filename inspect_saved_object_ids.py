from pathlib import Path
import numpy as np

root = Path(
    "results/active_scan_v2/"
    "scan_20261209_170537"
)

main = (
    root/"tomato_model_13_views/"
    "semantic_map.npz"
)

print("===== FUSED MAP =====")

with np.load(main) as data:

    for key in data.files:

        print(
            key,
            data[key].shape,
            data[key].dtype
        )

print("\n===== SAVED OBJECT ID DATA =====")

found = 0

for path in sorted(root.rglob("*.npz")):

    with np.load(path) as data:

        if "object_ids" not in data.files:
            continue

        ids = data["object_ids"]

        print(
            path.relative_to(root),
            "| Points:",ids.size
        )

        found += 1

print("\nFiles with object IDs:",found)

if found:
    print("Object ID recovery: POSSIBLE")
else:
    print("Object ID recovery: NOT AVAILABLE")
