import json
from pathlib import Path

result_path = Path(
    "results/harvest_extraction_v6/T1/summary.json"
)

assert result_path.exists(), (
    "V6 summary not found"
)

result = json.loads(
    result_path.read_text()
)

assert (
    result["status"]=="EXTRACTION_CANDIDATE"
), "V6 extraction has not succeeded"

assert (
    result["remaining_interface_pairs"]==0
), "Interface clearance not recovered"

source = Path(
    "harvest_extraction_nmpc_T1_v3.py"
).read_text()

old_ref = (
    "harvest_extraction_v5/T1/accepted_path.npz"
)

new_ref = (
    "harvest_extraction_v6/T1/accepted_path.npz"
)

assert old_ref in source

source = source.replace(
    old_ref,new_ref,1
)

source = source.replace(
    'OUT = R/"harvest_extraction_nmpc_v3/T1"',
    'OUT = R/"harvest_extraction_nmpc_v4/T1"'
)

filename = Path(
    "harvest_extraction_nmpc_T1_v4.py"
)

filename.write_text(source)

print("V6 reference connected:",filename)
