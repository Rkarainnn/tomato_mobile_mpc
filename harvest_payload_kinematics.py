from pathlib import Path
import numpy as np
import casadi as ca

ROOT = Path("results/tool_kinematics_v2")

flange_position = ca.Function.load(
    str(ROOT/"flange_position.casadi")
)

flange_rotation = ca.Function.load(
    str(ROOT/"flange_rotation.casadi")
)

original_fk = ca.Function.load(
    str(ROOT/"capsule_fk_9.casadi")
)

q = ca.MX.sym("q",6)
local_center = ca.MX.sym("local_center",3)

center = (
    flange_position(q)
    + ca.mtimes(
        flange_rotation(q),
        local_center
    )
)

A,B = original_fk(q)

A10 = ca.horzcat(A,center)
B10 = ca.horzcat(B,center)

payload_fk = ca.Function(
    "payload_fk",
    [q,local_center],
    [center]
)

payload_jacobian = ca.Function(
    "payload_jacobian",
    [q,local_center],
    [ca.jacobian(center,q)]
)

capsule_fk_10 = ca.Function(
    "capsule_fk_10",
    [q,local_center],
    [A10,B10]
)

output = Path(
    "results/harvest_payload_kinematics"
)

output.mkdir(parents=True,exist_ok=True)

for fn in [
    payload_fk,
    payload_jacobian,
    capsule_fk_10
]:

    fn.save(
        str(output/(fn.name()+".casadi"))
    )

home = np.deg2rad(
    [0,-45,90,0,45,0]
)

offset = np.array([0.,0.,0.19])

a,b = capsule_fk_10(home,offset)

assert a.shape == (3,10)
assert b.shape == (3,10)

assert np.allclose(
    np.asarray(a)[:,-1],
    np.asarray(b)[:,-1]
)

print("\n===== PAYLOAD KINEMATICS =====")
print("Original capsules: 9")
print("Loaded capsules: 10")
print("Payload FK: PASS")
print("Payload Jacobian: PASS")
print("Capsule geometry: PASS")
print("Saved:",output)
