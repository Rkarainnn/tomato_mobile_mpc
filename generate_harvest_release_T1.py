from pathlib import Path

source = Path(
    "harvest_transport_T1.py"
).read_text()

source = source.replace(
    'OUT = R/"harvest_transport_rrt/T1"',
    'OUT = R/"harvest_release/T1"'
)

start = source.index(
    "    start_bad = transport_violations("
)

prefix = source[:start]

body = r'''
    # ============================================
    # VIRTUAL RELEASE AND BASKET STATE UPDATE
    # ============================================

    transport_dir = R/"harvest_transport_nmpc/T1"

    summary = json.loads(
        (transport_dir/"summary.json").read_text()
    )

    assert summary["status"] == (
        "TRANSPORT_NMPC_SUCCESS"
    )

    with np.load(
        transport_dir/"trajectory.npz"
    ) as data:

        q_final = data["q_rad"][-1].copy()

        u_final = data["u_rad_s"][-1].copy()

    assert np.max(np.abs(u_final)) < 0.01

    assert np.max(
        np.abs(q_final-q_goal)
    ) < 1e-6

    validator.set_q(q_final)

    final_bad = transport_violations(q_final)

    assert not final_bad

    parts = get_parts(q_final)

    arm_parts = parts[:9]
    payload = parts[9:]

    assert len(payload) == 8

    basket_xy = np.asarray(
        basket_config["position_m"]
        if "position_m" in basket_config
        else np.asarray(tcp(q_goal)).reshape(3)
    ).reshape(-1)[:2]

    rim_z = float(basket.top_z)
    bottom_z = float(basket.bottom_z)

    inner_half = 0.125-0.005

    def bounds(parts):

        lows = []
        highs = []

        for name,a,b,r in parts:

            lows.append(
                np.minimum(a,b)-r
            )

            highs.append(
                np.maximum(a,b)+r
            )

        return (
            np.min(lows,axis=0),
            np.max(highs,axis=0)
        )

    low,high = bounds(payload)

    opening_low = basket_xy-inner_half
    opening_high = basket_xy+inner_half

    inside_opening = bool(
        np.all(low[:2]>=opening_low)
        and np.all(high[:2]<=opening_high)
    )

    above_rim = float(low[2]-rim_z)

    print("\n===== RELEASE INITIAL CHECK =====")

    print("Payload parts:",len(payload))

    print("Basket XY:",basket_xy.tolist())

    print("Inside opening:",inside_opening)

    print(
        "Payload bottom above rim:",
        round(above_rim*1000,3),"mm"
    )

    print(
        "Final joint velocity:",
        float(np.max(np.abs(u_final)))
    )

    # Leave 1 mm above basket bottom in
    # this geometric virtual placement test.

    FINAL_BOTTOM_GAP = 0.001

    final_bottom = (
        bottom_z+FINAL_BOTTOM_GAP
    )

    drop_distance = float(
        low[2]-final_bottom
    )

    assert drop_distance>=0

    basket_items = [
        item for item in items
        if "basket" in item["id"].lower()
    ]

    assert len(basket_items)==5, (
        "Basket obstacle IDs:",
        [x["id"] for x in basket_items]
    )

    nonbasket_items = [
        item for item in items
        if "basket" not in item["id"].lower()
    ]

    def shifted_payload(z):

        shift = np.array([0.,0.,-z])

        return [
            (name,a+shift,b+shift,r)
            for name,a,b,r in payload
        ]

    def arm_distance(a,b,r,arm_part):

        name,aa,bb,rr = arm_part

        obstacle = {
            "kind":"rigid",
            "parameters":np.r_[aa,bb,rr]
        }

        return distance(
            a,b,r,obstacle
        )

    # Tool contact is permitted only as a
    # separating release interface.

    tool_part = arm_parts[7]

    previous_tool = {
        name:arm_distance(a,b,r,tool_part)
        for name,a,b,r in payload
    }

    def validate_release(parts,previous_tool):

        low,high = bounds(parts)

        if (
            np.any(low[:2]<opening_low-1e-9)
            or np.any(high[:2]>opening_high+1e-9)
        ):

            return False,"BASKET_WALL",None

        if low[2]<final_bottom-1e-9:

            return False,"BASKET_BOTTOM",None

        tool_clearance = {}

        for name,a,b,r in parts:

            lo = np.minimum(a,b)-r
            hi = np.maximum(a,b)+r

            # All non-basket obstacles retain
            # the original 20 mm margin.

            for item in nonbasket_items:

                broad = np.linalg.norm(
                    np.maximum(
                        np.maximum(
                            np.asarray(
                                item["lower"]
                            )-hi,
                            lo-np.asarray(
                                item["upper"]
                            )
                        ),0
                    )
                )

                if broad>MARGIN+0.001:
                    continue

                d = distance(
                    a,b,r,item
                )

                if d<MARGIN-1e-6:

                    return False,{
                        "pair":name+":"+item["id"],
                        "distance_mm":float(d*1000)
                    },None

            for j,arm_part in enumerate(arm_parts):

                d = arm_distance(
                    a,b,r,arm_part
                )

                if j==7:

                    required = min(
                        previous_tool[name],
                        0.003
                    )

                    if d<required-1e-6:

                        return False,{
                            "pair":name+":TOOL",
                            "distance_mm":float(d*1000),
                            "required_mm":
                                float(required*1000)
                        },None

                    tool_clearance[name] = float(d)

                elif d<0.003-1e-6:

                    return False,{
                        "pair":name+":"+arm_part[0],
                        "distance_mm":float(d*1000)
                    },None

        return True,None,tool_clearance

    # Check the complete vertical release path
    # at a maximum interval of 1 mm.

    n = max(
        1,int(np.ceil(drop_distance/0.001))
    )

    status = "VIRTUAL_RELEASE_SUCCESS"

    failure = None

    checked = 0

    accepted = []

    if not inside_opening or above_rim<0:

        status = "RELEASE_START_BLOCKED"

    else:

        print("\n===== RELEASE SWEEP =====")

        for z in np.linspace(
            0,drop_distance,n+1
        ):

            moved = shifted_payload(z)

            valid,reason,new_tool = (
                validate_release(
                    moved,previous_tool
                )
            )

            checked += 1

            if not valid:

                status = "RELEASE_PATH_BLOCKED"

                failure = {
                    "drop_mm":float(z*1000),
                    "reason":reason
                }

                break

            accepted.append(float(z))

            previous_tool = new_tool

    placed = shifted_payload(drop_distance)

    placed_low,placed_high = bounds(placed)

    if status=="VIRTUAL_RELEASE_SUCCESS":

        if min(previous_tool.values())<0.003:

            status = "TOOL_NOT_SEPARATED"

    released = bool(
        status=="VIRTUAL_RELEASE_SUCCESS"
    )

    fruit_center = next(
        (a+b)/2
        for name,a,b,r in placed
        if name=="fruit"
    )

    print("\n===== VIRTUAL RELEASE RESULT =====")

    result = {
        "target":"T1",
        "status":status,
        "inside_basket_opening":inside_opening,
        "initial_above_rim_mm":above_rim*1000,
        "vertical_release_distance_mm":
            drop_distance*1000,
        "release_samples_checked":checked,
        "final_fruit_center_m":
            fruit_center.tolist() if released else None,
        "final_payload_lower_m":
            placed_low.tolist() if released else None,
        "final_payload_upper_m":
            placed_high.tolist() if released else None,
        "robot_joint_state_rad":q_final.tolist(),
        "robot_moved_during_release":False,
        "fruit_released":released,
        "physical_release_validated":False,
        "failure":failure
    }

    if released:

        # Store the placed object in the
        # robot-base coordinate frame.

        placed_geometry = []

        for name,a,b,r in placed:

            placed_geometry.append({
                "name":name,
                "a_m":a.tolist(),
                "b_m":b.tolist(),
                "radius_m":float(r)
            })

        task_state = {
            "current_state":"NEXT_TARGET",
            "completed_targets":["T1"],
            "remaining_targets":["T2","T3","T4"],
            "attached_payload":None,
            "current_q_rad":q_final.tolist(),
            "basket_contents":[{
                "target":"T1",
                "coordinate_frame":"robot_base",
                "parts":placed_geometry
            }]
        }

        (OUT/"task_state.json").write_text(
            json.dumps(task_state,indent=2)
        )

    np.savez_compressed(
        OUT/"release_path.npz",
        downward_displacement_m=
            np.asarray(accepted),
        q_rad=q_final
    )

    (OUT/"summary.json").write_text(
        json.dumps(result,indent=2)
    )

    print(json.dumps(result,indent=2))

finally:
    p.disconnect()
'''

filename = Path(
    "harvest_release_T1.py"
)

filename.write_text(prefix+body)

print("Generated:",filename)
