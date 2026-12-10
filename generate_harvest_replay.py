from pathlib import Path
import re

source = Path(
    "harvest_release_T1.py"
).read_text()

anchor = "    # VIRTUAL RELEASE AND BASKET STATE UPDATE"

end = source.index(anchor)

prefix = source[:end]

prefix, count = re.subn(
    r'p\.connect\(\s*p\.DIRECT\s*\)',
    '''p.connect(
    p.GUI,
    options="--background_color_red=0.90 "
            "--background_color_green=0.92 "
            "--background_color_blue=0.94"
)''',
    prefix
)

assert count == 1, "GUI connection not replaced"

prefix = prefix.replace(
    'OUT = R/"harvest_release/T1"',
    'OUT = R/"harvest_replay/T1"'
)

body = r'''
    import time
    import argparse
    from types import SimpleNamespace

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--speed",type=float,default=0.5
    )

    parser.add_argument(
        "--fps",type=int,default=30
    )

    args = parser.parse_args()

    assert args.speed > 0
    assert args.fps > 0

    p.configureDebugVisualizer(
        p.COV_ENABLE_GUI,0
    )

    p.configureDebugVisualizer(
        p.COV_ENABLE_SHADOWS,1
    )

    p.setRealTimeSimulation(0)

    scene.setup_camera(
        SimpleNamespace(
            yaw=-145,
            pitch=-15,
            distance=1.35
        )
    )

    def load_motion(filename):

        with np.load(R/filename) as data:

            q = data["q_rad"].copy()

            if "time_s" in data:
                t = data["time_s"].reshape(-1)
            else:
                t = np.arange(len(q))*0.1

        assert len(q)==len(t)

        return q,t

    approach = load_motion(
        "nmpc_tcp_complete/T1/"
        "rigid_trajectory.npz"
    )

    extraction = load_motion(
        "harvest_extraction_nmpc_v4/T1/"
        "trajectory.npz"
    )

    transport = load_motion(
        "harvest_transport_nmpc/T1/"
        "trajectory.npz"
    )

    with np.load(
        R/"harvest_release/T1/release_path.npz"
    ) as data:

        drop = data[
            "downward_displacement_m"
        ].copy()

    assert np.allclose(
        approach[0][-1],
        extraction[0][0],
        atol=1e-6
    )

    assert np.allclose(
        extraction[0][-1],
        transport[0][0],
        atol=1e-6
    )

    registry = json.loads(
        (
            R/"harvest_object_registry/"
            "registry.json"
        ).read_text()
    )["A"]

    fruit_ids = [
        int(registry["fruit_id"]),
        int(registry["calyx_id"]),
        int(registry["stem_id"])
    ]

    current_ids = {
        p.getBodyUniqueId(i)
        for i in range(p.getNumBodies())
    }

    assert set(fruit_ids).issubset(current_ids)

    original_poses = {
        i:p.getBasePositionAndOrientation(i)
        for i in fruit_ids
    }

    attached = {}

    label_id = -1

    def stage(text):

        global label_id

        print(text,flush=True)

        label_id = p.addUserDebugText(
            text,
            [0.25,0,1.25],
            textColorRGB=[0.12,0.15,0.19],
            textSize=1.7,
            replaceItemUniqueId=label_id
        )

    def flange_pose():

        state = p.getLinkState(
            robot,flange,
            computeForwardKinematics=True
        )

        return state[4],state[5]

    def attach():

        pos,orn = flange_pose()

        inv_pos,inv_orn = p.invertTransform(
            pos,orn
        )

        for i in fruit_ids:

            bp,bq = original_poses[i]

            attached[i] = p.multiplyTransforms(
                inv_pos,inv_orn,bp,bq
            )

    def update_payload():

        pos,orn = flange_pose()

        for i,(lp,lq) in attached.items():

            wp,wq = p.multiplyTransforms(
                pos,orn,lp,lq
            )

            p.resetBasePositionAndOrientation(
                i,wp,wq
            )

    def set_robot(q):

        validator.set_q(q)

        update_payload()

        if hasattr(scene,"update_robot_logos"):
            scene.update_robot_logos()

    def play(motion):

        q,t = motion

        duration = float(t[-1]-t[0])

        frames = max(
            2,int(
                duration*args.fps/args.speed
            )+1
        )

        for now in np.linspace(
            t[0],t[-1],frames
        ):

            sample = np.array([
                np.interp(now,t,q[:,j])
                for j in range(6)
            ])

            set_robot(sample)

            time.sleep(1/args.fps)

    set_robot(approach[0][0])

    stage("T1 - APPROACH NMPC")

    time.sleep(1)

    play(approach)

    stage("T1 - VIRTUAL GRASP")

    attach()

    time.sleep(0.5)

    stage("T1 - EXTRACTION NMPC")

    play(extraction)

    stage("T1 - TRANSPORT NMPC")

    play(transport)

    stage("T1 - VIRTUAL RELEASE")

    released_poses = {
        i:p.getBasePositionAndOrientation(i)
        for i in fruit_ids
    }

    attached.clear()

    for z in drop:

        for i,(pos,orn) in released_poses.items():

            new_pos = np.asarray(pos)-[
                0,0,z
            ]

            p.resetBasePositionAndOrientation(
                i,new_pos.tolist(),orn
            )

        time.sleep(1/args.fps)

    stage("T1 - COMPLETED")

    print(
        "Replay complete. Close GUI or press Ctrl+C."
    )

    while p.isConnected():

        time.sleep(0.1)

finally:
    if p.isConnected():
        p.disconnect()
'''

Path("harvest_replay_T1.py").write_text(
    prefix+body
)

print("Generated harvest_replay_T1.py")
