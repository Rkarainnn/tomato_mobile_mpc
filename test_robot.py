import pybullet as p
import pybullet_data
import time
from pathlib import Path

# 尋找 TM5-900 URDF
root = Path.home() / "tm5_slam"

models = list(root.rglob("tm5-900_fixed.urdf"))

if not models:
    print("找不到 TM5-900 PyBullet URDF")
    raise SystemExit

urdf = models[0]
print("URDF:", urdf)

# 啟動模擬
p.connect(p.GUI)
p.setAdditionalSearchPath(
    pybullet_data.getDataPath()
)

p.setGravity(0, 0, -9.81)
p.setTimeStep(1 / 240)

p.loadURDF("plane.urdf")

# 載入機械手臂
robot = p.loadURDF(
    str(urdf),
    basePosition=[0, 0, 0],
    useFixedBase=True
)

# 設定相機角度
p.resetDebugVisualizerCamera(
    cameraDistance=1.8,
    cameraYaw=45,
    cameraPitch=-25,
    cameraTargetPosition=[0, 0, 0.5]
)

# 顯示關節資料
sliders = {}

for i in range(p.getNumJoints(robot)):

    info = p.getJointInfo(robot, i)
    name = info[1].decode()

    print(i, name, info[2])

    if info[2] == p.JOINT_REVOLUTE:

        lower = info[8]
        upper = info[9]

        if lower >= upper:
            lower = -3.14
            upper = 3.14

        initial = max(lower, min(0, upper))

        sliders[i] = p.addUserDebugParameter(
            name, lower, upper, initial
        )

# 使用滑桿控制手臂
try:
    while p.isConnected():

        for joint, slider in sliders.items():

            target = p.readUserDebugParameter(slider)

            p.setJointMotorControl2(
                robot,
                joint,
                p.POSITION_CONTROL,
                targetPosition=target,
                force=150,
                maxVelocity=0.5
            )

        p.stepSimulation()
        time.sleep(1 / 240)

except KeyboardInterrupt:
    pass

finally:
    if p.isConnected():
        p.disconnect()