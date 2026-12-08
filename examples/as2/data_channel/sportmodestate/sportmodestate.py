"""As2 sport mode state — live readout of `rt/sportmodestate`.

`mode` is the FSM id (AS2_FSM), `progress` the running gesture's progress,
`gait_type` the selected gait. Position, velocity and the IMU follow the
Go2 layout.
"""

import asyncio
import logging
import os
import sys

from unitree_webrtc_connect.webrtc_driver import UnitreeWebRTCConnection, WebRTCConnectionMethod
from unitree_webrtc_connect.constants import RTC_TOPIC, AS2_FSM

logging.basicConfig(level=logging.FATAL)

ROBOT_IP = os.environ.get("UNITREE_ROBOT_IP", "192.168.12.1")
AES_128_KEY = os.environ.get("UNITREE_AES_128_KEY")
FSM_NAME = {v: k for k, v in AS2_FSM.items()}


def display(m):
    imu = m.get("imu_state", {})
    sys.stdout.write("\033[H\033[J")
    print("As2 Sport Mode State")
    print("====================")
    print(f"Mode        : {m.get('mode')} ({FSM_NAME.get(m.get('mode'), 'unknown')})")
    print(f"Progress    : {m.get('progress')}")
    print(f"Gait type   : {m.get('gait_type')}")
    print(f"Body height : {m.get('body_height')} m")
    print(f"Position    : {m.get('position')}")
    print(f"Velocity    : {m.get('velocity')}   yaw speed {m.get('yaw_speed')}")
    print(f"Foot force  : {m.get('foot_force')}")
    print("--------------------")
    print(f"IMU rpy     : {imu.get('rpy')}")
    print(f"IMU gyro    : {imu.get('gyroscope')}")
    print(f"IMU accel   : {imu.get('accelerometer')}")
    print(f"IMU temp    : {imu.get('temperature')} C")
    sys.stdout.flush()


async def main():
    conn = UnitreeWebRTCConnection(
        WebRTCConnectionMethod.LocalSTA, ip=ROBOT_IP, aes_128_key=AES_128_KEY, device_type="As2",
    )
    # conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalAP, aes_128_key=AES_128_KEY, device_type="As2")
    await conn.connect()
    conn.datachannel.pub_sub.subscribe(RTC_TOPIC["LF_SPORT_MOD_STATE"], lambda msg: display(msg["data"]))
    await asyncio.sleep(3600)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nProgram interrupted by user")
        sys.exit(0)
