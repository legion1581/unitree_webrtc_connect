"""H2 velocity control — walk a short square with SET_VELOCITY.

SET_VELOCITY (7105) takes {"velocity": [vx, vy, omega], "duration": seconds}
and only works in HybridWalk (601) or PhaseWalk (703). The robot keeps the
velocity for `duration`, then stops. +vx is forward, +vy is left, +omega is
counter-clockwise. This example waits until the robot reports a walking
state before it sends anything.
"""

import asyncio
import logging
import os
import sys

from unitree_webrtc_connect.webrtc_driver import UnitreeWebRTCConnection, WebRTCConnectionMethod
from unitree_webrtc_connect.constants import RTC_TOPIC, H2_LOCO_API, H2_FSM

logging.basicConfig(level=logging.FATAL)

ROBOT_IP = os.environ.get("UNITREE_ROBOT_IP", "192.168.12.1")
AES_128_KEY = os.environ.get("UNITREE_AES_128_KEY")
WALKING = {H2_FSM["HybridWalk"], H2_FSM["PhaseWalk"]}
current = None


def on_sportmodestate(message):
    global current
    current = message.get("data", {}).get("fsm_id", current)


async def velocity(conn, vx, vy, omega, duration):
    await conn.datachannel.pub_sub.publish_request_new(
        RTC_TOPIC["SPORT_MOD"],
        {"api_id": H2_LOCO_API["SET_VELOCITY"],
         "parameter": {"velocity": [vx, vy, omega], "duration": duration}},
    )
    await asyncio.sleep(duration + 0.5)


async def main():
    print("WARNING: the robot will walk. Ensure clear space around it.")
    await asyncio.to_thread(input, "Press Enter to continue...")

    conn = UnitreeWebRTCConnection(
        WebRTCConnectionMethod.LocalSTA, ip=ROBOT_IP, aes_128_key=AES_128_KEY, device_type="H2",
    )
    await conn.connect()
    conn.datachannel.pub_sub.subscribe(RTC_TOPIC["LF_SPORT_MOD_STATE"], on_sportmodestate)

    for _ in range(50):
        if current in WALKING:
            break
        await asyncio.sleep(0.1)
    else:
        print(f"Robot is in fsm_id={current}, not walking. Bring it to HybridWalk (601) first "
              f"(see fsm_mode.py).")
        await conn.disconnect()
        return

    print("forward");  await velocity(conn, 0.4, 0.0, 0.0, 2.0)
    print("left");     await velocity(conn, 0.0, 0.3, 0.0, 2.0)
    print("backward"); await velocity(conn, -0.4, 0.0, 0.0, 2.0)
    print("right");    await velocity(conn, 0.0, -0.3, 0.0, 2.0)
    print("turn");     await velocity(conn, 0.0, 0.0, 0.6, 2.0)
    await conn.disconnect()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExiting")
        sys.exit(0)
