"""As2 sport mode — stand, walk, switch gait, greet.

The As2 answers Go2-style api_ids on `rt/api/sport/request`, but with its own
numbering (AS2_SPORT_CMD) and its own FSM (AS2_FSM). Two things differ from
Go2:

  * `Move` lasts about one second per call, so keep resending it (~10 Hz)
    for as long as you want the robot to walk.
  * Gestures and dances answer when they FINISH (Dance2 after ~39 s), and a
    call the current state does not allow answers -1.

The robot reports its state as `mode` on `rt/sportmodestate`; this example
prints every change so each call below is confirmed.
"""

import asyncio
import logging
import os
import sys

from unitree_webrtc_connect.webrtc_driver import UnitreeWebRTCConnection, WebRTCConnectionMethod
from unitree_webrtc_connect.constants import RTC_TOPIC, AS2_SPORT_CMD, AS2_GAIT, AS2_FSM

logging.basicConfig(level=logging.FATAL)

ROBOT_IP = os.environ.get("UNITREE_ROBOT_IP", "192.168.12.1")
# As2 always speaks data2=3, so the per-device key is required on the LAN.
# Fetch with `unitree-fetch-aes-key --device-type As2`.
AES_128_KEY = os.environ.get("UNITREE_AES_128_KEY")

FSM_NAME = {v: k for k, v in AS2_FSM.items()}
last_mode = None


def on_sportmodestate(message):
    global last_mode
    mode = message.get("data", {}).get("mode")
    if mode is not None and mode != last_mode:
        last_mode = mode
        print(f"  [robot] mode={mode} ({FSM_NAME.get(mode, 'unknown')})")


async def sport(conn, name, parameter=None):
    body = {"api_id": AS2_SPORT_CMD[name]}
    if parameter is not None:
        body["parameter"] = parameter
    response = await conn.datachannel.pub_sub.publish_request_new(RTC_TOPIC["SPORT_MOD"], body)
    code = response.get("data", {}).get("header", {}).get("status", {}).get("code", -1)
    print(f"  -> {name}: code={code}")
    return code


async def main():
    print("WARNING: Ensure there is clear space around the robot.")
    await asyncio.to_thread(input, "Press Enter to continue...")

    conn = UnitreeWebRTCConnection(
        WebRTCConnectionMethod.LocalSTA, ip=ROBOT_IP, aes_128_key=AES_128_KEY, device_type="As2",
    )
    # conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalAP, aes_128_key=AES_128_KEY, device_type="As2")
    # conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalSTA, serialNumber="E39N1000XXXXXXXX",
    #                                aes_128_key=AES_128_KEY, device_type="As2")
    await conn.connect()
    conn.datachannel.pub_sub.subscribe(RTC_TOPIC["LF_SPORT_MOD_STATE"], on_sportmodestate)
    await asyncio.sleep(1)

    print("Stand up (no-op when already standing)")
    await sport(conn, "StandUp")
    await asyncio.sleep(3)

    print("Walk forward for 2 s at 0.5 m/s")
    for _ in range(20):                       # each Move lasts ~1 s: resend at 10 Hz
        await sport(conn, "Move", {"x": 0.5, "y": 0.0, "z": 0.0})
        await asyncio.sleep(0.1)
    await sport(conn, "StopMove")

    print("Run gait, then back to walking")
    await sport(conn, "SwitchGait", {"data": AS2_GAIT["Run"]})
    await asyncio.sleep(2)
    await sport(conn, "BalanceStand")

    print("Greeting (returns when the gesture is finished)")
    await sport(conn, "Greeting")

    await asyncio.sleep(1)
    await conn.disconnect()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExiting")
        sys.exit(0)
