"""H2 FSM states — every state switchable from an interactive menu.

H2 is driven through one api: SET_FSM_ID (7101) on `rt/api/sport/request`,
parameter {"data": <fsm_id>}. The robot reports the state it is actually in
as `fsm_id` on `rt/lf/sportmodestate`, which this example subscribes to and
prints. SET_FSM_ID always answers 0, so the reported state is the only
confirmation.

From power-on the sequence is Passive (1) -> FixStand (4) -> HybridWalk
(601). Passive, Protection, Sit and FixStand have no balance control: keep
the robot on its support until it is in a walking state, then lower it.

Three walking controllers exist: HybridWalk (601) and PhaseWalk (703) follow
SET_VELOCITY (see move.py); WalkNew (701) follows the remote sticks only.
Arm gestures run in PhaseWalk (see arm_actions.py). Mimic dances are
SET_FSM_ID(H2_MIMIC_BASE + motion id); the robot then reports 550.
"""

import asyncio
import logging
import os
import sys

from unitree_webrtc_connect.webrtc_driver import UnitreeWebRTCConnection, WebRTCConnectionMethod
from unitree_webrtc_connect.constants import RTC_TOPIC, H2_LOCO_API, H2_FSM

logging.basicConfig(level=logging.FATAL)

ROBOT_IP = os.environ.get("UNITREE_ROBOT_IP", "192.168.12.1")
# H2 always speaks data2=3, so the per-device key is required on the LAN.
# Fetch with `unitree-fetch-aes-key --device-type H2`.
AES_128_KEY = os.environ.get("UNITREE_AES_128_KEY")

MENU = [
    ("Passive",     "   1  Damping — accepted from every state (the stop)"),
    ("FixStand",    "   4  Fixed standing pose, no balance: robot on its support"),
    ("HybridWalk",  " 601  Walking controller, follows SET_VELOCITY"),
    ("PhaseWalk",   " 703  Walking controller, SET_VELOCITY + arm gestures"),
    ("WalkNew",     " 701  Walking controller, remote sticks only"),
    ("GetUp",       " 802  Get up from the floor (ends in HybridWalk)"),
    ("LieDown",     " 803  Lie down"),
    ("Sit",         "   3  Fixed sitting pose, no balance"),
    ("Protection",  "   2  Fixed protection pose, no balance"),
    ("ReadyBox",    "1101  Boxing: ready stance"),
    ("Inbox",       "1100  Boxing: guard"),
    ("BeyondMimic", " 100  Learned motion library"),
    ("TrajLoco",    " 504  Trajectory locomotion"),
]

FSM_NAME = {v: k for k, v in H2_FSM.items()}
current = None


def on_sportmodestate(message):
    global current
    fsm_id = message.get("data", {}).get("fsm_id")
    if fsm_id is not None and fsm_id != current:
        current = fsm_id
        print(f"  [robot] now in fsm_id={fsm_id} ({FSM_NAME.get(fsm_id, 'unknown')})")


async def set_fsm(conn, fsm_id):
    response = await conn.datachannel.pub_sub.publish_request_new(
        RTC_TOPIC["SPORT_MOD"],
        {"api_id": H2_LOCO_API["SET_FSM_ID"], "parameter": {"data": fsm_id}},
    )
    return response.get("data", {}).get("header", {}).get("status", {}).get("code", -1)


async def main():
    print("WARNING: Ensure there is clear space around the robot and it is on its support.")
    print("Menu item 0 (Passive) is the stop — it is accepted from every state.")
    await asyncio.to_thread(input, "Press Enter to continue...")

    conn = UnitreeWebRTCConnection(
        WebRTCConnectionMethod.LocalSTA, ip=ROBOT_IP, aes_128_key=AES_128_KEY, device_type="H2",
    )
    # conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalAP, aes_128_key=AES_128_KEY, device_type="H2")
    await conn.connect()
    conn.datachannel.pub_sub.subscribe(RTC_TOPIC["LF_SPORT_MOD_STATE"], on_sportmodestate)
    await asyncio.sleep(1)

    print("\nAvailable states:")
    for i, (name, desc) in enumerate(MENU):
        print(f"  {i:2d}: {name:12s} {desc}")
    print("   m <id>: mimic dance by motion id")
    print("   s: Show the last reported state")
    print("   q: Quit")

    while True:
        raw = (await asyncio.to_thread(input, "\nState #: ")).strip()
        if raw.lower() == "q":
            break
        if raw.lower() == "s":
            print(f"  fsm_id={current} ({FSM_NAME.get(current, 'unknown')})")
            continue
        if raw.lower().startswith("m "):
            fsm_id = 550000 + int(raw[2:])
            name = f"mimic {raw[2:].strip()}"
        else:
            try:
                name, _ = MENU[int(raw)]
            except (ValueError, IndexError):
                print("Unknown state")
                continue
            fsm_id = H2_FSM[name]
        code = await set_fsm(conn, fsm_id)
        print(f"  -> {name} ({fsm_id}) sent, code={code}; watch the reported state")
        await asyncio.sleep(0.5)

    await conn.disconnect()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExiting")
        sys.exit(0)
