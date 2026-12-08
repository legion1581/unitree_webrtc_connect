"""As2 low-level state — battery, motors, IMU.

Like the humanoids, As2 splits the state across topics:

    rt/lf/lowstate        motor_state[] (12 leg joints in Go2 order), imu_state
    rt/lf/bmsstate        battery
    rt/lf/mainboardstate  board temperature

Per-motor `temperature` is a two-element array [casing, winding] of unsigned
bytes carrying signed values — see sign_byte().
"""

import asyncio
import logging
import os
import sys

from unitree_webrtc_connect.webrtc_driver import UnitreeWebRTCConnection, WebRTCConnectionMethod
from unitree_webrtc_connect.constants import RTC_TOPIC, MOTOR_NAMES_AS2, sign_byte

logging.basicConfig(level=logging.FATAL)

ROBOT_IP = os.environ.get("UNITREE_ROBOT_IP", "192.168.12.1")
AES_128_KEY = os.environ.get("UNITREE_AES_128_KEY")
state = {"low": None, "bms": None, "board": None}


def fmt(value, spec="7.3f", missing="      —"):
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return missing


def temps(m):
    t = m.get("temperature")
    if isinstance(t, (list, tuple)):
        return [sign_byte(x) for x in t[:2]]
    return [sign_byte(t), None]


def render():
    low, bms, board = state["low"], state["bms"], state["board"]
    out = ["\033[H\033[J", "As2 Low-Level State", "=" * 70, "", "Battery"]
    if bms:
        volt = bms.get("bmsvoltage") or []
        out.append(f"  SOC {bms.get('soc', '—')}%   current {bms.get('current', '—')} mA   "
                   f"cycles {bms.get('cycle', '—')}   pack {fmt(volt[0] / 1000 if volt else None, '6.2f')} V")
    else:
        out.append("  waiting for rt/lf/bmsstate ...")
    out += ["", "IMU"]
    rpy = ((low or {}).get("imu_state") or {}).get("rpy") or []
    if len(rpy) >= 3:
        out.append(f"  roll {fmt(rpy[0])}  pitch {fmt(rpy[1])}  yaw {fmt(rpy[2])}")
    if board and board.get("temperature"):
        out.append(f"  mainboard {sign_byte(board['temperature'][0])} C")
    out += ["", "Motors (12 leg joints)",
            f"  {'#':>2}  {'joint':<9} {'q (rad)':>9} {'dq':>8} {'tau':>8} {'case':>5} {'wind':>5}",
            "  " + "-" * 54]
    if low:
        for idx, m in enumerate((low.get("motor_state") or [])[:len(MOTOR_NAMES_AS2)]):
            casing, winding = temps(m)
            out.append(f"  {idx:>2}  {MOTOR_NAMES_AS2[idx]:<9} {fmt(m.get('q'), '9.4f')} "
                       f"{fmt(m.get('dq'), '8.3f')} {fmt(m.get('tau_est'), '8.3f')} "
                       f"{str(casing) if casing is not None else '—':>5} "
                       f"{str(winding) if winding is not None else '—':>5}")
    else:
        out.append("  waiting for rt/lf/lowstate ...")
    out += ["", "Ctrl-C to exit"]
    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()


async def main():
    conn = UnitreeWebRTCConnection(
        WebRTCConnectionMethod.LocalSTA, ip=ROBOT_IP, aes_128_key=AES_128_KEY, device_type="As2",
    )
    await conn.connect()

    def store(key):
        return lambda message: state.__setitem__(key, message.get("data"))

    pub_sub = conn.datachannel.pub_sub
    pub_sub.subscribe(RTC_TOPIC["LOW_STATE"], store("low"))
    pub_sub.subscribe(RTC_TOPIC["BMS_STATE"], store("bms"))
    pub_sub.subscribe(RTC_TOPIC["MAIN_BOARD_STATE"], store("board"))
    while True:
        render()
        await asyncio.sleep(0.2)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nProgram interrupted by user")
        sys.exit(0)
