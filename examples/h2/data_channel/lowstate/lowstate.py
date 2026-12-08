"""H2 low-level state — battery, 31 joints, torso and pelvis IMU.

    rt/lf/lowstate        motor_state[] (35 slots, the first 31 are joints), imu_state (torso)
    rt/lf/bmsstate        battery
    rt/lf/secondary_imu   pelvis imu
    rt/lf/mainboardstate  board temperature

Joint order (MOTOR_NAMES_H2): left leg 0-5, right leg 6-11, waist 12-14,
left arm 15-21, right arm 22-28, head 29-30. Per-motor `temperature` is a
two-element array of unsigned bytes carrying signed values — see sign_byte().
"""

import asyncio
import logging
import os
import sys

from unitree_webrtc_connect.webrtc_driver import UnitreeWebRTCConnection, WebRTCConnectionMethod
from unitree_webrtc_connect.constants import RTC_TOPIC, MOTOR_NAMES_H2, sign_byte

logging.basicConfig(level=logging.FATAL)

ROBOT_IP = os.environ.get("UNITREE_ROBOT_IP", "192.168.12.1")
AES_128_KEY = os.environ.get("UNITREE_AES_128_KEY")
state = {"low": None, "bms": None, "imu2": None, "board": None}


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
    low, bms, imu2, board = state["low"], state["bms"], state["imu2"], state["board"]
    out = ["\033[H\033[J", "H2 Low-Level State", "=" * 70, "", "Battery"]
    if bms:
        volt = bms.get("bmsvoltage") or []
        out.append(f"  SOC {bms.get('soc', '—')}%   current {bms.get('current', '—')} mA   "
                   f"cycles {bms.get('cycle', '—')}   pack {fmt(volt[0] / 1000 if volt else None, '6.2f')} V")
    else:
        out.append("  waiting for rt/lf/bmsstate ...")
    out += ["", "IMU"]
    for label, imu in (("Torso ", (low or {}).get("imu_state") or {}), ("Pelvis", imu2 or {})):
        rpy = imu.get("rpy") or []
        out.append(f"  {label}: roll {fmt(rpy[0])}  pitch {fmt(rpy[1])}  yaw {fmt(rpy[2])}"
                   if len(rpy) >= 3 else f"  {label}: —")
    if board and board.get("temperature"):
        out.append(f"  mainboard {sign_byte(board['temperature'][0])} C")
    out += ["", "Motors (31 joints)",
            f"  {'#':>2}  {'joint':<8} {'q (rad)':>9} {'dq':>8} {'tau':>8} {'case':>5} {'wind':>5}",
            "  " + "-" * 54]
    if low:
        for idx, m in enumerate((low.get("motor_state") or [])[:len(MOTOR_NAMES_H2)]):
            casing, winding = temps(m)
            out.append(f"  {idx:>2}  {MOTOR_NAMES_H2[idx]:<8} {fmt(m.get('q'), '9.4f')} "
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
        WebRTCConnectionMethod.LocalSTA, ip=ROBOT_IP, aes_128_key=AES_128_KEY, device_type="H2",
    )
    await conn.connect()

    def store(key):
        return lambda message: state.__setitem__(key, message.get("data"))

    pub_sub = conn.datachannel.pub_sub
    pub_sub.subscribe(RTC_TOPIC["LOW_STATE"], store("low"))
    pub_sub.subscribe(RTC_TOPIC["BMS_STATE"], store("bms"))
    pub_sub.subscribe(RTC_TOPIC["SECONDARY_IMU"], store("imu2"))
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
