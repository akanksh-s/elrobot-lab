#!/usr/bin/env python3
"""Check ST3215 calibration on every bus Station sees, and compare leader vs follower.

Read-only. Reports, per bus:
  - whether calibration is SAVED (frozen) or still LIVE (unsaved, lost on restart)
  - each motor's calibrated range and its width in degrees
  - the saved/reset history Station keeps in the st3215/meta queue
With --leader and --follower it also compares each joint's range width, which
should be similar on both arms if both were swept to the same mechanical limits.

Usage:
    python3 calib_check.py
    python3 calib_check.py --leader 5B61037136 --follower <FOLLOWER_SERIAL>
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

DEFAULT_REPO = Path(__file__).resolve().parent.parent / "norma-core"
STEPS = 4096
GREEN, YELLOW, RED, BOLD, RESET = "\x1b[32m", "\x1b[33m", "\x1b[31m", "\x1b[1m", "\x1b[0m"
META_TYPES = {0: "unknown", 1: "RESET", 2: "SAVED (freeze)"}


def width(rmin: int, rmax: int) -> int:
    if rmin == rmax:
        return 0
    return rmax - rmin if rmax > rmin else (STEPS - rmin) + rmax


def deg(steps: int) -> float:
    return steps * 360.0 / STEPS


async def latest(client, queue_id, count, timeout=3.0):
    qr = client.read_from_tail(queue_id, count.to_bytes(2, "little"), count, 1, count + 1)
    out = []
    while True:
        try:
            e = await asyncio.wait_for(qr.data.get(), timeout)
        except asyncio.TimeoutError:
            break
        if e is None:
            break
        out.append(e)
    return out


async def run(args):
    sys.path.insert(0, str(Path(args.repo).resolve()))
    from software.station.shared.station_py import new_station_client
    from target.gen_python.protobuf.drivers.st3215 import st3215

    client = await new_station_client(args.server, logging.getLogger("calib_check"))

    # Saved/reset history per bus.
    history: dict[str, list[str]] = {}
    for e in await latest(client, "st3215/meta", 200):
        m = st3215.MetaEnvelopeReader(memoryview(bytes(e.Data)))
        history.setdefault(m.get_bus_serial(), []).append(META_TYPES.get(int(m.get_type()), "?"))

    frames = await latest(client, "st3215/inference", 1)
    if not frames:
        sys.exit(f"{RED}No ST3215 data from Station at {args.server}. Is it running with --tcp?{RESET}")
    state = st3215.InferenceStateReader(memoryview(bytes(frames[-1].Data)))

    widths: dict[str, dict[int, int]] = {}
    for bus in state.get_buses() or []:
        info = bus.get_bus()
        if info is None:
            continue
        serial = info.get_serial_number()
        motors = sorted(bus.get_motors() or [], key=lambda m: m.get_id())
        hist = history.get(serial, [])
        last = hist[-1] if hist else "none"
        print(f"\n{BOLD}Bus {serial}{RESET} ({info.get_port_name()})  motors={len(motors)}  "
              f"last calibration event: {last}")
        if not motors:
            print(f"  {RED}No motors respond. Check servo power and cabling.{RESET}")
            continue
        widths[serial] = {}
        for m in motors:
            rmin, rmax, frozen = m.get_range_min(), m.get_range_max(), m.get_range_freezed()
            w = width(rmin, rmax)
            widths[serial][m.get_id()] = w
            tag = f"{GREEN}SAVED{RESET}" if frozen else f"{YELLOW}LIVE (not saved){RESET}"
            warn = f"  {RED}<- range too small, sweep this joint fully{RESET}" if w < 200 else ""
            print(f"  motor {m.get_id()}: [{rmin:4d}..{rmax:4d}]  width {w:4d} steps ({deg(w):5.1f}°)  {tag}{warn}")
        if not all(m.get_range_freezed() for m in motors):
            print(f"  {YELLOW}Calibration not saved: it will be lost when Station restarts. "
                  f"Sweep every joint, then press Save in the web UI.{RESET}")

    if args.leader and args.follower:
        lw, fw = widths.get(args.leader), widths.get(args.follower)
        if lw is None or fw is None:
            missing = [s for s, w in ((args.leader, lw), (args.follower, fw)) if w is None]
            print(f"\n{RED}Bus not found or has no motors: {missing}{RESET}")
            return
        print(f"\n{BOLD}Leader vs follower range width{RESET} (should be close if both arms were swept to the same limits)")
        for mid in sorted(set(lw) | set(fw)):
            a, b = lw.get(mid), fw.get(mid)
            if a is None or b is None:
                print(f"  motor {mid}: {RED}missing on {'leader' if a is None else 'follower'}{RESET}")
                continue
            diff = deg(abs(a - b))
            colour = GREEN if diff <= args.tolerance else RED
            print(f"  motor {mid}: leader {deg(a):5.1f}°  follower {deg(b):5.1f}°  "
                  f"diff {colour}{diff:5.1f}°{RESET}")
        print(f"  (tolerance {args.tolerance}°; motor 8 is the trigger on the leader and the gripper on "
              f"the follower, so a difference there is expected)")


def main():
    p = argparse.ArgumentParser(description="Check ST3215 calibration state")
    p.add_argument("--server", default="localhost")
    p.add_argument("--leader", help="Leader bus serial")
    p.add_argument("--follower", help="Follower bus serial")
    p.add_argument("--tolerance", type=float, default=15.0, help="Allowed width difference, degrees")
    p.add_argument("--repo", default=str(DEFAULT_REPO))
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
