#!/usr/bin/env python3
"""Leader arm smoke test: live read-only dashboard of ST3215 motors via Station.

Subscribes to Station's `st3215/inference` queue and redraws a table in the
terminal showing, per motor: live position, a position bar, how far it has
moved since start, min/max seen, current, temperature, voltage and status.
Nothing is written to the motors. It only reads.

Usage (Station must be running with --tcp):
    python3 leader_monitor.py                      # localhost, every bus
    python3 leader_monitor.py --bus 5B61037136     # one bus only
    python3 leader_monitor.py --server 192.168.1.5

Move each joint of the leader by hand. A motor is marked MOVED once it has
travelled more than --move-threshold encoder steps. Ctrl+C prints a summary.
"""

import argparse
import asyncio
import logging
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_REPO = Path(__file__).resolve().parent.parent / "norma-core"

# ST3215 RAM register addresses inside motor.get_state() bytes.
REG_TORQUE_ENABLE = 0x28
REG_PRESENT_POSITION = 0x38
REG_PRESENT_VOLTAGE = 0x3E  # 0.1 V units
REG_PRESENT_TEMPERATURE = 0x3F  # deg C
REG_STATUS = 0x41
REG_PRESENT_CURRENT = 0x45

MAX_STEPS = 4096
BAR_WIDTH = 32

# ANSI helpers
CLEAR = "\x1b[2J\x1b[H"
HOME = "\x1b[H"
CLEAR_DOWN = "\x1b[J"
GREEN, YELLOW, RED, DIM, BOLD, RESET = (
    "\x1b[32m", "\x1b[33m", "\x1b[31m", "\x1b[2m", "\x1b[1m", "\x1b[0m",
)


def u8(b: bytes, addr: int) -> int:
    return b[addr] if len(b) > addr else 0


def u16(b: bytes, addr: int) -> int:
    return struct.unpack_from("<H", b, addr)[0] if len(b) >= addr + 2 else 0


def normal_position(raw: int) -> int:
    """Strip the sign bit so positions are always 0..4095."""
    if raw & 0x8000:
        return (MAX_STEPS - (raw & 0x0FFF)) & 0x0FFF
    return raw & 0x0FFF


def circ_delta(a: int, b: int) -> int:
    """Signed shortest distance from a to b on the 4096-step circle."""
    d = (b - a) % MAX_STEPS
    return d - MAX_STEPS if d > MAX_STEPS // 2 else d


@dataclass
class MotorTrack:
    start: int | None = None
    last: int = 0
    min_seen: int = MAX_STEPS
    max_seen: int = -1
    travelled: int = 0  # total absolute steps moved
    max_current: int = 0
    max_temp: int = 0
    reading: dict = field(default_factory=dict)

    def update(self, pos: int, current: int, temp: int):
        if self.start is None:
            self.start = pos
        else:
            self.travelled += abs(circ_delta(self.last, pos))
        self.last = pos
        self.min_seen = min(self.min_seen, pos)
        self.max_seen = max(self.max_seen, pos)
        self.max_current = max(self.max_current, current)
        self.max_temp = max(self.max_temp, temp)


def bar(pos: int, rmin: int, rmax: int) -> str:
    """Position bar over the full encoder circle, calibrated arc shaded."""
    cells = []
    calibrated = rmin != rmax
    for i in range(BAR_WIDTH):
        lo = i * MAX_STEPS // BAR_WIDTH
        if calibrated:
            in_arc = (rmin <= lo <= rmax) if rmin <= rmax else (lo >= rmin or lo <= rmax)
        else:
            in_arc = False
        cells.append("─" if in_arc else "·")
    idx = min(pos * BAR_WIDTH // MAX_STEPS, BAR_WIDTH - 1)
    cells[idx] = f"{BOLD}{GREEN}█{RESET}"
    return "".join(cells)


def render(args, frames, hz, buses_seen, tracks) -> str:
    out = [
        f"{BOLD}ElRobot leader smoke test{RESET}  station={args.server}  "
        f"frames={frames}  rate={hz:5.1f} Hz   {DIM}(Ctrl+C to stop){RESET}",
        "",
    ]
    if not buses_seen:
        out.append(f"{YELLOW}Waiting for ST3215 bus data...{RESET}")
    for serial, (port, latency_ms, motors) in buses_seen.items():
        out.append(f"{BOLD}Bus {serial}{RESET} ({port})  latency={latency_ms:6.1f} ms  motors={len(motors)}")
        if not motors:
            out.append(
                f"  {RED}No motors respond on this bus.{RESET} Check: servo power supply is ON and plugged into\n"
                f"  the driver board, the servo cable from board to first motor is seated, and the motor\n"
                f"  daisy-chain cables are connected. Station rescans automatically."
            )
            out.append("")
            continue
        out.append(
            f"{DIM}  ID   pos   Δstart  seen[min..max]   calib[min..max]  "
            f"cur  temp  volt  trq  err  {'position (0..4095, ─ = calibrated arc)':<{BAR_WIDTH}}  status{RESET}"
        )
        for mid in sorted(motors):
            t = tracks[(serial, mid)]
            r = t.reading
            moved = t.travelled >= args.move_threshold
            status = f"{GREEN}MOVED{RESET}" if moved else f"{DIM}still{RESET}"
            err = r["status"]
            err_s = f"{RED}0x{err:02x}{RESET}" if err & ~0x01 else (f"{YELLOW}0x{err:02x}{RESET}" if err else " ok ")
            calib = f"[{r['rmin']:4d}..{r['rmax']:4d}]" if r["rmin"] != r["rmax"] else f"{YELLOW}  uncalibrated{RESET}"
            out.append(
                f"  {mid:2d}  {t.last:4d}  {circ_delta(t.start, t.last):+6d}  "
                f"[{t.min_seen:4d}..{t.max_seen:4d}]   {calib:>15}  "
                f"{r['current']:4d}  {r['temp']:3d}C  {r['volt']:4.1f}V  "
                f"{'ON ' if r['torque'] else 'off'}  {err_s}  {bar(t.last, r['rmin'], r['rmax'])}  {status}"
            )
        out.append("")
    return "\n".join(out)


def summary(tracks, move_threshold) -> str:
    if not tracks:
        return f"{RED}FAIL: no motor data received.{RESET}"
    lines = ["", f"{BOLD}Summary{RESET}"]
    all_moved = True
    for (serial, mid), t in sorted(tracks.items()):
        moved = t.travelled >= move_threshold
        all_moved &= moved
        tag = f"{GREEN}PASS{RESET}" if moved else f"{YELLOW}NOT MOVED{RESET}"
        lines.append(
            f"  bus {serial} motor {mid:2d}: {tag}  range seen {t.min_seen}..{t.max_seen}  "
            f"travelled {t.travelled} steps  peak current {t.max_current}  peak temp {t.max_temp}C"
        )
    lines.append(
        f"{GREEN}All motors responded to movement.{RESET}" if all_moved
        else f"{YELLOW}Some motors were not moved (or did not report movement).{RESET}"
    )
    return "\n".join(lines)


async def run(args):
    repo = Path(args.repo).resolve()
    if not (repo / "target/gen_python").is_dir():
        sys.exit(f"norma-core repo not found at {repo} (use --repo)")
    sys.path.insert(0, str(repo))
    from software.station.shared.station_py import new_station_client
    from target.gen_python.protobuf.drivers.st3215 import st3215

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logger = logging.getLogger("leader_monitor")

    client = await new_station_client(args.server, logger)
    queue: asyncio.Queue = asyncio.Queue()

    # Station only publishes a new frame when bus state changes, so seed the
    # display with the most recent frame before following live updates.
    latest = client.read_from_tail("st3215/inference", (1).to_bytes(1, "little"), 1, 1, 1)
    try:
        first = await asyncio.wait_for(latest.data.get(), timeout=3.0)
        if first is not None:
            queue.put_nowait(first)
    except asyncio.TimeoutError:
        pass

    errors = client.follow("st3215/inference", queue)

    tracks: dict[tuple[str, int], MotorTrack] = {}
    buses_seen: dict = {}
    frames = 0
    window_frames, window_start = 0, time.monotonic()
    hz = 0.0
    last_draw = 0.0
    last_id = b""
    sys.stdout.write(CLEAR)

    try:
        while True:
            if not errors.empty():
                raise RuntimeError(f"stream error: {errors.get_nowait()}")
            try:
                entry = await asyncio.wait_for(queue.get(), timeout=2.0)
            except asyncio.TimeoutError:
                sys.stdout.write(HOME + f"{YELLOW}No frames from station for 2s...{RESET}\n" + CLEAR_DOWN)
                sys.stdout.flush()
                continue
            if entry is None:
                raise RuntimeError("stream closed by station")
            eid = bytes(entry.ID.ID)
            if eid == last_id:
                continue
            last_id = eid

            state = st3215.InferenceStateReader(memoryview(bytes(entry.Data)))
            frames += 1
            window_frames += 1
            buses_seen = {}
            for bus in state.get_buses() or []:
                info = bus.get_bus()
                if info is None:
                    continue
                serial = info.get_serial_number()
                if args.bus and serial != args.bus:
                    continue
                latency_ms = (time.time_ns() - bus.get_system_stamp_ns()) / 1e6
                motor_ids = []
                for m in bus.get_motors() or []:
                    b = bytes(m.get_state() or b"")
                    if not b:
                        continue
                    mid = m.get_id()
                    motor_ids.append(mid)
                    t = tracks.setdefault((serial, mid), MotorTrack())
                    current = u16(b, REG_PRESENT_CURRENT)
                    temp = u8(b, REG_PRESENT_TEMPERATURE)
                    t.update(normal_position(u16(b, REG_PRESENT_POSITION)), current, temp)
                    t.reading = dict(
                        current=current, temp=temp,
                        volt=u8(b, REG_PRESENT_VOLTAGE) / 10.0,
                        torque=u8(b, REG_TORQUE_ENABLE) != 0,
                        status=u8(b, REG_STATUS),
                        rmin=m.get_range_min(), rmax=m.get_range_max(),
                    )
                buses_seen[serial] = (info.get_port_name(), latency_ms, motor_ids)

            now = time.monotonic()
            if now - window_start >= 1.0:
                hz = window_frames / (now - window_start)
                window_frames, window_start = 0, now
            if now - last_draw >= 1 / args.fps:
                last_draw = now
                sys.stdout.write(HOME + render(args, frames, hz, buses_seen, tracks) + CLEAR_DOWN)
                sys.stdout.flush()
    finally:
        print(summary(tracks, args.move_threshold))


def main():
    p = argparse.ArgumentParser(description="Read-only live monitor for ST3215 leader arm")
    p.add_argument("--server", default="localhost", help="Station host (TCP port 8888)")
    p.add_argument("--bus", default=None, help="Only show this bus serial")
    p.add_argument("--repo", default=str(DEFAULT_REPO), help="Path to norma-core checkout")
    p.add_argument("--move-threshold", type=int, default=100, help="Steps of travel to count as MOVED")
    p.add_argument("--fps", type=float, default=15.0, help="Screen refresh rate")
    args = p.parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
