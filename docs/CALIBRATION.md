# ElRobot leader/follower calibration

How NormaCore Station calibrates ST3215 arms, the order to do it in so the
leader and follower line up, and why calibration can seem to "reset".

Source: `norma-core/software/drivers/st3215/src/` (`port_meta.rs`,
`port.rs`, `calibrate.rs`, `auto_calibrate/elrobot.rs`) and the web UI's
calibration page (`St3215BusCalibrationPage.tsx`). Station v0.1.0-beta.11.

## How calibration works

1. **Live tracking (not saved).** When a bus has no saved calibration, Station
   records every position each motor reaches and grows that motor's range to
   cover all of them. The web UI marks the range as not frozen. **This live
   range exists only in memory and is lost when Station restarts or the board
   is unplugged.**
2. **Save (freeze).** Pressing **Save** on the bus's calibration page:
   - writes a position offset into each servo's EEPROM so the middle of its
     range reads 2048 (that's why saved ranges look like `2048 ± n`, e.g.
     `[1498..2598]`), and sets PID, current and torque settings;
   - stores the ranges as a "freeze" record in Station's `st3215/meta` queue,
     under `station_data/`, keyed by the board's serial number.
3. **On every start or reconnect,** Station reads the most recent record for
   that serial from `st3215/meta`. If it's a save, the ranges come back frozen.
   If it's a reset, or there is no record, it starts live tracking again.
4. **Reset** zeroes the EEPROM offset and stores a "reset" record, so the next
   start begins from scratch.

Teleop maps each leader joint's position, as a % of its saved range, onto the
same % of the follower's range. If the two arms' ranges don't cover the same
physical angles, the follower lands in the wrong place.

## Why calibration "resets"

| Cause | How to tell | Fix |
|---|---|---|
| Joints swept but **Save never pressed** | Web UI shows the range as not frozen; `calib_check.py` says `LIVE (not saved)` | Sweep, then press **Save** |
| Station started **from a different folder** | Station uses `./station_data` relative to the folder you start it in. A new folder means a new, empty `station_data` and a new Station ID | Always start with `station/start_station.sh` |
| **Reset** pressed in the UI | `calib_check.py` reports last event `RESET` | Redo the sweep and press Save |
| `station_data/` deleted or moved | Station ID in the log changes | Keep it, and back it up (see below) |
| A **different board** on the arm | Bus serial changed | Calibration is stored per board serial: recalibrate |

On this PC: before the save at 23:24 on 4 Dec, Station was restarted several
times while debugging, which threw away the live ranges each time. The save at
23:24 is recorded, so the leader's ranges now come back on reconnect, as long
as Station runs with the same `station_data`.

## Standard sequence (do it for both arms)

**Before you start**
- Both arms assembled exactly as the manuals show, including servo and horn
  orientation. A joint mounted 180° round moves opposite to the 3D view and
  the other arm, and **calibration cannot fix that**. Check: move each joint
  and confirm the 3D avatar moves the same way. Fix any mismatch mechanically
  first (currently joint 2 on the leader).
- Supply voltage at least 7.0 V; the UI disables auto-calibrate below that.
- Start Station with `~/Projects/Elrobot/station/start_station.sh`.

**Leader (manual, torque off)**
1. Open http://localhost:8889 → the leader's bus → calibration page.
2. If it's already saved and you need to redo it, press **Reset**.
3. Move each joint **slowly from one hard mechanical stop to the other**, one
   joint at a time, joints 1 → 8 (8 is the trigger: fully squeezed to fully
   released). Reach the real end stops; ranges only grow to positions they've
   seen.
4. Check, as the Save dialog asks, that the 3D view follows every move and each
   motor's position runs from 0% to 100% at its limits.
5. Press **Save**.

**Follower**
- **Auto Calibrate** (wand button) runs the ElRobot routine: it drives each
  motor under torque to its limits with current limits set, then saves. The
  arm moves on its own, so give it clear space and stay near the power switch.
- Or do it manually, the same way as the leader (torque off, sweep stop to
  stop, Save).
- In the ElRobot routine, motor 8 is the follower's gripper. On the leader,
  motor 8 is the trigger, so use manual calibration for the leader.

**Verify**
```
cd ~/Projects/Elrobot/smoke_test
python3 calib_check.py --leader 5B61037136 --follower <FOLLOWER_SERIAL>
```
- Every motor `SAVED`.
- No motor flagged "range too small".
- For joints 1–7, leader and follower range widths within about 15°. A bigger
  difference usually means one arm wasn't swept to its true stop: reset and
  redo that arm.

Then restart Station (`pkill -INT -x station`, then `start_station.sh`) and run
`calib_check.py` again. The ranges should be unchanged and still `SAVED`.

Finally, put both arms in the same pose and start teleop. The follower should
hold still. If it jumps, compare the two arms' ranges for that joint.

## Back up the calibration

The saved ranges live in `station/station_data/`; the servo offsets live in
each servo's EEPROM. To keep a copy:
```
pkill -INT -x station
tar -czf ~/elrobot-station-data-$(date +%F).tar.gz -C ~/Projects/Elrobot/station station_data
```
