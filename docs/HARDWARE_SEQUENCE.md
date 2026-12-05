# Hardware sequence: record with the leader, train, run the policy without jerks

The order of operations for the real ElRobot (leader + follower, NormaCore
Station). Follow it top to bottom. Each stage has a check; don't move on until
it passes.

## Why the follower jerks today

Running a VLA directly on the follower jerks for three separate reasons:

1. **The model hasn't learned this robot.** `lerobot/smolvla_base` was never
   trained on ElRobot, your cameras or your task. Its actions are close to
   random for this setup. Fine-tune on your own recordings first.
2. **The runner moves the servos in bursts.** norma-core's
   `smolvla_py/scripts/run_policy.py` sends one target per prediction, with
   servo speed and acceleration left at maximum. Each prediction takes about
   1.7 s on a CPU, so the arm rushes, freezes, rushes.
3. **The joint count doesn't match.** That runner defaults to 6 motors
   (SO-101). ElRobot has 8. A 6-joint model on an 8-joint arm sends goals to
   the wrong joints.

`hardware/run_policy_safe.py` fixes 2 and 3. Only fine-tuning fixes 1.

## Stage 0: Station and calibration (once, then after any reassembly)

1. Start Station with `station/start_station.sh`. It always uses the same
   `station_data` folder, so saved calibration is found again.
2. Connect **both** arms (leader and follower boards, both 7.4/12 V supplies on).
3. Calibrate both arms and press **Save** on each
   ([CALIBRATION.md](CALIBRATION.md)).
4. **Direction check:** move each joint of each arm by hand and confirm the 3D
   avatar in the web UI moves the same way. Fix any reversed joint (for
   example leader joint 2) mechanically before going on. A reversed joint makes
   the follower move opposite to your hand.
5. Check: `python3 smoke_test/calib_check.py --leader <L> --follower <F>`
   shows every motor `SAVED`, and joints 1–7 have similar widths on both arms.

## Stage 1: Teleop check (no learning involved)

1. Put both arms in the **same pose** (for example both resting folded) before
   starting. Teleop moves the follower to the leader's pose immediately.
2. Run:
   ```bash
   cd norma-core/software/station/examples/st3215-remote-teleop-py
   uv run python main.py --leader-server localhost --leader-bus <LEADER_SERIAL> \
       --follower-server localhost --follower-bus <FOLLOWER_SERIAL>
   ```
3. Move the leader **slowly**, one joint at a time, then together.
4. Check: the follower follows every joint in the same direction, with no
   jumps. Ctrl+C makes the follower go limp, so support it with your hand.

## Stage 2: Record demonstrations with the leader

Setup:
- **Cameras:** the stand camera (~1 ft tall) and the gripper camera. Don't move
  the stand between recording sessions; the policy learns that exact view.
- **`station.yaml`:** under `inference:`, set `st3215-bus` to the **follower's**
  serial instead of `auto`. With two buses connected, `auto` only works while
  exactly one bus has torque on.
- **Same lighting and table** every session.

Recording (see norma-core `docs/datasets/export-parquet/datasets-export.md`):
1. In the web UI press **Tag** (start tag). Note the name.
2. Teleop one episode: start from the **same home pose** every time, do the
   task smoothly, return to home. Keep each episode about the same length.
3. Wait about 8 s (reset the objects), then record the next one. Aim for
   **50+ episodes**, with the object in varied positions.
4. Press **Tag** (end tag). In **History**, copy the start and end frame numbers.

Export and inspect:
```bash
cd station
./dataset-generator -episode.duration 20 -from <START> -to <END> \
    -robot localhost -output ~/datasets/elrobot-pick -task "pick up the red cube"
./dataset-mp4 --input ~/datasets/elrobot-pick.parquet --output ~/datasets/elrobot-pick.mp4
```
Check:
- The export log lists your episodes as saved, not discarded.
- In the MP4, the **first image is the stand camera and the second the
  gripper camera**. The sim and the training scripts assume cam0 = stand and
  cam1 = gripper; if the order differs, swap the cameras' USB ports or
  re-plug them so it matches.
- Joints: the parquet should have 8 joints (the follower).

## Stage 3: Train

On an NVIDIA GPU (FAU, see [FAU_GPU.md](FAU_GPU.md)):
```bash
cd sim
.venv/bin/python train_sim.py --parquets ~/datasets/elrobot-pick.parquet \
    --steps 20000 --batch-size 32 --output checkpoints/real_run
```
On this laptop's CPU, only short runs are realistic (about 3.3 s/step at batch 2).

Check: the loss decreases and settles. Real and sim data can be mixed by
passing several `--parquets`.

## Stage 4: Run on the follower, in increasing levels of trust

Leader: disconnect it or leave it limp; it isn't used here.

1. **Dry run.** Predicts and prints, sends nothing:
   ```bash
   cd sim
   .venv/bin/python ../hardware/run_policy_safe.py --checkpoint checkpoints/real_run/final \
       --bus-serial <FOLLOWER_SERIAL> --task "pick up the red cube"
   ```
   Check: `first-goal |delta|` values are small (tens of ticks) with the arm
   in its home pose. Hundreds of ticks means the wrong model, the wrong task
   text, or the arm is far from the poses it was trained on.
2. **Slow execute.** Arm in home pose, clear workspace, hand on the power switch:
   ```bash
   ... --execute --max-step-ticks 15 --accel 10 --max-chunks 5
   ```
3. **Normal execute.** If stage 2 looked right, raise the limits: `--max-step-ticks 25`
   (default), then up to about 40, and drop `--max-chunks`.

What the safe runner does:
- Streams goals at 10 Hz, the rate the dataset was recorded at.
- Sets servo speed and acceleration before moving.
- Limits each joint's change per step.
- Refuses chunks that start far from the arm's current pose.
- On Ctrl+C, holds the current position (`--release-on-exit` makes the arm go limp).

## Never

- Run `lerobot/smolvla_base`, or any model not trained on this arm and
  cameras, on the real follower.
- Use SO-101 scripts or defaults (6 motors) on ElRobot.
- Use `--auto` / `--execute` before a dry run looks sane.
- Move the camera stand after recording and expect the policy to still work.
