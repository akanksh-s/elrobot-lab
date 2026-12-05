# elrobot-lab

Working setup for a NormaCore **ElRobot** leader + follower arm: hardware
bring-up, calibration, a MuJoCo simulation, and SmolVLA training and
deployment, built on [norma-core](https://github.com/norma-core/norma-core)
and NormaCore Station.

| Folder | What's there |
|---|---|
| [`docs/HARDWARE_SEQUENCE.md`](docs/HARDWARE_SEQUENCE.md) | **Start here for the real robot:** calibrate → teleop → record with the leader → train → run the policy without jerks |
| [`docs/CALIBRATION.md`](docs/CALIBRATION.md) | How Station calibration works, why it "resets", the standard sequence for both arms |
| [`docs/FAU_GPU.md`](docs/FAU_GPU.md) | Headless training and evaluation on an FAU GPU (VM or Slurm) |
| [`sim/`](sim/README.md) | MuJoCo ElRobot sim (stand + gripper cameras, three cubes), scripted demo recorder, SmolVLA train / eval / live viewer |
| [`hardware/run_policy_safe.py`](hardware/run_policy_safe.py) | Rate-limited, dry-run-first policy runner for the real follower |
| [`smoke_test/`](smoke_test) | `leader_monitor.py` (live joint readout), `calib_check.py` (calibration saved? leader vs follower ranges) |
| [`station/start_station.sh`](station/start_station.sh) | Starts Station with a fixed data folder, so saved calibration is found again |
| [`fau/train.slurm`](fau/train.slurm) | Slurm template for GPU training |

## Layout on disk

This repo expects norma-core cloned inside it (git-ignored):
```
elrobot-lab/
├── norma-core/          git clone --depth 1 https://github.com/norma-core/norma-core.git
├── station/             Station release binaries go here (git-ignored), plus start_station.sh
├── sim/  hardware/  smoke_test/  docs/  fau/
```

## Setup

```bash
git clone https://github.com/akanksh-s/elrobot-lab.git && cd elrobot-lab
git clone --depth 1 https://github.com/norma-core/norma-core.git
# Station: download station-linux-amd64.tar.gz from norma-core releases, extract into station/
cd sim && ./setup.sh          # CPU; use ./setup.sh cuda on an NVIDIA machine
```
On Linux, add yourself to the `dialout` group for USB servo access
(`sudo usermod -aG dialout $USER`, then log out and back in).

## Status

| | |
|---|---|
| Leader arm | 8 motors detected, calibrated and saved; joint 2 moves opposite to the 3D model (assembly check pending) |
| Follower arm | not connected yet |
| Sim | pick-and-lift scripted demos succeed 50/50; three-cube stacking scene; base SmolVLA runs but isn't trained for ElRobot |
| `hardware/run_policy_safe.py` | written, not yet tested on hardware: use the dry run first |

## Hardware notes

- Servos: ST3215 (leader 7.4 V low-gear for back-drivability, follower 12 V 30 kg).
- Leader bus serial in this setup: `5B61037136`.
- Station records the follower at 10 Hz (`inference/normvla`); training data comes from the follower bus.
