# Training and running on an FAU GPU (headless)

This laptop has no usable GPU for SmolVLA. The RX 6500M has 4 GB of VRAM and
isn't on ROCm's supported list, and the 680M is integrated. Training on the CPU
works but is slow (about 3.3 s/step at batch 2). An NVIDIA GPU at FAU is the
fast path. The scripts pick CUDA automatically and use bf16, the same as
norma-core's trainer.

Everything below runs headless. MuJoCo renders off-screen with EGL, which
NVIDIA drivers support (`MUJOCO_GL=egl`, set by the scripts).

## 1. Get the code and data onto the GPU machine

```bash
# on the GPU machine (login node / VM)
git clone https://github.com/akanksh-s/elrobot-lab.git
cd elrobot-lab
git clone --depth 1 https://github.com/norma-core/norma-core.git
cd sim && ./setup.sh cuda
```
Copy datasets up from the laptop, for example:
```bash
rsync -av ~/Projects/Elrobot/sim/data/sim_pick.parquet ~/datasets/*.parquet \
    <fau-host>:elrobot-lab/sim/data/
```

The first run downloads `lerobot/smolvla_base` and the SmolVLM2 tokenizer
(about 1 GB) from Hugging Face. If compute nodes have no internet, run once
on the login node to fill `~/.cache/huggingface`, or set `HF_HOME` to a shared
folder.

## 2a. On a GPU VM (interactive)

```bash
cd elrobot-lab/sim
.venv/bin/python train_sim.py --parquets data/sim_pick.parquet --steps 20000 \
    --batch-size 32 --num-workers 6 --output checkpoints/run1
.venv/bin/python run_policy_sim.py --checkpoint checkpoints/run1/final --episodes 20
```
`run_policy_sim.py` writes MP4s to `data/policy_runs/` and prints the success
rate. That's the headless evaluation.

## 2b. On the NHR@FAU clusters (Slurm)

Use `fau/train.slurm` (edit the marked lines first):
```bash
sbatch fau/train.slurm
squeue -u $USER          # check status
tail -f train-<jobid>.out
```
Partition and GPU names differ between clusters (TinyGPU, Alex), and
compute nodes may need a proxy for outside internet. Check the current NHR@FAU
documentation for the exact `--partition` / `--gres` values and proxy
settings, then adjust the script header.

## 3. Bring the checkpoint back

```bash
rsync -av <fau-host>:elrobot-lab/sim/checkpoints/run1/final/ \
    ~/Projects/Elrobot/sim/checkpoints/run1/
```
Then watch it locally (`live_viewer.py --checkpoint checkpoints/run1`) or go
through [HARDWARE_SEQUENCE.md](HARDWARE_SEQUENCE.md) stage 4 for the real arm.

## Rough sizes

| | |
|---|---|
| SmolVLA total / trainable parameters | 450 M / 100 M (vision encoder frozen) |
| GPU memory, batch 32, bf16 | roughly 20 GB, so batch 8–16 for 16 GB cards (estimate, not measured) |
| Checkpoint size | ~1.8 GB |
| pi0.5 (for reference) | 3.6 B parameters; inference needs ≥16 GB, LoRA fine-tuning ≥24 GB |
