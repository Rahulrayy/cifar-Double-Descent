import subprocess
import sys
import os


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, "experiments", "train.py")

SEEDS = [42, 123, 999]

NOISE_LEVELS = [
    {"noise": 0.0,  "epochs": 300},
    {"noise": 0.10, "epochs": 400},
    {"noise": 0.20, "epochs": 500},
    {"noise": 0.30, "epochs": 600},
]

INTERVENTIONS = [
    {"label_smoothing": 0.1, "use_mixup": False, "tag": "smooth"},
    {"label_smoothing": 0.0, "use_mixup": True,  "tag": "mixup"},
]


def run(cmd):
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

print("  BASELINE SWEEP")


for cfg in NOISE_LEVELS:
    noise_tag = int(cfg["noise"] * 100)
    for seed in SEEDS:
        save_dir = os.path.join(PROJECT_ROOT, f"checkpoints/noise_{noise_tag:02d}/seed_{seed}")


        if os.path.exists(os.path.join(save_dir, "test_loss.npy")):
            print(f"  skipping noise={noise_tag}% seed={seed} (already done)")
            continue

        # partially done runs resume automatically from latest checkpoint
        run([
            sys.executable, TRAIN_SCRIPT,
            "--noise",    str(cfg["noise"]),
            "--epochs",   str(cfg["epochs"]),
            "--save_dir", save_dir,
            "--seed",     str(seed),
        ])

print("  INTERVENTION SWEEP  (noise=20%)")


for intv in INTERVENTIONS:
    for seed in SEEDS:
        save_dir = os.path.join(PROJECT_ROOT, f"checkpoints/noise_20_{intv['tag']}/seed_{seed}")

        # fully finished skip entirely
        if os.path.exists(os.path.join(save_dir, "test_loss.npy")):
            print(f"  skipping {intv['tag']} seed={seed} (already done)")
            continue

        # partially done runs resume automatically from latest checkpoint
        cmd = [
            sys.executable, TRAIN_SCRIPT,
            "--noise",           "0.20",
            "--epochs",          "500",
            "--save_dir",        save_dir,
            "--seed",            str(seed),
            "--label_smoothing", str(intv["label_smoothing"]),
        ]
        if intv["use_mixup"]:
            cmd.append("--use_mixup")

        run(cmd)

print("\n\ndone.")