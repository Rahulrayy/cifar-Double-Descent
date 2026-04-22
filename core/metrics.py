import numpy as np
import pandas as pd


def find_peak(test_loss, window=5, skip_first=30):
    smoothed = np.convolve(test_loss, np.ones(window) / window, mode='same')

    search_region = smoothed[skip_first:]
    peak_idx = int(np.argmax(search_region)) + skip_first

    early_cutoff = max(1, len(test_loss) // 5)
    baseline_loss = float(np.min(test_loss[:early_cutoff]))
    peak_loss = float(test_loss[peak_idx])
    peak_height = peak_loss - baseline_loss

    recovery_idx = None
    for i in range(peak_idx + 1, len(test_loss)):
        if test_loss[i] < peak_loss * 0.95:
            recovery_idx = i
            break

    return {
        "peak_epoch": peak_idx + 1,
        "peak_loss": peak_loss,
        "peak_height": peak_height,
        "recovery_epoch": recovery_idx + 1 if recovery_idx else None,
        "final_loss": float(test_loss[-1]),
    }

def aggregate_seeds(seed_dirs, metric="test_loss"):
    # load the same metric across multiple seed runs and return mean + std
    arrays = []
    for d in seed_dirs:
        path = f"{d}/{metric}.npy"
        try:
            arrays.append(np.load(path))
        except FileNotFoundError:
            print(f"  warning: {path} not found, skipping")

    if not arrays:
        raise ValueError(f"No data found for metric '{metric}'")

    min_len = min(len(a) for a in arrays)
    stacked = np.stack([a[:min_len] for a in arrays])
    return stacked.mean(axis=0), stacked.std(axis=0)


def build_summary_table(noise_configs, seeds):
    rows = []
    for noise_tag, epochs in noise_configs.items():
        seed_dirs = [f"checkpoints/noise_{noise_tag}/seed_{s}" for s in seeds]
        mean_loss, _ = aggregate_seeds(seed_dirs, "test_loss")
        mean_acc,  _ = aggregate_seeds(seed_dirs, "test_acc")
        stats = find_peak(mean_loss)
        rows.append({
            "Noise (%)":      int(noise_tag),
            "Peak Epoch":     stats["peak_epoch"],
            "Peak Loss":      f"{stats['peak_loss']:.4f}",
            "Peak Height":    f"{stats['peak_height']:.4f}",
            "Recovery Epoch": stats["recovery_epoch"] or "N/A",
            "Final Loss":     f"{stats['final_loss']:.4f}",
            "Final Acc (%)":  f"{mean_acc[-1]*100:.2f}",
        })
    return pd.DataFrame(rows)