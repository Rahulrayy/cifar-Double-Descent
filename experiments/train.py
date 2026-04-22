import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.resnet import get_resnet18_cifar
from core.data import get_loaders


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels, _ in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct    += logits.argmax(1).eq(labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


def train_one_epoch_mixup(model, loader, optimizer, criterion, device, alpha=0.2):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels, _ in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        lam   = np.random.beta(alpha, alpha)
        index = torch.randperm(imgs.size(0)).to(device)
        mixed = lam * imgs + (1 - lam) * imgs[index]

        optimizer.zero_grad()
        logits = model(mixed)
        loss   = lam * criterion(logits, labels) + (1 - lam) * criterion(logits, labels[index])
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct    += (lam * logits.argmax(1).eq(labels).float() +
                       (1 - lam) * logits.argmax(1).eq(labels[index]).float()).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels, _ in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits     = model(imgs)
        loss       = criterion(logits, labels)
        total_loss += loss.item() * imgs.size(0)
        correct    += logits.argmax(1).eq(labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_memorization(model, loader, noisy_indices, device):
    # separately track how well the model fits clean vs corrupted samples this is the direct test for H4
    model.eval()
    clean_correct, clean_total     = 0, 0
    corrupt_correct, corrupt_total = 0, 0

    for imgs, labels, indices in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(1)

        for i, idx in enumerate(indices.tolist()):
            if idx in noisy_indices:
                corrupt_correct += preds[i].eq(labels[i]).item()
                corrupt_total   += 1
            else:
                clean_correct += preds[i].eq(labels[i]).item()
                clean_total   += 1

    clean_acc   = clean_correct   / clean_total   if clean_total   > 0 else 0.0
    corrupt_acc = corrupt_correct / corrupt_total if corrupt_total > 0 else 0.0
    return clean_acc, corrupt_acc


@torch.no_grad()
def compute_entropy(model, loader, device):
    # low entropy = high confidence
    # expect this to dip right around the interpolation peak (H5)
    model.eval()
    entropies = []

    for imgs, _, __ in loader:
        imgs  = imgs.to(device)
        probs = F.softmax(model(imgs), dim=1).cpu().numpy()
        H     = -(probs * np.log(probs + 1e-9)).sum(axis=1)
        entropies.extend(H.tolist())

    return float(np.mean(entropies))


def find_latest_checkpoint(save_dir):
    # look for epoch_XXXX.pt files and return the latest one
    ckpts = [f for f in os.listdir(save_dir) if f.startswith("epoch_") and f.endswith(".pt")]
    if not ckpts:
        return None, 0
    ckpts.sort()
    latest = ckpts[-1]
    epoch_num = int(latest.replace("epoch_", "").replace(".pt", ""))
    return os.path.join(save_dir, latest), epoch_num


def run_experiment(noise_rate, num_epochs, save_dir, seed=42,
                   checkpoint_every=10, batch_size=128,
                   label_smoothing=0.0, use_mixup=False, mixup_alpha=0.2):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(save_dir, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader, test_loader, noisy_indices = get_loaders(
        noise_rate=noise_rate, batch_size=batch_size, seed=seed
    )

    model     = get_resnet18_cifar().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9,
        weight_decay=5e-4, nesterov=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs
    )

    #resume logic
    ckpt_path, start_epoch = find_latest_checkpoint(save_dir)

    if ckpt_path:
        print(f"\n  resuming from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        history = ckpt["history"]

        # fast-forward the scheduler to where stopped
        for _ in range(start_epoch):
            scheduler.step()
    else:
        start_epoch = 0
        history = {
            "train_loss":  [],
            "train_acc":   [],
            "test_loss":   [],
            "test_acc":    [],
            "clean_acc":   [],
            "corrupt_acc": [],
            "entropy":     [],
            "lr":          []
        }


    print(f"  noise={noise_rate*100:.0f}%  epochs={num_epochs}  seed={seed}")
    print(f"  smoothing={label_smoothing}  mixup={use_mixup}  device={device}")
    print(f"  starting from epoch {start_epoch + 1}")


    # training loop
    for epoch in tqdm(range(start_epoch + 1, num_epochs + 1),
                      desc=f"noise={noise_rate*100:.0f}% seed={seed}",
                      initial=start_epoch, total=num_epochs):

        if use_mixup:
            train_loss, train_acc = train_one_epoch_mixup(
                model, train_loader, optimizer, criterion, device, mixup_alpha
            )
        else:
            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, device
            )

        test_loss, test_acc    = evaluate(model, test_loader, criterion, device)
        clean_acc, corrupt_acc = evaluate_memorization(model, train_loader, noisy_indices, device)
        entropy                = compute_entropy(model, test_loader, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        history["clean_acc"].append(clean_acc)
        history["corrupt_acc"].append(corrupt_acc)
        history["entropy"].append(entropy)
        history["lr"].append(scheduler.get_last_lr()[0])

        if epoch % checkpoint_every == 0:
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "history":     history
            }, os.path.join(save_dir, f"epoch_{epoch:04d}.pt"))

    # save final .npy arrays
    for key, vals in history.items():
        np.save(os.path.join(save_dir, f"{key}.npy"), np.array(vals))

    print(f"\n  best test acc:  {max(history['test_acc'])*100:.2f}% @ epoch {np.argmax(history['test_acc'])+1}")
    print(f"  final test acc {history['test_acc'][-1]*100:.2f}%")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise",           type=float, default=0.2)
    parser.add_argument("--epochs",          type=int,   default=500)
    parser.add_argument("--save_dir",        type=str,   default="checkpoints/noise_20/seed_42")
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--batch_size",      type=int,   default=128)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--use_mixup",       action="store_true")
    args = parser.parse_args()

    run_experiment(
        noise_rate=args.noise,
        num_epochs=args.epochs,
        save_dir=args.save_dir,
        seed=args.seed,
        batch_size=args.batch_size,
        label_smoothing=args.label_smoothing,
        use_mixup=args.use_mixup,
    )