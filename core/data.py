
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset


class NoisyCIFAR10(Dataset):
    def __init__(self, root, train=True, noise_rate=0.0, seed=42, transform=None):
        self.dataset = datasets.CIFAR10(root=root, train=train, download=True)
        self.transform = transform
        self.targets = list(self.dataset.targets)
        self.original_targets = list(self.dataset.targets)
        self.noisy_indices = set()

        if train and noise_rate > 0:
            rng = np.random.default_rng(seed)
            n = len(self.targets)
            n_noisy = int(noise_rate * n)
            chosen = rng.choice(n, size=n_noisy, replace=False)

            for idx in chosen:
                original = self.targets[idx]
                # pick any label that isn't the correct one
                new_label = rng.choice([c for c in range(10) if c != original])
                self.targets[idx] = int(new_label)
                self.noisy_indices.add(int(idx))

            print(f"Injected {noise_rate*100:.0f}% noise,  {n_noisy} samples flipped")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        img, _ = self.dataset[idx]
        label = self.targets[idx]
        if self.transform:
            img = self.transform(img)
        return img, label, idx  # returning idx is key for memorization tracking


def get_loaders(root="./data", noise_rate=0.0, batch_size=128, seed=42):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    train_set = NoisyCIFAR10(root, train=True, noise_rate=noise_rate,
                              seed=seed, transform=train_transform)
    test_set  = NoisyCIFAR10(root, train=False, noise_rate=0.0,
                              transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set, batch_size=256,
                              shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, test_loader, train_set.noisy_indices