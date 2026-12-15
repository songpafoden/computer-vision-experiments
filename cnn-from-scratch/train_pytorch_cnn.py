import argparse, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# --------------------------
# Model definitions
# --------------------------
class SmallCNN(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        # Baseline Architecture: Conv -> ReLU -> Pool -> Conv -> ReLU -> Pool
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16 if in_channels==1 else 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16 if in_channels==1 else 32, 32 if in_channels==1 else 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        # Two 2x2 pools shrink the input by 4: MNIST 28 -> 7, CIFAR-10 32 -> 8.
        # The classifier must exist before .to(device) and before the optimizer is
        # created; otherwise its weights stay on the CPU and are never updated.
        feat_size = 7 if in_channels==1 else 8
        n_feat = (32 if in_channels==1 else 64) * feat_size * feat_size
        hidden = 128 if in_channels==1 else 256
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_feat, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# --------------------------
# Data
# --------------------------
def get_dataloaders(dataset, batch_size, test_subset=0, data_root="./data"):
    if dataset == "mnist":
        mean, std = (0.1307,), (0.3081,)
        tfm_train = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        tfm_test  = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        train_ds = datasets.MNIST(data_root, train=True, download=True, transform=tfm_train)
        test_ds  = datasets.MNIST(data_root, train=False, download=True, transform=tfm_test)
        in_ch = 1
    elif dataset == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        # CIFAR-10 data augmentation is included here
        tfm_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        tfm_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        train_ds = datasets.CIFAR10(data_root, train=True, download=True, transform=tfm_train)
        test_ds  = datasets.CIFAR10(data_root, train=False, download=True, transform=tfm_test)
        in_ch = 3
    else:
        raise ValueError("dataset must be 'mnist' or 'cifar10'")

    if test_subset > 0:
        test_ds = Subset(test_ds, range(min(test_subset, len(test_ds))))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader, in_ch

# --------------------------
# Train / Eval
# --------------------------
def train_one_epoch(model, loader, device, optimizer, criterion):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        
        loss_sum += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return loss_sum/total, correct/total

@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return loss_sum/total, correct/total

# --------------------------
# Main Execution
# --------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mnist", "cifar10"], required=True)
    ap.add_argument("--epochs", type=int, default=10) 
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--adam", action="store_true", help="use Adam instead of SGD")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_subset", type=int, default=600, help="use only N samples from test set (0 = use all)") 
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, in_ch = get_dataloaders(args.dataset, args.batch_size, args.test_subset)

    model = SmallCNN(in_channels=in_ch, num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    if args.adam:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    
    best_acc = 0.0
    for epoch in range(1, args.epochs+1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, device, optimizer, criterion)
        te_loss, te_acc = evaluate(model, test_loader, device, criterion)
        dt = time.time() - t0
        print(f"[{args.dataset}] Epoch {epoch:02d} | "
              f"train_loss {tr_loss:.4f} acc {tr_acc:.3f} | "
              f"test_loss {te_loss:.4f} acc {te_acc:.3f} | {dt:.1f}s")
        best_acc = max(best_acc, te_acc)
    print(f"Best test accuracy: {best_acc:.3f}")
    
    model.eval()
    
    x, _ = next(iter(test_loader))
    x = x[:1].to(device) # first image
    with torch.no_grad():
        feat1 = model.features[0](x) # after first conv
        act1 = F.relu(feat1)
        
    act = act1.cpu().squeeze(0) # (C, H, W)
    n_filters = min(8, act.shape[0])
    fig, axes = plt.subplots(1, n_filters, figsize=(15, 3))
    for i in range(n_filters):
        axes[i].imshow(act[i], cmap='gray')
        axes[i].set_title(f'Filter {i}')
        axes[i].axis('off')
    plt.show()

if __name__ == "__main__":
    main()
    
    