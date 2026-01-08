import yaml
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.garbage_dataset import build_imagefolder_datasets
from src.models import build_model
from src.utils import set_seed, get_device


def accuracy(logits, y):
    pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()


def run_one_epoch(model, loader, criterion, optimizer, device, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_acc = 0.0
    n = 0

    for x, y in tqdm(loader, leave=False):
        x, y = x.to(device), y.to(device)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = criterion(logits, y)

            if train:
                loss.backward()
                optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy(logits, y) * bs
        n += bs

    return total_loss / n, total_acc / n


def main():
    with open("src/configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = get_device()
    print("Using device:", device)

    processed_dir = cfg["data"]["processed_dir"]
    img_size = cfg["train"]["img_size"]
    batch_size = cfg["train"]["batch_size"]
    num_workers = cfg["train"]["num_workers"]
    epochs = cfg["train"]["epochs"]
    lr = cfg["train"]["lr"]
    augment_mode = cfg["augment"]["mode"]

    # 你可以在这里改成 resnet18 或 light_cnn
    model_name = cfg.get("model", "resnet18")

    train_ds, val_ds, _ = build_imagefolder_datasets(processed_dir, img_size, augment_mode)
    num_classes = len(train_ds.classes)
    print("Classes:", train_ds.classes)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_model(model_name, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0
    for ep in range(1, epochs + 1):
        tr_loss, tr_acc = run_one_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va_loss, va_acc = run_one_epoch(model, val_loader, criterion, device=device, optimizer=None, train=False)

        print(f"Epoch {ep:02d} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            ckpt_path = f"outputs/checkpoints/best_{model_name}_{augment_mode}.pth"
            torch.save({
                "model_name": model_name,
                "num_classes": num_classes,
                "classes": train_ds.classes,
                "state_dict": model.state_dict(),
            }, ckpt_path)
            print("Saved best checkpoint:", ckpt_path)

    print("Best val acc:", best_val_acc)


if __name__ == "__main__":
    main()