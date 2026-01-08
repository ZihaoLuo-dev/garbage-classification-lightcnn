import time
import yaml
import torch
from torch.utils.data import DataLoader

from src.datasets.garbage_dataset import build_imagefolder_datasets
from src.models import build_model
from src.utils import get_device


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_trainable_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def measure_infer_time(model: torch.nn.Module, x: torch.Tensor, device: torch.device,
                       warmup: int = 20, iters: int = 100) -> float:
    model.eval()
    x = x.to(device)

    # warmup（让 MPS/缓存稳定）
    for _ in range(warmup):
        _ = model(x)

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x)

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

    t1 = time.perf_counter()
    avg_ms = (t1 - t0) / iters * 1000.0
    return avg_ms


def main():
    # 读取配置
    with open("src/configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    print("Using device:", device)

    processed_dir = cfg["data"]["processed_dir"]
    img_size = cfg["train"]["img_size"]

    # 用 val 集取一个 batch 作为推理输入（避免随机图像不真实）
    train_ds, val_ds, _ = build_imagefolder_datasets(processed_dir, img_size, augment_mode="none")
    num_classes = len(train_ds.classes)

    loader = DataLoader(val_ds, batch_size=1, shuffle=True, num_workers=0)
    x, y = next(iter(loader))  # x: [1,3,H,W]

    results = []
    for name in ["resnet18", "light_cnn"]:
        model = build_model(name, num_classes).to(device)

        total_p = count_params(model)
        train_p = count_trainable_params(model)
        avg_ms = measure_infer_time(model, x, device=device, warmup=20, iters=100)

        results.append((name, total_p, train_p, avg_ms))

    print("\n=== Model Complexity & Inference Speed ===")
    print(f"{'model':10s} {'params(M)':>10s} {'trainable(M)':>14s} {'infer(ms/img)':>14s}")
    print("-" * 54)
    for name, total_p, train_p, avg_ms in results:
        print(f"{name:10s} {total_p/1e6:10.3f} {train_p/1e6:14.3f} {avg_ms:14.3f}")


if __name__ == "__main__":
    main()