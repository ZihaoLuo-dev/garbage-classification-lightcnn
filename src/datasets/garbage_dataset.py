from torchvision import datasets, transforms


def build_transforms(img_size: int, mode: str):
    if mode == "none":
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
    elif mode == "basic":
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ])
    elif mode == "strong":
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),

            transforms.ToTensor(),
            transforms.RandomErasing(p=0.25),
        ])
    else:
        raise ValueError("mode must be one of: none/basic/strong")

    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    return train_tf, val_tf


def build_imagefolder_datasets(processed_dir: str, img_size: int, augment_mode: str):
    train_tf, val_tf = build_transforms(img_size, augment_mode)

    train_ds = datasets.ImageFolder(f"{processed_dir}/train", transform=train_tf)
    val_ds = datasets.ImageFolder(f"{processed_dir}/val", transform=val_tf)
    test_ds = datasets.ImageFolder(f"{processed_dir}/test", transform=val_tf)

    return train_ds, val_ds, test_ds