import torch
from .light_cnn import LightCNN


def build_model(name: str, num_classes: int):
    name = name.lower()

    if name == "light_cnn":
        return LightCNN(num_classes)

    if name == "resnet18":
        from torchvision.models import resnet18, ResNet18_Weights
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        return model

    raise ValueError("name must be one of: resnet18 / light_cnn")