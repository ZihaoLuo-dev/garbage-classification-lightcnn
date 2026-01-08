import torch
import torchvision
import cv2
import sklearn
import yaml

print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("opencv:", cv2.__version__)
print("sklearn:", sklearn.__version__)
print("yaml ok:", yaml.__version__)
print("cuda available:", torch.cuda.is_available())
print("mps available:", torch.backends.mps.is_available())
