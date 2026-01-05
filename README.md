# Garbage Classification with Lightweight CNN

本项目为本科毕业设计项目，基于深度学习实现垃圾图像分类，并对轻量化模型在分类精度、模型复杂度和推理效率方面进行了系统对比分析。

## ✨ Features
- 支持 12 类垃圾图像分类
- 基线模型：ResNet-18
- 轻量模型：自设计 LightCNN
- 对比实验：
  - 不同模型性能对比
  - 不同数据增强策略对比
  - 参数量与推理速度对比
- 支持 Apple Silicon（MPS）加速

## 🗂 Project Structure
```text
garbage_cls/
├── src/                # source code
├── data/               # dataset (ignored)
├── outputs/            # logs & checkpoints (ignored)
├── requirements.txt
└── README.md