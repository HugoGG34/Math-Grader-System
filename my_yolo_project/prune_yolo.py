import torch
import torch.nn.utils.prune as prune
from ultralytics import YOLO

# 1. 加载模型
model = YOLO("/workspace/runs/detect/train2/weights/best.pt")
net = model.model

print("=== 开始非结构化剪枝 (L1 Unstructured) ===")

# 2. 遍历所有卷积层，将 30% 最小权重的连接设为 0
parameters_to_prune = []
for module in net.modules():
    if isinstance(module, torch.nn.Conv2d):
        parameters_to_prune.append((module, 'weight'))

# 全局剪枝：在所有卷积层中统一剪掉 30%
prune.global_unstructured(
    parameters_to_prune,
    pruning_method=prune.L1Unstructured,
    amount=0.3,
)

# 3. 统计稀疏度
total_params = 0
zero_params = 0
for module in net.modules():
    if isinstance(module, torch.nn.Conv2d):
        total_params += module.weight.nelement()
        zero_params += torch.sum(module.weight == 0)

print(f"卷积层总参数量: {total_params}")
print(f"被剪枝(置0)参数量: {zero_params}")
print(f"整体稀疏度 (Sparsity): {100. * zero_params / total_params:.2f}%")

# 4. 永久应用剪枝 (移除 mask) 并保存
for module, _ in parameters_to_prune:
    prune.remove(module, 'weight')

torch.save(net, 'yolo11n_pruned.pt')
print("=== 模型已保存为 yolo11n_pruned.pt ===")
