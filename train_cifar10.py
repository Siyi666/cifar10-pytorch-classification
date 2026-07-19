"""
CIFAR-10 彩色图像分类：训练、验证、测试完整流程

这个脚本适合第一次独立完成 PyTorch 公开数据集分类实验，包含：

1. 自动下载 CIFAR-10；
2. 把官方 50000 张训练图片固定划分为：
       训练集 45000 张
       验证集  5000 张
3. 保留官方 10000 张测试图片，只在训练结束后测试一次；
4. 使用自定义 CNN、交叉熵损失和 AdamW 优化器；
5. 支持 NVIDIA GPU 和自动混合精度；
6. 每轮统计训练/验证损失与准确率；
7. 自动保存验证准确率最高的模型；
8. 训练结束后测试最佳模型，并统计每个类别的准确率；
9. 保存训练历史 CSV、测试结果 CSV 和 TensorBoard 日志。

推荐运行顺序：

    第一次只验证流程：
    python train_cifar10.py --smoke-test

    流程通过后正式训练：
    python train_cifar10.py --epochs 20

    查看 TensorBoard：
    tensorboard --logdir D:\\dachuang\\MYpytor\\CIFAR10\\runs

重要说明：

- 冒烟测试只取少量图片并训练 1 轮，准确率低是正常现象。
- 正式训练默认运行 20 轮；第一次目标是完整跑通，不追求论文级精度。
- CIFAR-10 图片为 32×32 彩色图片，共 10 个类别。
- 当前脚本不会修改之前的 MediaPipe 工程。
"""

import argparse
import csv
import json
import random
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10


# [MODIFIED] 不再在文件顶层导入 SummaryWriter。
# Windows 的 DataLoader 会让子进程重新导入本文件；顶层导入 TensorBoard
# 会让每个 worker 都初始化一次相关组件，从而重复打印 oneDNN 信息。


# ============================================================
# 1. 固定配置
# ============================================================

# [ADDED] 新任务使用独立工程目录，不改动 7.19 的 MediaPipe 文件。
DEFAULT_PROJECT_DIR = Path(r"D:\dachuang\MYpytor\CIFAR10")

# CIFAR-10 的十个英文类别名称，顺序不能随意改变。
CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

# 与上面一一对应的中文名称，只用于打印结果。
CIFAR10_CLASSES_ZH = (
    "飞机",
    "汽车",
    "鸟",
    "猫",
    "鹿",
    "狗",
    "青蛙",
    "马",
    "船",
    "卡车",
)

# [ADDED] CIFAR-10 常用的 RGB 三通道均值和标准差。
# Normalize 可以理解为把三个颜色通道调整到更适合神经网络学习的范围。
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# 冒烟测试只使用少量数据，目的是尽快发现路径或代码错误。
SMOKE_TRAIN_SAMPLES = 2048
SMOKE_VAL_SAMPLES = 512
SMOKE_TEST_SAMPLES = 512


# ============================================================
# 2. 命令行参数
# ============================================================

def parse_arguments():
    """读取命令行参数，让常用设置不必进入代码内部修改。"""
    parser = argparse.ArgumentParser(
        description="使用 PyTorch 完成 CIFAR-10 分类训练。"
    )

    parser.add_argument(
        "--project-dir",
        type=Path,
        default=DEFAULT_PROJECT_DIR,
        help="工程目录，默认 D:\\dachuang\\MYpytor\\CIFAR10。",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="正式训练轮数，默认 20。",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="每批图片数量，默认 128。",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="初始学习率，默认 0.001。",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0005,
        help="AdamW 权重衰减，默认 0.0005。",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="DataLoader 子进程数量；Windows 报错时可改为 0。",
    )
    parser.add_argument(
        "--val-size",
        type=int,
        default=5000,
        help="从官方训练集划出的验证图片数，默认 5000。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子，默认 42。",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="只用少量数据训练 1 轮，先验证完整流程。",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="禁止自动下载；仅在数据已经完整下载时使用。",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="强制使用 CPU，用于排查 GPU 问题。",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="关闭 GPU 自动混合精度。",
    )

    return parser.parse_args()


def validate_arguments(args) -> None:
    """在创建数据集之前检查参数，尽早给出容易理解的错误。"""
    problems = []

    if args.epochs <= 0:
        problems.append("--epochs 必须大于 0。")
    if args.batch_size <= 0:
        problems.append("--batch-size 必须大于 0。")
    if args.learning_rate <= 0:
        problems.append("--learning-rate 必须大于 0。")
    if args.weight_decay < 0:
        problems.append("--weight-decay 不能小于 0。")
    if args.num_workers < 0:
        problems.append("--num-workers 不能小于 0。")
    if not 1 <= args.val_size < 50000:
        problems.append("--val-size 必须在 1 到 49999 之间。")

    if problems:
        details = "\n".join(f"  - {problem}" for problem in problems)
        raise ValueError(f"参数检查失败：\n{details}")


# ============================================================
# 3. 随机种子与数据集
# ============================================================

def set_random_seed(seed: int) -> None:
    """
    固定常见随机来源。

    随机种子像“固定洗牌方式”：相同代码和相同种子下，训练集与验证集
    的划分保持一致，便于比较不同实验。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # 这里优先可复现性，所以不启用会动态选择算法的 benchmark。
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """给每个 DataLoader 子进程设置不同但可复现的随机种子。"""
    del worker_id  # worker_id 已经包含在 torch.initial_seed() 中。
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class DatasetWithTransform(Dataset):
    """
    为同一个基础数据集应用不同的图片变换。

    为什么需要这一层：

    - 训练集需要随机裁剪、随机翻转，帮助模型见到更多变化；
    - 验证集不能随机变化，否则每次验证的考题不完全相同；
    - 两者仍然来自同一个 CIFAR-10 官方训练集。
    """

    def __init__(self, base_dataset, indices, transform=None):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        """返回当前数据子集包含多少张图片。"""
        return len(self.indices)

    def __getitem__(self, item_index):
        """根据子集序号读取一张图片和对应类别编号。"""
        original_index = self.indices[item_index]
        image, label = self.base_dataset[original_index]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def build_transforms():
    """创建训练变换和验证/测试变换。"""
    train_transform = transforms.Compose(
        [
            # 在四周补 4 个像素后随机裁回 32×32。
            transforms.RandomCrop(32, padding=4),

            # CIFAR-10 的物体类别左右翻转后含义不变，因此可以使用。
            # 注意：未来若手势类别区分左右手，不能机械照搬此增强。
            transforms.RandomHorizontalFlip(),

            # PIL 图片 -> [3, 32, 32] 的 float Tensor，数值约在 [0, 1]。
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    evaluation_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    return train_transform, evaluation_transform


def build_datasets(data_dir: Path, args):
    """下载 CIFAR-10，固定划分训练/验证集，并返回三个数据集。"""
    train_transform, evaluation_transform = build_transforms()
    allow_download = not args.no_download

    print("\n正在检查 CIFAR-10 数据集……")
    print(f"数据目录：{data_dir}")
    print(f"自动下载：{'允许' if allow_download else '禁止'}")

    # 基础数据集不设置 transform，之后由 DatasetWithTransform 分别处理。
    base_train_dataset = CIFAR10(
        root=str(data_dir),
        train=True,
        transform=None,
        download=allow_download,
    )
    base_test_dataset = CIFAR10(
        root=str(data_dir),
        train=False,
        transform=None,
        download=allow_download,
    )

    total_train_samples = len(base_train_dataset)
    total_test_samples = len(base_test_dataset)

    if total_train_samples != 50000:
        raise ValueError(
            "CIFAR-10 官方训练集数量异常："
            f"预期 50000，实际 {total_train_samples}。"
        )
    if total_test_samples != 10000:
        raise ValueError(
            "CIFAR-10 官方测试集数量异常："
            f"预期 10000，实际 {total_test_samples}。"
        )

    # randperm 相当于把 0~49999 的图片编号随机洗牌。
    split_generator = torch.Generator().manual_seed(args.seed)
    shuffled_indices = torch.randperm(
        total_train_samples,
        generator=split_generator,
    ).tolist()

    validation_indices = shuffled_indices[:args.val_size]
    training_indices = shuffled_indices[args.val_size:]
    test_indices = list(range(total_test_samples))

    effective_epochs = args.epochs

    if args.smoke_test:
        # [ADDED] 冒烟测试只缩小数据量，不改变训练代码本身。
        training_indices = training_indices[:SMOKE_TRAIN_SAMPLES]
        validation_indices = validation_indices[:SMOKE_VAL_SAMPLES]
        test_indices = test_indices[:SMOKE_TEST_SAMPLES]
        effective_epochs = 1

    train_dataset = DatasetWithTransform(
        base_train_dataset,
        training_indices,
        train_transform,
    )
    validation_dataset = DatasetWithTransform(
        base_train_dataset,
        validation_indices,
        evaluation_transform,
    )
    test_dataset = DatasetWithTransform(
        base_test_dataset,
        test_indices,
        evaluation_transform,
    )

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        effective_epochs,
    )


def build_data_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    use_cuda: bool,
    seed: int,
):
    """创建 DataLoader，并兼顾 Windows 与 GPU 训练。"""
    loader_generator = torch.Generator().manual_seed(seed)

    loader_arguments = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": use_cuda,
        "drop_last": False,
        "worker_init_fn": seed_worker,
        "generator": loader_generator,
    }

    if num_workers > 0:
        # 子进程在多轮训练之间保持存在，减少反复启动的时间。
        loader_arguments["persistent_workers"] = True
        loader_arguments["prefetch_factor"] = 2

    return DataLoader(**loader_arguments)


# ============================================================
# 4. CNN 模型
# ============================================================

class CifarCNN(nn.Module):
    """
    适用于 32×32 彩色图片的卷积神经网络。

    三个卷积阶段可以类比为三轮信息整理：

    - 第一阶段关注边缘、颜色等简单特征；
    - 第二阶段组合成纹理和局部形状；
    - 第三阶段组合成更完整的物体结构；
    - 分类层根据最终特征输出十个类别分数。
    """

    def __init__(self, number_of_classes: int = 10):
        super().__init__()

        self.features = nn.Sequential(
            # 输入：[N, 3, 32, 32]
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.10),

            # 尺寸：[N, 64, 16, 16] -> [N, 128, 8, 8]
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.15),

            # 尺寸：[N, 128, 8, 8] -> [N, 256, 4, 4]
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.20),
        )

        self.classifier = nn.Sequential(
            # 每个通道压缩成一个数：[N, 256, 4, 4] -> [N, 256, 1, 1]
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=0.30),
            nn.Linear(256, number_of_classes),
        )

        self.initialize_weights()

    def initialize_weights(self) -> None:
        """为卷积层和全连接层设置常用的初始权重。"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, images):
        """定义数据从输入图片到十个类别分数的前向传播。"""
        features = self.features(images)
        logits = self.classifier(features)
        return logits


# ============================================================
# 5. 单轮训练与评估
# ============================================================

def create_gradient_scaler(use_amp: bool):
    """创建混合精度梯度缩放器，并兼容新旧 PyTorch 写法。"""
    try:
        # 当前 PyTorch 推荐写法。
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        # 兼容较旧版本；用户当前版本通常不会进入这里。
        return torch.cuda.amp.GradScaler(enabled=use_amp)


def automatic_precision_context(use_amp: bool):
    """GPU 时开启 float16 自动混合精度，CPU 时返回普通上下文。"""
    if use_amp:
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        )

    return nullcontext()


def train_one_epoch(
    model,
    data_loader,
    loss_function,
    optimizer,
    gradient_scaler,
    device,
    use_amp: bool,
):
    """完成一整轮训练，返回平均损失和准确率。"""
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    use_non_blocking = device.type == "cuda"

    for images, labels in data_loader:
        images = images.to(device, non_blocking=use_non_blocking)
        labels = labels.to(device, non_blocking=use_non_blocking)

        # 清空上一批次留下的梯度。
        optimizer.zero_grad(set_to_none=True)

        with automatic_precision_context(use_amp):
            logits = model(images)
            loss = loss_function(logits, labels)

        # scaler 在 AMP 开启时缩放梯度；关闭时行为等价于普通反向传播。
        gradient_scaler.scale(loss).backward()
        gradient_scaler.step(optimizer)
        gradient_scaler.update()

        batch_size = labels.size(0)
        predictions = logits.argmax(dim=1)

        total_loss += float(loss.item()) * batch_size
        total_correct += int((predictions == labels).sum().item())
        total_samples += batch_size

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return average_loss, accuracy


@torch.inference_mode()
def evaluate(
    model,
    data_loader,
    loss_function,
    device,
    use_amp: bool,
    collect_per_class: bool = False,
):
    """在验证集或测试集上评估，不计算梯度、不修改模型参数。"""
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    use_non_blocking = device.type == "cuda"

    class_correct = torch.zeros(len(CIFAR10_CLASSES), dtype=torch.int64)
    class_total = torch.zeros(len(CIFAR10_CLASSES), dtype=torch.int64)
    confusion_matrix = torch.zeros(
        (len(CIFAR10_CLASSES), len(CIFAR10_CLASSES)),
        dtype=torch.int64,
    )

    for images, labels in data_loader:
        images = images.to(device, non_blocking=use_non_blocking)
        labels = labels.to(device, non_blocking=use_non_blocking)

        with automatic_precision_context(use_amp):
            logits = model(images)
            loss = loss_function(logits, labels)

        predictions = logits.argmax(dim=1)
        batch_size = labels.size(0)

        total_loss += float(loss.item()) * batch_size
        total_correct += int((predictions == labels).sum().item())
        total_samples += batch_size

        if collect_per_class:
            labels_cpu = labels.detach().cpu()
            predictions_cpu = predictions.detach().cpu()

            class_total += torch.bincount(
                labels_cpu,
                minlength=len(CIFAR10_CLASSES),
            )
            correct_labels = labels_cpu[predictions_cpu == labels_cpu]
            class_correct += torch.bincount(
                correct_labels,
                minlength=len(CIFAR10_CLASSES),
            )

            # 行表示真实类别，列表示模型预测类别。
            flat_indices = (
                labels_cpu * len(CIFAR10_CLASSES) + predictions_cpu
            )
            confusion_matrix += torch.bincount(
                flat_indices,
                minlength=len(CIFAR10_CLASSES) ** 2,
            ).reshape(len(CIFAR10_CLASSES), len(CIFAR10_CLASSES))

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return (
        average_loss,
        accuracy,
        class_correct,
        class_total,
        confusion_matrix,
    )


# ============================================================
# 6. 文件保存函数
# ============================================================

def write_history_csv(history, history_path: Path) -> None:
    """保存每轮训练记录；每轮覆盖更新，程序中断时也能保留已有结果。"""
    field_names = [
        "epoch",
        "learning_rate",
        "train_loss",
        "train_accuracy",
        "validation_loss",
        "validation_accuracy",
        "epoch_seconds",
        "is_best",
    ]

    with history_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(history)


def save_checkpoint(
    checkpoint_path: Path,
    epoch: int,
    model,
    optimizer,
    scheduler,
    validation_accuracy: float,
    args,
) -> None:
    """保存模型参数以及以后继续分析时需要的基本信息。"""
    checkpoint = {
        "epoch": epoch,
        "model_name": "CifarCNN",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "validation_accuracy": validation_accuracy,
        "class_names": CIFAR10_CLASSES,
        "class_names_zh": CIFAR10_CLASSES_ZH,
        "normalization_mean": CIFAR10_MEAN,
        "normalization_std": CIFAR10_STD,
        "training_arguments": vars(args),
    }
    torch.save(checkpoint, checkpoint_path)


def load_checkpoint(checkpoint_path: Path, device):
    """读取检查点；兼容支持或不支持 weights_only 参数的版本。"""
    try:
        return torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


def write_test_results(
    result_path: Path,
    test_loss: float,
    test_accuracy: float,
    class_correct,
    class_total,
) -> None:
    """把整体测试结果和每类准确率写入 CSV。"""
    field_names = [
        "class_index",
        "class_name",
        "class_name_zh",
        "correct",
        "total",
        "accuracy",
        "overall_test_loss",
        "overall_test_accuracy",
    ]

    with result_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=field_names)
        writer.writeheader()

        for class_index, class_name in enumerate(CIFAR10_CLASSES):
            correct = int(class_correct[class_index].item())
            total = int(class_total[class_index].item())
            class_accuracy = correct / total if total > 0 else 0.0

            writer.writerow(
                {
                    "class_index": class_index,
                    "class_name": class_name,
                    "class_name_zh": CIFAR10_CLASSES_ZH[class_index],
                    "correct": correct,
                    "total": total,
                    "accuracy": f"{class_accuracy:.8f}",
                    "overall_test_loss": f"{test_loss:.8f}",
                    "overall_test_accuracy": f"{test_accuracy:.8f}",
                }
            )


def write_confusion_matrix(
    matrix_path: Path,
    confusion_matrix,
) -> None:
    """保存混淆矩阵：查看哪些类别最容易互相混淆。"""
    with matrix_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["true\\pred", *CIFAR10_CLASSES])

        for class_index, row in enumerate(confusion_matrix.tolist()):
            writer.writerow([CIFAR10_CLASSES[class_index], *row])


def create_tensorboard_writer(log_directory: Path):
    """
    只在主进程真正需要时导入并创建 TensorBoard 写入器。

    TensorBoard 缺失时返回 None，训练、验证和模型保存仍可正常进行。
    """
    try:
        # [ADDED] 延迟导入：DataLoader 子进程只定义函数，不执行这里。
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return None

    return SummaryWriter(log_dir=str(log_directory))


def save_run_configuration(
    config_path: Path,
    args,
    device,
    effective_epochs: int,
    train_size: int,
    validation_size: int,
    test_size: int,
) -> None:
    """保存本次环境和参数，便于写实验报告与复现实验。"""
    configuration = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "pytorch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else None
        ),
        "effective_epochs": effective_epochs,
        "train_size": train_size,
        "validation_size": validation_size,
        "test_size": test_size,
        "arguments": vars(args),
    }

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(configuration, file, ensure_ascii=False, indent=2, default=str)


# ============================================================
# 7. 主程序
# ============================================================

def main() -> None:
    """执行数据准备、训练、验证、测试和文件保存完整流程。"""
    args = parse_arguments()
    validate_arguments(args)
    set_random_seed(args.seed)

    project_dir = args.project_dir
    data_dir = project_dir / "data"
    output_dir = project_dir / "outputs"
    tensorboard_root = project_dir / "runs"

    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_root.mkdir(parents=True, exist_ok=True)

    cuda_can_be_used = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if cuda_can_be_used else "cpu")
    use_amp = cuda_can_be_used and not args.no_amp

    print("=" * 76)
    print("CIFAR-10 彩色图像分类：训练 + 验证 + 测试")
    print("=" * 76)
    print(f"PyTorch：{torch.__version__}")
    print(f"torchvision：{torchvision.__version__}")
    print(f"项目目录：{project_dir}")
    print(f"运行设备：{device}")

    if device.type == "cuda":
        print(f"显卡名称：{torch.cuda.get_device_name(0)}")
        print(f"PyTorch CUDA：{torch.version.cuda}")

    print(f"自动混合精度：{'开启' if use_amp else '关闭'}")
    print(f"运行模式：{'冒烟测试' if args.smoke_test else '正式训练'}")

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        effective_epochs,
    ) = build_datasets(data_dir, args)

    print("\n数据划分完成：")
    print(f"训练集：{len(train_dataset)} 张")
    print(f"验证集：{len(validation_dataset)} 张")
    print(f"测试集：{len(test_dataset)} 张")
    print(f"实际训练轮数：{effective_epochs}")

    train_loader = build_data_loader(
        train_dataset,
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        use_cuda=cuda_can_be_used,
        seed=args.seed,
    )
    validation_loader = build_data_loader(
        validation_dataset,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        use_cuda=cuda_can_be_used,
        seed=args.seed + 1,
    )
    test_loader = build_data_loader(
        test_dataset,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        use_cuda=cuda_can_be_used,
        seed=args.seed + 2,
    )

    model = CifarCNN(number_of_classes=len(CIFAR10_CLASSES)).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # CosineAnnealingLR 会让学习率随训练逐渐降低，后期更新更细致。
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=effective_epochs,
    )
    gradient_scaler = create_gradient_scaler(use_amp)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    print(f"模型可训练参数：{trainable_parameters:,}")

    run_name = datetime.now().strftime("cifar10_%Y%m%d_%H%M%S")
    tensorboard_dir = tensorboard_root / run_name
    # [MODIFIED] TensorBoard 只在 Windows 主进程中延迟导入和创建。
    writer = create_tensorboard_writer(tensorboard_dir)

    if writer is None:
        print("TensorBoard：未启用（不影响训练）。")
    else:
        print(f"TensorBoard 日志：{tensorboard_dir}")

    best_model_path = output_dir / "best_cifar10_model.pth"
    last_model_path = output_dir / "last_cifar10_model.pth"
    history_path = output_dir / "training_history.csv"
    test_result_path = output_dir / "test_results.csv"
    confusion_matrix_path = output_dir / "confusion_matrix.csv"
    run_config_path = output_dir / "run_config.json"

    save_run_configuration(
        run_config_path,
        args,
        device,
        effective_epochs,
        len(train_dataset),
        len(validation_dataset),
        len(test_dataset),
    )

    best_validation_accuracy = -1.0
    history = []
    training_start_time = time.perf_counter()

    print("\n开始训练……")

    for epoch in range(1, effective_epochs + 1):
        epoch_start_time = time.perf_counter()
        current_learning_rate = optimizer.param_groups[0]["lr"]

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            loss_function,
            optimizer,
            gradient_scaler,
            device,
            use_amp,
        )
        (
            validation_loss,
            validation_accuracy,
            _,
            _,
            _,
        ) = evaluate(
            model,
            validation_loader,
            loss_function,
            device,
            use_amp,
            collect_per_class=False,
        )

        is_best = validation_accuracy > best_validation_accuracy

        if is_best:
            best_validation_accuracy = validation_accuracy
            save_checkpoint(
                best_model_path,
                epoch,
                model,
                optimizer,
                scheduler,
                validation_accuracy,
                args,
            )

        # last 模型每轮覆盖一次，记录训练进行到的最后位置。
        save_checkpoint(
            last_model_path,
            epoch,
            model,
            optimizer,
            scheduler,
            validation_accuracy,
            args,
        )

        epoch_seconds = time.perf_counter() - epoch_start_time
        history.append(
            {
                "epoch": epoch,
                "learning_rate": f"{current_learning_rate:.10f}",
                "train_loss": f"{train_loss:.8f}",
                "train_accuracy": f"{train_accuracy:.8f}",
                "validation_loss": f"{validation_loss:.8f}",
                "validation_accuracy": f"{validation_accuracy:.8f}",
                "epoch_seconds": f"{epoch_seconds:.3f}",
                "is_best": int(is_best),
            }
        )
        write_history_csv(history, history_path)

        if writer is not None:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/validation", validation_loss, epoch)
            writer.add_scalar("Accuracy/train", train_accuracy, epoch)
            writer.add_scalar(
                "Accuracy/validation",
                validation_accuracy,
                epoch,
            )
            writer.add_scalar(
                "LearningRate",
                current_learning_rate,
                epoch,
            )

        print(
            f"Epoch {epoch:>2}/{effective_epochs} | "
            f"lr={current_learning_rate:.6f} | "
            f"train loss={train_loss:.4f}, acc={train_accuracy:.2%} | "
            f"val loss={validation_loss:.4f}, acc={validation_accuracy:.2%} | "
            f"{epoch_seconds:.1f}s"
            + (" | 保存最佳模型" if is_best else "")
        )

        # 本轮记录完成后再更新下一轮使用的学习率。
        scheduler.step()

    total_training_seconds = time.perf_counter() - training_start_time

    if writer is not None:
        writer.flush()
        writer.close()

    if not best_model_path.is_file():
        raise FileNotFoundError("训练结束后没有找到最佳模型文件。")

    print("\n正在读取最佳模型并进行最终测试……")
    best_checkpoint = load_checkpoint(best_model_path, device)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    (
        test_loss,
        test_accuracy,
        class_correct,
        class_total,
        confusion_matrix,
    ) = evaluate(
        model,
        test_loader,
        loss_function,
        device,
        use_amp,
        collect_per_class=True,
    )

    write_test_results(
        test_result_path,
        test_loss,
        test_accuracy,
        class_correct,
        class_total,
    )
    write_confusion_matrix(confusion_matrix_path, confusion_matrix)

    # 取测试集第一张图片演示一次单张预测。
    sample_image, sample_label = test_dataset[0]
    # [ADDED] 单张预测也不需要梯度，避免保存无用的计算图。
    with torch.inference_mode():
        sample_logits = model(
            sample_image.unsqueeze(0).to(device)
        )
    sample_prediction = int(sample_logits.argmax(dim=1).item())

    print("\n" + "=" * 76)
    print("训练与测试完成")
    print("=" * 76)
    print(
        f"最佳验证准确率：{best_validation_accuracy:.2%} "
        f"（第 {best_checkpoint['epoch']} 轮）"
    )
    print(f"测试损失：{test_loss:.4f}")
    print(f"测试准确率：{test_accuracy:.2%}")
    print(f"总训练耗时：{total_training_seconds:.1f} 秒")

    print("\n各类别测试准确率：")
    for class_index, class_name in enumerate(CIFAR10_CLASSES):
        correct = int(class_correct[class_index].item())
        total = int(class_total[class_index].item())
        class_accuracy = correct / total if total > 0 else 0.0
        print(
            f"  {class_index}: {class_name:<10} "
            f"({CIFAR10_CLASSES_ZH[class_index]:<2}) "
            f"{correct:>4}/{total:<4} = {class_accuracy:.2%}"
        )

    print("\n单张预测演示（测试集第1张）：")
    print(
        "真实类别："
        f"{CIFAR10_CLASSES[sample_label]} "
        f"({CIFAR10_CLASSES_ZH[sample_label]})"
    )
    print(
        "预测类别："
        f"{CIFAR10_CLASSES[sample_prediction]} "
        f"({CIFAR10_CLASSES_ZH[sample_prediction]})"
    )

    print("\n输出文件：")
    print(f"最佳模型：{best_model_path}")
    print(f"最后模型：{last_model_path}")
    print(f"训练记录：{history_path}")
    print(f"测试结果：{test_result_path}")
    print(f"混淆矩阵：{confusion_matrix_path}")
    print(f"运行配置：{run_config_path}")

    if args.smoke_test:
        print(
            "\n冒烟测试已通过。当前准确率不代表正式结果，"
            "下一步运行：python train_cifar10.py --epochs 20"
        )


if __name__ == "__main__":
    # Windows 使用多个 DataLoader worker 时必须保留这个 main 保护。
    try:
        main()
    except KeyboardInterrupt:
        print("\n用户手动中止训练。已经写出的模型和 CSV 不会被删除。")
    except Exception as error:
        print("\n程序运行失败。")
        print(f"错误类型：{type(error).__name__}")
        print(f"错误信息：{error}")
        print(
            "\n请不要直接重装环境。把从‘程序运行失败’开始的完整输出"
            "发给我，我会先解释原因，再告诉你修改位置。"
        )
        raise
