\# CIFAR-10 彩色图像分类



本项目使用 PyTorch 完成 CIFAR-10 彩色图像十分类，实现了从数据加载、训练与验证、最佳模型保存，到独立测试和结果分析的完整深度学习流程。



该项目是大创项目《手语识别》的阶段性学习任务，用于掌握 Dataset、DataLoader、卷积神经网络以及标准训练流程。



\## 一、分类类别



CIFAR-10 包含以下 10 个类别：



1\. airplane（飞机）

2\. automobile（汽车）

3\. bird（鸟）

4\. cat（猫）

5\. deer（鹿）

6\. dog（狗）

7\. frog（青蛙）

8\. horse（马）

9\. ship（船）

10\. truck（卡车）



\## 二、数据集划分



| 数据子集 | 图片数量 | 用途 |

|---|---:|---|

| 训练集 | 45,000 | 更新模型参数 |

| 验证集 | 5,000 | 选择最佳模型 |

| 测试集 | 10,000 | 最终性能评估 |



测试集不会参与模型训练和最佳模型选择。



\## 三、运行环境



\- Windows

\- Python 3.10

\- PyTorch 2.12.0.dev20260408+cu128

\- torchvision 0.27.0.dev20260407+cu128

\- CUDA 12.8

\- NVIDIA GeForce RTX 5070 Laptop GPU

\- Conda 环境：`handsign`



\## 四、项目结构



```text

CIFAR10/

├─ train\_cifar10.py

├─ README.md

├─ .gitignore

├─ CIFAR10\_experiment\_report\_zh.docx

├─ data/                       # CIFAR-10 数据集，不上传

├─ runs/                       # TensorBoard 日志，不上传

└─ outputs/

&#x20;  ├─ training\_history.csv

&#x20;  ├─ test\_results.csv

&#x20;  ├─ confusion\_matrix.csv

&#x20;  ├─ run\_config.json

&#x20;  ├─ best\_cifar10\_model.pth   # 最佳模型，不上传

&#x20;  └─ last\_cifar10\_model.pth   # 最后一轮模型，不上传

五、运行方法

1\. 激活 Conda 环境

conda activate handsign

2\. 进入项目目录

cd /d D:\\dachuang\\MYpytor\\CIFAR10

3\. 正式训练 20 轮

python train\_cifar10.py --epochs 20



程序会自动完成：



CIFAR-10 数据集下载和加载

训练集与验证集划分

数据增强

CNN 模型训练

验证集评估

最佳模型保存

测试集最终评估

CSV 和 JSON 结果导出

TensorBoard 日志记录

六、实验结果

指标	结果

最佳验证准确率	87.70%

最佳轮次	第 19 轮

测试准确率	86.51%

测试损失	0.3922

总训练耗时	104.6 秒

可训练参数量	1,148,874



各类别中，卡车、船和汽车的识别准确率较高；猫、鸟和狗的识别难度相对较大。



最明显的误分类是猫与狗之间的混淆。



七、输出文件说明

training\_history.csv：每轮训练与验证指标

test\_results.csv：总体及各类别测试结果

confusion\_matrix.csv：测试集混淆矩阵

run\_config.json：训练环境和参数配置

best\_cifar10\_model.pth：验证准确率最高的模型

last\_cifar10\_model.pth：最后一轮训练模型



模型文件、原始数据集和 TensorBoard 日志因体积较大，不上传到 GitHub。



八、实验报告



完整实验报告：



CIFAR-10 彩色图像分类实验报告



九、与手语识别项目的联系



本实验掌握的 Dataset、DataLoader、训练、验证、测试、模型保存和指标分析流程，可以继续用于静态手势识别。



动态手语识别还需要处理动作的时间顺序，后续将把 MediaPipe 提取的 \[T, 75, 4] 骨骼序列输入时序模型进行训练。



十、后续计划

学习 Git 和 GitHub

学习 Linux 服务器基础

阅读 HaGRID 论文

独立运行手势识别公开代码

开展开放集手势识别实验



保存并关闭记事本。



\## 3. 检查准备上传的全部文件



运行：



```bat

git status --short --untracked-files=all



先不要执行 git add。把结果发给我，我们重点确认：



没有 data/

没有 runs/

没有任何 .pth

outputs 中只包含 CSV 和 JSON 等小文件

