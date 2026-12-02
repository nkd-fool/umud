# UMUD 超声肌肉结构测量

从肌肉超声图像估计羽状角（PA，度）、肌束长度（FL，毫米）和肌肉厚度（MT，毫米）。本项目在公开的 U-Net 基线上改进了肌束长度的几何测量，并提供从原始图像推理和从几何缓存回放的两个入口。

## 公开榜结果

| 版本 | 肌束长度的计算方式 | Public LB ↓ |
| --- | --- | ---: |
| 上游方案的本地复现（阶段 78） | 对原始长度乘以经验系数 `0.9` | 0.33640 |
| 最终提交（阶段 80） | 在两层腱膜内边缘之间截取肌束，使用毫米原值 | **0.32843** |

公开榜分数降低 **0.00797**，越低越好。私榜成绩未知。改动集中在 FL，PA、MT 和图像顺序沿用基线。

## 从概率图到毫米

1. 从图像标尺读取刻度，通过 OCR 和同组图像估算横、纵像素比例。两套带 ResNet34 编码器的 U-Net 分别预测腱膜和肌束，合并原图与水平翻转的概率图。
2. 在毫米坐标中拟合浅层、深层腱膜。用腱膜间距估计 MT，结合肌束方向、深层腱膜方向和同组图像的深度拟合估计 PA。以上步骤来自下方署名的上游 notebook 与权重。
3. 对基线接受的肌束线段，将线段与两层腱膜内边缘求交，解出多项式在有效区间内的根。除端点外也检查区间内的二次函数极值，确保截取的整段位于两条内边缘之间。按权重取有效线段长度的中位数，最终 FL 直接使用毫米原值。见 [内边缘求交](solution/inner_border.py) 和 [最终 FL 输出](solution/replay.py)。
4. 对缺交点、次序颠倒、残差过大和区间越界等情形记录具体原因。整张图没有有效肌束，或最终结果引入新的范围裁剪时，推理会报告该图并停止。

## 复现设计与仓库结构

| 位置 | 可核查的实现 |
| --- | --- |
| [原图推理](solution/predict.py) | 校验上游 notebook 和两份权重的 SHA-256。通过 Python 抽象语法树（AST）在内存中插入记录点，捕获原测量函数的交点、曲线和权重。关闭 CUDA 矩阵乘法和 cuDNN 的 TF32。 |
| [OCR 子进程](solution/ocr.py) · [依赖锁](solution/ocr-windows-py310.lock) | 主推理使用 Python 3.13，独立的 Python 3.10 子进程负责 OCR，依赖通过 `--require-hashes` 安装。 |
| [几何回放](solution/replay.py) | 从阶段 78 缓存重新计算 FL，核对图像顺序与基线测量，再写出指定列序和换行符的 CSV。 |
| [应用代码](app/) · [实验配置](configs/) | 包括数据审计、物理尺度盘点、分割训练基线和提交格式契约检查。`solution/` 和 `app/` 共含 6 个 `unittest` 测试模块。 |

## 从原图生成提交

在仓库根目录运行。需要三个外部输入，下载后由命令行传入路径。

| 输入 | 获取位置 |
| --- | --- |
| 测试图像目录 `test_set_v2` | [UMUD 比赛数据](https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data/data) |
| 含 `apo_resnet34_384x576_f0.pt` 和 `fasc_resnet34_384x576_f0.pt` 的目录 | [watehell 的 UMUD R34 权重 v1](https://www.kaggle.com/datasets/watehell/umud-r34-unet-weights/versions/1) |
| 原始下载的 `.ipynb` 文件 | [watehell 的 Physical Scale + U-Net Geometry v1](https://www.kaggle.com/code/watehell/umud-physical-scale-u-net-geometry?scriptVersionId=363357089) |

推理入口校验 notebook 和两份权重的 SHA-256。请使用指定版本的原始下载文件，重新保存 notebook 会改变文件哈希。上游 notebook 提供图像尺度、概率图和基础测量算法，本仓库提供最终的内边缘 FL 算法与运行入口。

以下是 Windows PowerShell 示例。主环境使用 Python 3.13，OCR 使用独立的 Python 3.10 环境。运行前将三个输入放到示例路径，或按实际位置替换参数。历史 GPU 环境使用 PyTorch 2.8.0 + CUDA 12.8。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
py -3.10 -m venv .venv-ocr
.\.venv-ocr\Scripts\python -m pip install --require-hashes -r solution/ocr-windows-py310.lock
.\.venv\Scripts\python solution/predict.py data/test_set_v2 weights physical-scale.ipynb submission.csv --ocr-python .\.venv-ocr\Scripts\python.exe
```

使用完整测试目录运行，物理标尺和 PA 的部分计算依赖同组图像。输出文件须使用新文件名。可用 `--device cpu` 选择 CPU；下方校验值对应历史 GPU 提交。

## 快速验证与结果核对

只验证几何算法需要 Python 和 NumPy。以下命令包含一张人工构造的图像测量轨迹，基线 FL 为 135.000 mm，最终 FL 为 141.667 mm，同时校验 PA、MT 的原始文本和 CSV 换行符。

```powershell
python -m pip install numpy
python -m unittest discover -s solution
```

已有阶段 78 缓存时，可直接重算最终提交。缓存目录需含按基线顺序排列的 `RAW.json` 和每张图的 `0000_geometry.json` 等文件。

```powershell
python solution/replay.py stage78/test stage78/submission_physical78.csv replay.csv
Get-FileHash replay.csv -Algorithm SHA256
```

已用上述 GPU 入口从全部 309 张原始测试图像重新生成提交，也已从阶段 78 缓存独立回放。两条路径的输出均与历史提交逐字节一致。CSV 有 309 行预测，列顺序为 `image_id,pa_deg,fl_mm,mt_mm`。文件的 SHA-256 为 `631ab1f4ec27ea89f2434d1f9303ccec4005c9f8926cdfa0668071f664ace8a7`。

## 分割训练与应用测试

`app/` 和 `configs/` 保留数据审计、分割基线训练、几何测量和提交格式检查。可用 `python app/segmentation.py train --help` 查看训练参数，用 `python -m unittest discover -s app` 运行该目录的测试。最终提交使用上表列出的公开权重。
