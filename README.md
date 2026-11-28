# UMUD 超声肌肉结构测量

从一组肌肉超声图像估计羽状角（PA，度）、肌束长度（FL，毫米）和肌肉厚度（MT，毫米）。比赛记录中，基线公开榜分数为 **0.33640**，最终版本为 **0.32843**，降低了 **0.00797**。分数越低越好。该记录对应公开榜，私榜成绩未知。

### 方法

1. 读取图像中的标尺，结合 OCR 和同组图像估算横纵两个方向的像素比例。
2. 使用两套带 ResNet34 编码器的 U-Net，分别预测腱膜和肌束的概率图，合并原图与水平翻转的预测。
3. 将像素坐标转换为毫米，拟合浅层和深层腱膜。用两层腱膜的距离估计 MT，用肌束与深层腱膜的夹角及同组图像的深度拟合估计 PA。
4. 最终版本把用于计算 FL 的线段截到两层腱膜的内边缘，对有效长度取加权中位数。采用原始毫米值，移除了基线使用的 0.9 系数。PA、MT 与图像顺序沿用基线。若整张图缺少有效肌束或出现新的越界截断，程序会报告失败。

### 从原图生成提交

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

### 快速验证与结果核对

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

### 其他代码

`app/` 和 `configs/` 保留数据审计、分割基线训练、几何测量和提交格式检查。可用 `python app/segmentation.py train --help` 查看训练参数，用 `python -m unittest discover -s app` 运行该目录的测试。最终提交使用上表列出的公开权重。
