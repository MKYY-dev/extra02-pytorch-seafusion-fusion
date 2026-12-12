# MSRS 真实图像融合

在 64 对真实训练图上微调官方 SeAFusion 融合网络，用 24 对独立测试图比较微调前后效果。平均融合损失从 0.4644 降至 0.4563。

[官方 SeAFusion](https://github.com/Linfeng-Tang/SeAFusion/tree/f217e1cd4b1cda8ca505d70cfb98481fac552408) 的 FusionNet.py 及其 MIT 许可一并保留。使用官方 fusionmodel_final.pth 初始化，仅微调融合分支，未训练语义分割器。输入是可见光灰度与红外图，统一为 160×120，每次随机裁取配准的 64×64 图块。Adam 学习率 0.00001，批量 4，固定训练 4 轮。

[MSRS](https://github.com/Linfeng-Tang/MSRS) 官方训练和测试文件分别排序，以 Python random.Random(42) 各自抽样。具体名单见 msrs_files.txt。输出为灰度融合图。损失为强度 L1 加 10 倍 Sobel 梯度 L1，两者分别以两路对应强度或梯度的最大值为目标。ms_test.csv 按测试文件名排序，记录损失、256 级信息熵、标准差和平均梯度，0 表示原权重，1 表示微调后。微调权重为 msrs_finetuned.pth。

![可见光、红外、微调前与微调后](ms.png)

## 复现方法

补充实验使用 Python 3.12、PyTorch 2.6.0 CPU。请在仓库根目录运行以下命令。下载脚本从公开来源获取输入文件，数据集使用须遵守原作者的条款。再次运行会覆盖当前目录下同名结果，建议在新副本中运行。

```bash
cd supplement
python -m pip install -r requirements.txt
python download.py
python msrun.py
```

原始实验脚本和结果仍在仓库根目录。
