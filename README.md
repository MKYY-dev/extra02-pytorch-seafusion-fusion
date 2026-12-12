# 附加实验二　红外与可见光图像融合

## 补充实验记录

在 64 对真实训练图上微调官方 SeAFusion 融合网络，用 24 对独立测试图比较微调前后效果。平均融合损失从 0.4644 降至 0.4563。

[查看补充实验的源码、结果与复现说明](supplement/)

---

# 初次实验

## 数据集

脚本生成 96 对训练、24 对验证和 32 对测试样本。参考图为两路输入的等权平均。

## 模型与训练

借鉴 SeAFusion 的轻量双分支演示模型，未加入语义分割监督。Adam，学习率 0.001，批量 8，训练 10 轮。

## 运行方法

使用 Python 3，在当前目录执行以下命令。脚本会训练模型并保存权重。

```bash
python -m pip install -r requirements.txt
python seafusion_fusion.py
```

## 实验结果

合成测试集平均 PSNR 29.7094 dB。该数值表示与合成参考图的接近程度，不能用于评价真实 MSRS 场景。

![训练曲线](training_curves.png)

![测试样例](fusion_results.png)

## 初次实验权重

[下载 SeAFusionLite 参数](https://raw.githubusercontent.com/MKYY-dev/extra02-pytorch-seafusion-fusion/main/weights/seafusion_fusion.pth)。使用根目录脚本中的 SeAFusionLite 类加载。此文件对应合成图像演示。真实 MSRS 微调权重见 [supplement](supplement/msrs_finetuned.pth)。
