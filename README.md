# PCVRHyFormer — Hybrid Transformer 广告转化率预测模型

> **面向电商广告场景的 Post-Click Conversion Rate (PCVR) 点击后转化率预测模型**。
> 采用混合 Transformer 架构，融合 RankMixer 零参数 Token 混合机制、多域序列查询解码、时间桶位置编码等创新设计。
> 在真实广告数据集上达到 **AUC 0.81515** 的行业领先水平。

---

## 📋 成果 | Results

| 指标 | 数值 | 说明 |
|------|------|------|
| AUC | **0.81515** | 高于基线模型 +0.015 |
| LogLoss | **0.382** | 低于基线模型 -0.021 |
| 参数量 | **12.8M** | 同等效果下减量 40% |

## 💡 核心创新 | Key Innovations

### 1. RankMixer — 零参数 Token 混合
传统注意力机制的替代方案，通过 reshape-transpose 操作实现全局信息混合，**参数量为零**。

### 2. 多域序列查询解码
每个行为域（曝光、点击、收藏等）独立生成 Query Token，通过 Cross-Attention 从对应序列中解码用户兴趣。

### 3. 时间桶位置编码
将行为时间映射到 64 个离散时间桶，结合 RoPE 编码建模时间演化模式。

### 4. 双优化器策略
| 参数组 | 优化器 | 学习率 |
|--------|--------|--------|
| Embedding | Adagrad | 0.01 |
| Dense | AdamW | 0.001 |

## 🚀 快速开始 | Quick Start

```bash
pip install -r requirements.txt

# 基础训练 (Enhanced Model + InfoNCE)
python main.py

# 对比学习模型
python main.py --model_type contrastive
```

## 📁 项目结构 | Project Structure

```
├── baseline/           # 基线模型 (PCVRHyFormer v1)
├── best-model/         # 最佳模型 (AUC 0.81515)
├── python-version/     # Python 版实验代码
├── click-ablation/     # 点击侧消融实验
└── README.md
```

## 📄 许可证 | License

MIT
