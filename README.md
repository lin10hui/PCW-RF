
# PCW-RF - Path Consistency Weighted Random Forest

## 目录 Table of Contents

- [项目简介](#项目简介)
- [项目结构](#项目结构)
- [使用方法](#使用方法)
- [实验配置](#实验配置)
- [项目声明](#项目声明)
- [许可证](#许可证)

---

## 项目简介

### 项目名称：路径一致性加权随机森林（PCW-RF）

### 英文名称：Path Consistency Weighted Random Forest

### 项目内容

本项目是一个基于路径一致性加权随机森林（PCW-RF）的网络入侵检测系统。该系统采用双森林架构（侦察兵森林 + 主力军森林），通过分析样本在决策树中的路径一致性来评估样本分类难度，并据此动态调整样本权重。项目支持多种网络安全数据集（UNSW-NB15、NSL-KDD），集成了SMOTE数据增强、阈值优化和模型集成等技术，能够有效处理不平衡数据分类问题。系统提供了完整的训练、测试和评估流程，并支持消融实验以验证各组件的有效性。


---

## 项目结构

```
bishe/
├── code/
│   └── v26/
│       ├── code/                    # 主模型代码
│       │   ├── data_preprocessor.py # 数据预处理模块
│       │   ├── pcw_rf_model.py      # PCW-RF核心模型
│       │   ├── train_test_pcwrf.py  # 主训练脚本
│       │   └── test_saved_model.py  # 模型测试脚本
│       ├── Hcompare/                # 横向对比实验
│       │   ├── data_preprocessor.py
│       │   ├── models.py            # 对比模型集合
│       │   └── train_test_all.py    # 对比实验脚本
│       ├── Vcompare/                # 纵向对比（消融实验）
│           ├── data_preprocessor.py
│           ├── pcw_rf_model.py
│           └── train_test_pcwrf_ablation.py
│       
└── dataset/                         # 数据集目录
    ├── UNSW_NB15/
    └── NSL-KDD/
```

### 项目目录结构说明

1. **code/v26/code/** - 主模型实现
   - `data_preprocessor.py`: 数据集加载和预处理
   - `pcw_rf_model.py`: PCW-RF双森林模型核心实现
   - `train_test_pcwrf.py`: 完整训练测试流程
   - `test_saved_model.py`: 已保存模型的测试脚本

2. **code/v26/Hcompare/** - 横向对比实验
   - `models.py`: 包含多种对比模型（RF、XGBoost、LightGBM等）
   - `train_test_all.py`: 多模型对比训练脚本

3. **code/v26/Vcompare/** - 消融实验
   - `train_test_pcwrf_ablation.py`: 支持多种消融版本（无SMOTE、无阈值优化、单森林）


---

## 使用方法

### 环境依赖

```bash
pip install numpy pandas scikit-learn imbalanced-learn torch
```

### 基本使用

#### 训练主模型

```bash
cd code/v26/code
python train_test_pcwrf.py --dataset unsw-nb15
```

#### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| --dataset | str | None | 数据集名称（unsw-nb15/nsl-kdd/nsl-kdd-20） |
| --train_ratio | float | 0.5 | 训练集比例 |
| --n_models | int | 20 | 集成模型数量 |
| --scout_n_estimators | int | 150 | 侦察兵森林树数量 |
| --scout_max_depth | int | 20 | 侦察兵森林最大深度 |
| --main_n_estimators | int | 200 | 主力军森林树数量 |
| --main_max_depth | int | 20 | 主力军森林最大深度 |
| --seed | int | 42 | 随机种子 |
| --save_model | flag | True | 是否保存模型 |

### 消融实验

```bash
cd code/v26/Vcompare
# 运行所有消融版本
python train_test_pcwrf_ablation.py --dataset unsw-nb15

# 运行特定版本
python train_test_pcwrf_ablation.py --dataset unsw-nb15 --no_smote
python train_test_pcwrf_ablation.py --dataset unsw-nb15 --no_threshold
python train_test_pcwrf_ablation.py --dataset unsw-nb15 --single_forest
```

### 横向对比实验

```bash
cd code/v26/Hcompare
python train_test_all.py --dataset unsw-nb15
```

---

## 项目声明

**项目名称（Project Name）**: PCW-RF - Path Consistency Weighted Random Forest

**项目作者（Author）**: Lai Huilin

**作者单位（Affiliation）**: 暨南大学网络空间安全学院

**项目版本（Version）**: v26

**创建日期（Date）**: 2026

---

## 许可证

本项目仅供学术研究使用。

---

