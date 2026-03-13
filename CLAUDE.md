# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

AlphaFold v2.3.2 — DeepMind 的蛋白质结构预测系统。基于 JAX/Haiku 构建，支持单体（monomer）和多聚体（multimer）预测。

## 常用命令

```bash
# 安装依赖
pip install -r requirements.txt

# 运行预测（主入口）
python run_alphafold.py \
  --fasta_paths=input.fasta \
  --data_dir=/path/to/databases \
  --output_dir=/tmp/alphafold \
  --model_preset=monomer \
  --db_preset=full_dbs

# Docker 运行
python docker/run_docker.py \
  --fasta_paths=input.fasta \
  --data_dir=/path/to/databases \
  --output_dir=/tmp/alphafold

# 下载所有数据库和模型参数（约 2.62 TB）
scripts/download_all_data.sh /path/to/databases

# 运行测试
pytest alphafold/
pytest run_alphafold_test.py
# 单个测试文件
pytest alphafold/model/config_test.py
# 单个测试用例
pytest alphafold/common/confidence_test.py::ConfidenceTest::test_predicted_tm_score
```

## 代码格式化

使用 pyink，配置在 `pyproject.toml` 中：行宽 80，启用 unstable 模式。

## 架构

### 推理流水线（三阶段）

```
FASTA 输入
  → 数据管道 (alphafold/data/)
    → MSA 搜索 (jackhmmer/hhblits) + 模板搜索 (hhsearch/hmmsearch)
    → Feature dict
  → 模型推理 (alphafold/model/)
    → Evoformer (MSA + pair representation)
    → StructureModule (3D 坐标生成)
    → 置信度指标 (pLDDT, pTM, PAE)
  → 结构松弛 (alphafold/relax/)
    → AMBER 力场优化
    → 输出 PDB/mmCIF
```

### 核心模块

| 模块 | 职责 |
|------|------|
| `alphafold/data/` | 数据管道：MSA 搜索工具封装、模板处理、特征提取 |
| `alphafold/data/tools/` | 外部工具封装：jackhmmer, hhblits, hhsearch, hmmsearch, kalign |
| `alphafold/model/` | 模型架构：JAX/Haiku 实现的 AlphaFold 网络 |
| `alphafold/model/modules.py` | 主架构：AlphaFold / AlphaFoldIteration / Evoformer |
| `alphafold/model/modules_multimer.py` | 多聚体特化模块 |
| `alphafold/model/folding.py` | StructureModule 和 InvariantPointAttention |
| `alphafold/model/all_atom.py` | 扭转角 → 全原子坐标转换 |
| `alphafold/model/config.py` | 所有模型变体的配置定义（ml_collections） |
| `alphafold/model/model.py` | RunModel 类：JAX 模型包装器，处理初始化和推理 |
| `alphafold/model/tf/` | TensorFlow 数据加载（训练用） |
| `alphafold/common/` | 共享工具：Protein 数据类、残基常量、置信度评分 |
| `alphafold/relax/` | AMBER 结构松弛 |

### 模型预设

- **monomer**: 5 个基础模型，单链预测
- **monomer_ptm**: 5 个带 pTM 头的模型，输出置信度指标
- **multimer**: 5 个 v3 多聚体模型（训练截止 2021-09-30）
- **monomer_casp14**: 同 monomer，8× 集成

### 数据库预设

- **full_dbs**: 完整数据库（2.62 TB），使用 BFD + UniRef30
- **reduced_dbs**: 精简数据库（600 GB），使用 Small BFD 替代

### 技术栈

- **JAX** — 核心计算和 JIT 编译
- **Haiku** — 神经网络模块系统（`hk.Module`）
- **TensorFlow** — 训练数据加载
- **ml_collections** — 层级配置管理
- **OpenMM** — AMBER 力场松弛
- **absl** — CLI 参数解析和日志

### Monomer vs Multimer 分支

模型层存在平行实现：`modules.py` / `modules_multimer.py`，`folding.py` / `folding_multimer.py`，`all_atom.py` / `all_atom_multimer.py`。数据管道同理：`pipeline.py` / `pipeline_multimer.py`。通过 `--model_preset=multimer` 选择多聚体分支。

### 预测输出

- `ranked_*.pdb` — 按置信度排序的 Top-5 结构
- `relaxed_model_*.pdb` — AMBER 松弛后的结构
- `result_model_*.pkl` — 原始输出（distogram, pLDDT, PAE, pTM）
- `msas/` — MSA 搜索中间结果
- `timings.json` — 各阶段耗时
