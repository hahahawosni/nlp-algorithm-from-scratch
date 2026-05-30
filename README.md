# nlp-algorithm-from-scratch
# 基于 RNN 的中文输入法候选词生成模型（复现与实现）

> **项目定位**：本项目为 **From Scratch（从零实现）**，不调用 Hugging Face 等高层 NLP 库，基于 PyTorch 手动实现 RNN 语言模型，深入理解序列建模底层原理。

## 📋 目录
- [项目简介](#项目简介)
- [功能特性](#功能特性)
- [项目结构](#项目结构)
- [环境依赖](#环境依赖)
- [快速开始](#快速开始)
- [核心成果](#核心成果)
- [问题与解决方案](#问题与解决方案)
- [后续计划](#后续计划)

## 📖 项目简介
本周核心任务是从零复现一个基于 RNN 的中文输入法候选词生成模型。项目完整实现了从**数据预处理、词表构建、模型设计、训练、评估到预测**的全链路流程，最终实现了输入历史文本、输出 Top-5 候选词的功能。

## ✨ 功能特性
- **纯 PyTorch 实现**：不依赖 `transformers` 等高级封装，手动编写 RNN 前向传播逻辑。
- **中文分词**：基于 `jieba` 实现分词器，支持词表构建与 `<unk>` 未知词处理。
- **序列预测**：通过滑动窗口构建监督学习数据（输入 N 个词，预测第 N+1 个词）。
- **训练可视化**：集成 TensorBoard，实时监控 Loss 变化。
- **交互式预测**：支持命令行交互，实时返回输入法候选词。

## 📁 项目结构
.INPUT_METHOD_RNN  
├── .vscode  
├── data  
│   ├── processed  
│   │   ├── test_dataset.jsonl  
│   │   └── train_dataset.jsonl  
│   └── raw  
│       └── synthesized_jsonl  
├── logs  
├── models  
│   ├── model.pth  
│   ├── voca_list.txt  
│   └── vocab_list.txt  
└── src  
    ├── __pycache__  
    ├── config.py  
    ├── dataset.py  
    ├── evaluate.py  
    ├── model.py  
    ├── predict.py  
    ├── process.py  
    ├── tokenizer.py  
    └── train.py  

## 🛠️ 环境依赖
```
bash
pip install torch jieba tqdm tensorboard
```

## 🚀 快速开始

### 1. 数据准备
将原始对话数据（JSONL 格式）放入 `data/raw/` 目录下。
json
{"text": "今天天气真好"}
{"text": "我爱北京天安门"}

### 2. 数据预处理
生成词表并构建训练/测试集：
```
bash
python process.py
```

### 3. 模型训练
```
bash
python train.py
```
启动 TensorBoard 查看训练曲线：
```
bash
tensorboard --logdir=runs
```

### 4. 模型评估
在测试集上计算 Top-1 和 Top-5 命中率：
```
bash
python evaluate.py
```

### 5. 交互式预测
```
bash
python predict.py
```
**效果示例**：  
开始预测下一个词，输入'q'或者'quit'退出程序  
请输入下一个token：我喜欢  
输入历史：我喜欢  
['的', '编程', '运动', '做', '看']

## 📊 核心成果
| 指标 | 数值 |
| :--- | :--- |
| **训练样本数** | ~424 万 |
| **词表大小** | ~2 万 (含 `<unk>`) |
| **训练损失** | 4.0432 → 3.2549 |
| **测试集 Top-1 Acc** | 34% |
| **测试集 Top-5 Acc** | 59% |

## 🐛 问题与解决方案
| 问题描述 | 解决方案 |
| :--- | :--- |
| **词表缺失 `<unk>`** 导致索引错误 | 在 `JiebaTokenizer` 初始化时强制检查，若不存在则自动添加到词表首位。 |
| **RNN 维度不匹配** | 设置 `batch_first=True`，确保输入形状为 `[batch_size, seq_len, embedding_dim]`。 |
| **预测时显存占用过高** | 使用 `torch.no_grad()` 上下文管理器关闭梯度计算，提升推理效率。 |

## 🔮 后续计划
- [ ] **模型升级**：尝试使用 LSTM/GRU 替代 RNN，缓解长序列梯度消失问题。
- [ ] **数据增强**：引入更多领域对话数据（如技术术语、日常聊天），提升词表覆盖率。
- [ ] **指标完善**：加入困惑度（Perplexity）计算，更全面衡量语言模型性能。
- [ ] **工程化**：封装 FastAPI 接口，提供在线输入法候选词服务。

---

<p align="center">
  <i>从零实现，致敬底层原理。</i>
</p>
