# Test-Classify

一个面向中文工单/诉求文本分类任务的实验型项目，重点对比多种 BERT 变体在实际分类场景中的表现，包括 **MacBERT**、**DeBERTa** 和 **RoBERTa**。项目同时提供数据清洗脚本、训练脚本和一个可本地运行的 Flask 推理演示页面。

## 项目亮点

- 对比多种主流 BERT 变体在中文文本分类任务中的效果
- 覆盖从数据清洗、训练到推理演示的完整流程
- 基于 Hugging Face Transformers，便于继续扩展和复现实验
- 仓库默认不包含超大模型权重，更适合公开托管到 GitHub

## 对比模型

本项目围绕以下几类预训练模型展开实验：

- **MacBERT**：适合中文语义理解任务，是当前项目中的主要实验基线
- **DeBERTa**：用于尝试更强的编码能力和更好的下游分类表现
- **RoBERTa**：作为常见的强基线模型，用于横向比较不同预训练策略的效果

代码中已经保留了多个可切换的模型配置，方便在相同数据集上比较不同 backbone 的表现。

## 项目结构

```text
Test-Classify/
├── app.py                     # Flask 推理服务和演示页面入口
├── bert_classify.py           # 基础版 BERT 分类训练脚本
├── best_classify.py           # 优化版训练脚本，适合做模型对比实验
├── improve_the_bert.py        # 早期训练版本/实验脚本
├── clean_corpus.py            # 数据清洗与规则过滤脚本
├── LLM_classify.py            # 基于大模型的分类实验脚本
├── model/                     # 导出的模型目录（仓库默认不含完整权重）
├── static/                    # 演示页面静态资源
├── templates/                 # Flask 模板
├── examples/sample_dataset.csv
├── requirements.txt
└── .gitignore
```

## 功能概览

- **数据清洗**：对原始文本进行脱敏、去噪和规则过滤
- **模型训练**：基于 Transformers `Trainer` 进行中文多分类训练
- **模型对比**：支持切换不同 BERT 变体，比较分类指标表现
- **标签映射导出**：训练完成后自动保存 `labels.json`
- **推理接口**：提供 Flask API 和本地演示页面

## 环境要求

- Python 3.10+
- 推荐使用虚拟环境
- 若进行大模型训练，建议具备 CUDA 环境

## 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

说明：

- `requirements.txt` 包含主流程依赖：数据清洗、BERT 训练、Flask 推理
- `LLM_classify.py` 依赖 `unsloth`、`trl`、`wandb` 等额外库，不在默认依赖范围内

## 数据格式

训练数据使用 CSV 格式，至少包含以下两列：

- `content`：待分类文本
- `label`：标签名称

示例：

```csv
content,label
市民反映小区地下车库积水严重，希望相关部门协调维修。,社区事务
游客反映景区周边占道经营影响通行，建议尽快整治。,综合执法
```

参考示例见 [examples/sample_dataset.csv](examples/sample_dataset.csv)。

## 数据清洗

项目提供了独立的数据清洗脚本 [clean_corpus.py](clean_corpus.py)，用于处理原始语料中的噪声与敏感信息。

默认输入输出：

- 输入：`sentences_all.csv`
- 输出：`cleaned_sentences.csv`

运行方式：

```bash
python clean_corpus.py
```

也支持手动指定输入输出路径：

```bash
python clean_corpus.py /path/to/input.csv /path/to/output.csv
```

清洗逻辑包括：

- URL、邮箱、手机号、身份证等敏感信息移除
- 文本内容归一化
- 基于规则的标签修正与样本过滤

## 模型训练

### 基础训练

[bert_classify.py](bert_classify.py) 提供基础版训练流程，适合快速验证文本分类效果。

运行：

```bash
python bert_classify.py
```

### 优化训练与模型比较

[best_classify.py](best_classify.py) 用于更系统的训练和评估，更适合做不同 BERT 变体之间的效果对比。

运行：

```bash
python best_classify.py
```

### 切换不同模型

训练脚本中保留了多个 backbone 选项，例如：

- `chinese-macbert-base`
- `chinese-macbert-large`
- `chinese-roberta-wwm-ext-large`
- `deberta-v3-large`
- `bert-base-chinese`

通过修改脚本中的 `MODEL_NAME`，即可在同一任务和数据集上比较不同模型的分类表现。

## 输出内容

训练完成后，通常会在 `model/` 目录下生成：

- `config.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `special_tokens_map.json`
- `vocab.txt`
- `labels.json`
- `model.safetensors` 或 `pytorch_model.bin`

仓库当前默认不包含完整模型权重，以避免仓库体积过大。

## Flask 推理服务

项目提供一个可本地启动的推理接口与演示页面：

```bash
python app.py
```

默认地址：

```text
http://127.0.0.1:9000
```

### Web 页面

访问首页查看演示页面：

```text
http://127.0.0.1:9000/
```

### 健康检查

```bash
curl http://127.0.0.1:9000/health
```

### JSON 预测接口

```bash
curl -X POST http://127.0.0.1:9000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"content":"市民反映小区地下车库积水严重，希望尽快维修。"}'
```

### 兼容旧接口

```bash
curl "http://127.0.0.1:9000/model_new?id=1&content=市民反映小区地下车库积水严重，希望尽快维修。"
```

## 模型目录说明

完整模型文件放置说明见 [model/README.md](model/README.md)。

如果缺少权重文件：

- `app.py` 仍然可以启动
- 首页会显示模型未就绪提示
- `/api/predict` 会返回清晰的错误信息，而不是直接崩溃

## GitHub 发布说明

为了便于公开托管，仓库默认忽略以下内容：

- 大型数据文件
- 模型权重文件
- 训练 checkpoint
- 缓存和虚拟环境目录

如果需要分享训练好的模型，建议使用：

- Git LFS
- Hugging Face Hub
- 云存储下载链接

## 后续可扩展方向

- 将多个训练脚本整合为统一的 CLI 入口
- 增加标准化实验配置文件
- 增加评估报告导出与可视化对比
- 增加 Dockerfile 和部署文档
- 引入更系统的模型对比实验记录方式
