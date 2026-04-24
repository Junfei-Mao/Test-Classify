import os
import json
import random
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed,
    AutoConfig,
)
from datasets import Dataset
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 使用当前最强的文本分类模型
# DeBERTa-v3-large 是目前在多个NLP任务上表现最好的模型之一
# MODEL_NAME = "deberta-v3-large"
# 备选方案（如果DeBERTa不可用）:
# MODEL_NAME = "roberta-large"  # RoBERTa-large
# MODEL_NAME = "chinese-roberta-wwm-ext-large"  # 中文RoBERTa-large
MODEL_NAME = "chinese-macbert-base"

CSV_PATH = os.path.join(os.path.dirname(__file__), "sentences.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "model")
SEED = 42

# 训练参数优化
MAX_LENGTH = 512
LEARNING_RATE = 1e-5  # 更小的学习率，适合大模型
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
NUM_EPOCHS = 5
BATCH_SIZE = 4  # 大模型需要更小的batch size
GRADIENT_ACCUMULATION_STEPS = 4  # 梯度累积


def set_global_seed(seed: int) -> None:
    """设置全局随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def read_data(csv_path: str) -> pd.DataFrame:
    """读取和预处理数据"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"未找到数据文件: {csv_path}")
    
    df = pd.read_csv(csv_path)
    expected_cols = {"content", "label"}
    if not expected_cols.issubset(set(df.columns)):
        raise ValueError("CSV需要包含两列: content, label")
    
    # 数据清洗
    df = df.dropna(subset=["content", "label"]).reset_index(drop=True)
    df["content"] = df["content"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    
    # 过滤空文本
    df = df[df["content"].str.len() > 0]
    
    print(f"数据统计:")
    print(f"总样本数: {len(df)}")
    print(f"标签分布: {df['label'].value_counts().to_dict()}")
    
    return df


def build_label_encoder(labels: List[str]) -> LabelEncoder:
    """构建标签编码器"""
    encoder = LabelEncoder()
    encoder.fit(labels)
    return encoder


def encode_examples(tokenizer: AutoTokenizer, examples: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
    """编码文本和标签"""
    tokenized = tokenizer(
        examples["content"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )
    
    # 确保labels字段被正确传递
    if "label_id" in examples:
        tokenized["labels"] = examples["label_id"]
    
    return tokenized


def compute_metrics_fn(eval_pred):
    """计算评估指标"""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    
    # 计算多种指标
    accuracy = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    f1_weighted = f1_score(labels, preds, average="weighted")
    precision, recall, f1, support = precision_recall_fscore_support(labels, preds, average="macro")
    
    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "precision": precision,
        "recall": recall,
    }


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def main() -> None:
    """主训练函数"""
    set_global_seed(SEED)
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 50)
    print("使用最强文本分类模型进行训练")
    print(f"模型: {MODEL_NAME}")
    print("=" * 50)
    
    # 1) 读取数据
    df = read_data(CSV_PATH)
    
    # 2) 标签编码
    label_encoder = build_label_encoder(df["label"].tolist())
    df["label_id"] = label_encoder.transform(df["label"])
    
    print(f"标签类别数: {len(label_encoder.classes_)}")
    print(f"标签类别: {list(label_encoder.classes_)}")
    
    # 3) 数据划分 - 使用分层抽样
    train_df, valid_df = train_test_split(
        df[["content", "label_id"]],
        test_size=0.15,  # 增加验证集比例
        random_state=SEED,
        stratify=df["label_id"],
    )
    
    print(f"训练集大小: {len(train_df)}")
    print(f"验证集大小: {len(valid_df)}")
    
    # 4) 构建HuggingFace Dataset
    train_ds = Dataset.from_pandas(train_df, preserve_index=False)
    valid_ds = Dataset.from_pandas(valid_df, preserve_index=False)
    
    # 5) 加载分词器
    print("加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # 6) 数据预处理
    print("预处理数据...")
    tokenized_train = train_ds.map(
        lambda x: encode_examples(tokenizer, x), 
        batched=True, 
        remove_columns=["content"]
    )
    tokenized_valid = valid_ds.map(
        lambda x: encode_examples(tokenizer, x), 
        batched=True, 
        remove_columns=["content"]
    )
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # 7) 加载模型
    print("加载模型...")
    num_labels = len(label_encoder.classes_)
    id2label = {int(i): str(lab) for i, lab in enumerate(label_encoder.classes_)}
    label2id = {v: k for k, v in id2label.items()}
    
    # 配置模型
    config = AutoConfig.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        config=config,
    )
    
    # 8) 训练参数
    per_device_train_batch_size = BATCH_SIZE
    per_device_eval_batch_size = BATCH_SIZE * 2
    
    training_args = TrainingArguments(
        output_dir=os.path.join(OUTPUT_DIR, "runs"),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        logging_steps=20,
        logging_strategy="steps",
        report_to=["none"],
        seed=SEED,
        # 优化参数
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        save_steps=500,
        eval_steps=500,
    )
    
    # 9) 创建Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_valid,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    
    # 10) 开始训练
    print("开始训练...")
    print(f"设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"GPU数量: {torch.cuda.device_count()}")
        print(f"GPU名称: {torch.cuda.get_device_name()}")
    
    trainer.train()
    
    # 11) 最终评估
    print("进行最终评估...")
    metrics = trainer.evaluate()
    
    print("=" * 50)
    print("训练完成！最终指标:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
    print("=" * 50)
    
    # 12) 保存模型和相关信息
    print("保存模型...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    # 保存标签映射和训练信息
    model_info = {
        "model_name": MODEL_NAME,
        "num_labels": num_labels,
        "classes": list(map(str, label_encoder.classes_)),
        "id2label": id2label,
        "label2id": label2id,
        "training_args": {
            "learning_rate": LEARNING_RATE,
            "num_epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "max_length": MAX_LENGTH,
        },
        "final_metrics": {k: float(v) for k, v in metrics.items()},
        "data_stats": {
            "total_samples": len(df),
            "train_samples": len(train_df),
            "valid_samples": len(valid_df),
        }
    }
    
    with open(os.path.join(OUTPUT_DIR, "model_info.json"), "w", encoding="utf-8") as f:
        json.dump(model_info, f, ensure_ascii=False, indent=2)
    
    # 13) 绘制并保存训练曲线
    try:
        log_history = trainer.state.log_history
        steps_train, train_loss = [], []
        steps_eval, eval_loss, eval_acc = [], [], []

        for entry in log_history:
            if "loss" in entry and "step" in entry:
                steps_train.append(entry.get("step"))
                train_loss.append(entry.get("loss"))
            if "eval_loss" in entry and "step" in entry:
                steps_eval.append(entry.get("step"))
                eval_loss.append(entry.get("eval_loss"))
                # 我们在compute_metrics_fn中记录了accuracy
                if "eval_accuracy" in entry:
                    eval_acc.append(entry.get("eval_accuracy"))

        # 绘制Loss曲线
        if len(steps_train) > 0 or len(steps_eval) > 0:
            plt.figure(figsize=(8, 5))
            if len(steps_train) > 0:
                plt.plot(steps_train, train_loss, label="train_loss")
            if len(steps_eval) > 0:
                plt.plot(steps_eval, eval_loss, label="eval_loss")
            plt.xlabel("step")
            plt.ylabel("loss")
            plt.title("Training/Eval Loss")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"))
            plt.close()

        # 绘制Accuracy曲线（仅评估）
        if len(steps_eval) > 0 and len(eval_acc) == len(steps_eval) and len(eval_acc) > 0:
            plt.figure(figsize=(8, 5))
            plt.plot(steps_eval, eval_acc, label="eval_accuracy")
            plt.xlabel("step")
            plt.ylabel("accuracy")
            plt.title("Eval Accuracy")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_curve.png"))
            plt.close()

        print("曲线已保存: loss_curve.png, accuracy_curve.png")
    except Exception as e:
        print(f"绘图时发生异常，已跳过: {e}")

    print(f"模型已保存到: {OUTPUT_DIR}")
    print("训练完成！")


if __name__ == "__main__":
    main()
