import os
import json
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed,
)
from datasets import Dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# MODEL_NAME = "chinese-macbert-base"
MODEL_NAME = "chinese-macbert-large"
# MODEL_NAME = "bert-base-chinese"
# MODEL_NAME = "deberta-v3-large"
CSV_PATH = os.path.join(os.path.dirname(__file__), "cleaned_sentences.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "model")
SEED = 42


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def read_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"未找到数据文件: {csv_path}")
    df = pd.read_csv(csv_path)
    expected_cols = {"content", "label"}
    if not expected_cols.issubset(set(df.columns)):
        raise ValueError("CSV需要包含两列: content, label")
    df = df.dropna(subset=["content", "label"]).reset_index(drop=True)
    return df


def build_label_encoder(labels: List[str]) -> LabelEncoder:
    encoder = LabelEncoder()
    encoder.fit(labels)
    return encoder


def encode_examples(tokenizer: AutoTokenizer, examples: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
    tokenized = tokenizer(
        examples["content"],
        truncation=True,
        max_length=512,
        padding=False,
    )
    # 确保labels字段被正确传递
    if "label_id" in examples:
        tokenized["labels"] = examples["label_id"]
    return tokenized


def compute_metrics_fn(eval_pred):
    from sklearn.metrics import accuracy_score, f1_score
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    # 使用宏平均F1，适合多分类且类不均衡
    f1 = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1": f1}


def main() -> None:
    set_global_seed(SEED)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1) 读取数据
    df = read_data(CSV_PATH)
    # 数据集总体统计
    try:
        total_samples = len(df)
        label_counts = df["label"].value_counts()
        print("数据集统计信息：")
        print(f"- 样本总数: {total_samples}")
        print(f"- 标签种类数: {label_counts.shape[0]}")
        print(f"- 各标签样本数: {label_counts.to_dict()}")
    except Exception as e:
        print(f"打印数据集统计信息时发生异常: {e}")

    # 2) 标签编码
    label_encoder = build_label_encoder(df["label"].tolist())
    df["label_id"] = label_encoder.transform(df["label"])  # type: ignore

    # 3) 划分训练/验证集
    train_df, valid_df = train_test_split(
        df[["content", "label_id"]],
        test_size=0.1,
        random_state=SEED,
        stratify=df["label_id"],
    )
    # 训练/验证集统计
    try:
        print("数据划分统计：")
        print(f"- 训练集样本数: {len(train_df)}")
        print(f"- 验证集样本数: {len(valid_df)}")
        print(f"- 训练集标签分布: {train_df['label_id'].value_counts().to_dict()}")
        print(f"- 验证集标签分布: {valid_df['label_id'].value_counts().to_dict()}")
    except Exception as e:
        print(f"打印划分统计信息时发生异常: {e}")

    # 4) 构建HF Dataset
    train_ds = Dataset.from_pandas(train_df, preserve_index=False)
    valid_ds = Dataset.from_pandas(valid_df, preserve_index=False)

    # 5) 分词器与数据整理
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenized_train = train_ds.map(lambda x: encode_examples(tokenizer, x), batched=True, remove_columns=["content"])
    tokenized_valid = valid_ds.map(lambda x: encode_examples(tokenizer, x), batched=True, remove_columns=["content"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 6) 加载模型
    num_labels = len(label_encoder.classes_)
    id2label = {int(i): str(lab) for i, lab in enumerate(label_encoder.classes_)}
    label2id = {v: k for k, v in id2label.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    # 7) 训练参数
    per_device_train_batch_size = 8 if torch.cuda.is_available() else 4
    per_device_eval_batch_size = 8 if torch.cuda.is_available() else 4

    training_args = TrainingArguments(
        output_dir=os.path.join(OUTPUT_DIR, "runs"),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        learning_rate=2e-5,
        num_train_epochs=5,
        warmup_ratio=0.06,
        weight_decay=0.01,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        report_to=["none"],
        dataloader_num_workers=0,
        gradient_accumulation_steps=1,
        eval_accumulation_steps=1,
        seed=SEED,
    )

    # 8) Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_valid,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # 9) 训练与评估
    trainer.train()
    metrics = trainer.evaluate()
    
    # 9.1) 最后一次评估：记录错误样本
    print("正在进行最后一次评估，记录错误样本...")
    predictions = trainer.predict(tokenized_valid)
    pred_ids = np.argmax(predictions.predictions, axis=-1)
    true_ids = predictions.label_ids
    
    # 获取验证集的原始数据（包括content和label）
    # train_test_split返回的DataFrame保留了原始索引，使用loc获取原始数据
    # 按照valid_df的行顺序（即valid_df.index的顺序）获取原始数据，确保与预测结果顺序一致
    valid_original = df.loc[valid_df.index].reset_index(drop=True)
    
    # 找出预测错误的样本
    wrong_mask = pred_ids != true_ids
    wrong_samples = valid_original[wrong_mask].copy()
    wrong_samples['predicted_label_id'] = pred_ids[wrong_mask]
    wrong_samples['predicted_label'] = label_encoder.inverse_transform(pred_ids[wrong_mask])
    wrong_samples['true_label_id'] = true_ids[wrong_mask]
    wrong_samples['true_label'] = label_encoder.inverse_transform(true_ids[wrong_mask])
    
    # 重新排列列的顺序，使其更易读
    wrong_samples = wrong_samples[['content', 'true_label', 'predicted_label', 'true_label_id', 'predicted_label_id']]
    
    # 保存错误样本到CSV文件
    wrong_results_path = os.path.join(os.path.dirname(__file__), "wrong_results.csv")
    wrong_samples.to_csv(wrong_results_path, index=False, encoding='utf-8-sig')
    print(f"已记录 {len(wrong_samples)} 个错误样本到: {wrong_results_path}")

    # 10) 保存最优模型与分词器、标签映射
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    with open(os.path.join(OUTPUT_DIR, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "classes": list(map(str, label_encoder.classes_)),
                "id2label": id2label,
                "label2id": label2id,
                "metrics": {k: float(v) for k, v in metrics.items()},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 11) 绘制训练/验证曲线
    try:
        log_history = trainer.state.log_history
        xs_train, train_loss = [], []
        xs_eval, eval_loss, eval_acc = [], [], []

        for entry in log_history:
            x = entry.get("step", entry.get("epoch"))
            if x is None:
                continue
            if "loss" in entry:
                xs_train.append(x)
                train_loss.append(entry["loss"])
            if "eval_loss" in entry:
                xs_eval.append(x)
                eval_loss.append(entry["eval_loss"])
                if "eval_accuracy" in entry:
                    eval_acc.append(entry["eval_accuracy"])

        # Loss 曲线
        if len(xs_train) > 0 or len(xs_eval) > 0:
            plt.figure(figsize=(8, 5))
            if len(xs_train) > 0:
                plt.plot(xs_train, train_loss, label="train_loss")
            if len(xs_eval) > 0:
                plt.plot(xs_eval, eval_loss, label="eval_loss")
            plt.xlabel("step/epoch")
            plt.ylabel("loss")
            plt.title("Training/Eval Loss")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"))
            plt.close()

        # Accuracy 曲线（评估）
        if len(eval_acc) > 0:
            plt.figure(figsize=(8, 5))
            plt.plot(xs_eval[:len(eval_acc)], eval_acc, label="eval_accuracy")
            plt.xlabel("step/epoch")
            plt.ylabel("accuracy")
            plt.title("Eval Accuracy")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_curve.png"))
            plt.close()

        print("曲线已保存: loss_curve.png, accuracy_curve.png")
    except Exception as e:
        print(f"绘图时发生异常，已跳过: {e}")

    print("训练完成，模型已保存到:", OUTPUT_DIR)


if __name__ == "__main__":
    main()


