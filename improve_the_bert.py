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


MODEL_NAME = "chinese-macbert-base"
# MODEL_NAME = "bert-base-chinese"
# MODEL_NAME = "deberta-v3-large"
CSV_PATH = os.path.join(os.path.dirname(__file__), "sentences.csv")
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
        logging_steps=50,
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

    print("训练完成，模型已保存到:", OUTPUT_DIR)


if __name__ == "__main__":
    main()


