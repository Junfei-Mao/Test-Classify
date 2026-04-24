import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os
import wandb
from tqdm import tqdm
import re

# 设置基本参数
max_seq_length = 896
dtype = None
load_in_4bit = True
# load_in_8bit = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="/root/models/DeepSeek-R1-Distill-Qwen-7B",
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
    # load_in_8bit = load_in_8bit,
)

FastLanguageModel.for_training(model)
model = FastLanguageModel.get_peft_model(
    model,
    r=64,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_alpha=64,
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",  # True or "unsloth" for very long context
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
)

train_prompt_style = """你是一个12345政府热线处理中心的工作人员，根据问题内容，结合处办单位的职责，你需要把工单派发给以下单位中的一个。

### Instruction:
有以下70个处办单位：
(你的标签）
请根据以下问题内容，给出正确的处办单位：

### Question:
{}

### Response:
<think>
{}
</think>
{}"""

EOS_TOKEN = tokenizer.eos_token
print(EOS_TOKEN)


def formatting_prompts_func(examples):
    inputs = examples["Question"]
    cots = examples["Complex_CoT"]
    outputs = examples["Response"]
    texts = []
    for input, cot, output in zip(inputs, cots, outputs):
        text = train_prompt_style.format(input, cot, output) + EOS_TOKEN
        # text = train_prompt_style.format(input, cot, output)
        texts.append(text)
    return {
        "text": texts,
    }


# 指定数据文件路径
data_files = "12345sentence.json"
# 加载数据集
dataset = load_dataset('json', data_files=data_files, split="train[0:]")
dataset = dataset.train_test_split(test_size=0.1, seed=42)  # 10%作为验证集

# 应用格式化函数
dataset = dataset.map(formatting_prompts_func, batched=True)

# 打印第一个样本的文本
print(dataset["train"]["text"][0])  # 训练集第一条样本
print(dataset["test"]["text"][0])  # 测试集第一条样本

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    # eval_dataset=dataset["test"],  # 指定验证集
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    dataset_num_proc=4,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        warmup_steps=100,
        num_train_epochs=1,
        learning_rate=5e-5,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=50,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=3407,
        output_dir="outputs_12345",
    ),

)

trainer_stats = trainer.train()
