import os
import torch
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType

BASE_MODEL = "facebook/nllb-200-distilled-600M"
SOURCE_LANG = "bcl_Latn"
TARGET_LANG = "eng_Latn"
OUTPUT_DIR = "models/southern-bikol-lora-adapter"

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    src_lang=SOURCE_LANG,
    tgt_lang=TARGET_LANG
)

model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)

lora_config = LoraConfig(
    task_type=TaskType.SEQ_2_SEQ_LM,
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none"
)

model = get_peft_model(model, lora_config)

def preprocess(batch):
    inputs = tokenizer(
        batch["source_text"],
        max_length=128,
        truncation=True
    )

    targets = tokenizer(
        text_target=batch["target_text"],
        max_length=128,
        truncation=True
    )

    inputs["labels"] = targets["input_ids"]
    return inputs

train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/validation.csv")

train_dataset = Dataset.from_pandas(train_df).map(
    preprocess, batched=True, remove_columns=train_df.columns.tolist()
)

val_dataset = Dataset.from_pandas(val_df).map(
    preprocess, batched=True, remove_columns=val_df.columns.tolist()
)

training_args = Seq2SeqTrainingArguments(
    output_dir="models/training_checkpoints",
    learning_rate=3e-4,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=15,
    weight_decay=0.01,
    warmup_steps=50,
    fp16=torch.cuda.is_available(),
    evaluation_strategy="epoch",
    save_strategy="epoch",
    predict_with_generate=True,
    report_to="none",
    seed=42
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    tokenizer=tokenizer
)

trainer.train()

os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Training complete. Adapter saved to:", OUTPUT_DIR)
