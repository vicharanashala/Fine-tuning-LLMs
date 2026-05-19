# Model 1
import yaml
import torch
import subprocess
import os
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)
from peft import PeftModel

# =====================
# PERF SETTINGS
# =====================
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

# =====================
# LOAD CONFIG
# =====================
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

BASE_MODEL = cfg["model"]["model_path"]
LORA_PATH = cfg["model"]["lora_path"]
OUTPUT_DIR = cfg["model"]["stage2_output_dir"]
MAX_LENGTH = cfg["model"]["max_length"]

QA_CFG = cfg["qa_mongo"]
TRAIN_CFG = cfg["training_stage2"]

DATASET_PATH = QA_CFG["dataset_path"]
REFRESH = QA_CFG.get("refresh_data", False)

LIMIT = TRAIN_CFG.get("dataset_limit", None)
SEED = TRAIN_CFG.get("shuffle_seed", 42)
VAL_SPLIT = TRAIN_CFG.get("val_split", 0.05)

print("Base:", BASE_MODEL)
print("Stage1 LoRA:", LORA_PATH)
print("Stage2 Output:", OUTPUT_DIR)

# =====================
# DATA PREPARATION
# =====================
if REFRESH or not os.path.exists(DATASET_PATH):
    print("\n🔄 Preparing QA dataset...")
    result = subprocess.run(["python", "prepare_qa_data.py"])
    if result.returncode != 0:
        raise RuntimeError("❌ prepare_qa_data.py failed")
else:
    print("⚡ Using existing dataset")

# =====================
# LOAD DATASET
# =====================
dataset = load_from_disk(DATASET_PATH)

print(f"Total dataset size: {len(dataset)}")

# =====================
# SHUFFLE + LIMIT
# =====================
dataset = dataset.shuffle(seed=SEED)

if LIMIT is not None and LIMIT > 0:
    dataset = dataset.select(range(min(LIMIT, len(dataset))))

print(f"After limit: {len(dataset)} samples")

# =====================
# TRAIN / VAL SPLIT
# =====================
val_size = int(len(dataset) * VAL_SPLIT)

val_dataset = dataset.select(range(val_size))
train_dataset = dataset.select(range(val_size, len(dataset)))

print(f"Train samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")

# =====================
# TOKENIZER
# =====================
tokenizer = AutoTokenizer.from_pretrained(
    LORA_PATH,
    use_fast=True,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# =====================
# FORMAT + TOKENIZE
# =====================
def format_and_tokenize(x):
    text = f"""<|user|>
State: {x['state']}
District: {x['district']}
Crop: {x['crop']}
Domain: {x.get('domain', '')}

Question: {x['q']}

<|assistant|>
{x['a']}"""

    return tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
    )

train_dataset = train_dataset.map(
    format_and_tokenize,
    remove_columns=["q", "a", "state", "district", "crop", "domain"],
    num_proc=4
)

val_dataset = val_dataset.map(
    format_and_tokenize,
    remove_columns=["q", "a", "state", "district", "crop", "domain"],
    num_proc=4
)

# =====================
# MODEL (BASE + LoRA)
# =====================
base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

base.resize_token_embeddings(len(tokenizer))
base.config.vocab_size = len(tokenizer)

model = PeftModel.from_pretrained(
    base,
    LORA_PATH,
    is_trainable=True
)

model.train()
model.config.use_cache = False
model.gradient_checkpointing_enable()

# =====================
# DEBUG PARAMS
# =====================
model.print_trainable_parameters()

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())

print(f"Trainable params: {trainable}")
print(f"Total params: {total}")

# =====================
# COLLATOR
# =====================
class QACollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.assistant_token = tokenizer.encode("<|assistant|>", add_special_tokens=False)

    def __call__(self, features):
        batch = self.tokenizer.pad(features, return_tensors="pt")
        labels = batch["input_ids"].clone()

        for i in range(len(labels)):
            input_ids = labels[i].tolist()

            for j in range(len(input_ids) - len(self.assistant_token)):
                if input_ids[j:j+len(self.assistant_token)] == self.assistant_token:
                    split_idx = j + len(self.assistant_token)
                    labels[i, :split_idx] = -100
                    break

        labels[labels == self.tokenizer.pad_token_id] = -100
        batch["labels"] = labels
        return batch

data_collator = QACollator(tokenizer)

# =====================
# TRAINING CONFIG
# =====================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=TRAIN_CFG["batch_size"],
    gradient_accumulation_steps=TRAIN_CFG["grad_accumulation"],
    num_train_epochs=TRAIN_CFG["epochs"],
    learning_rate=float(TRAIN_CFG["learning_rate"]),
    logging_steps=TRAIN_CFG["logging_steps"],

    # ✅ transformers v5
    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    fp16=True,
    report_to="none",
    max_grad_norm=0.3,
)

# =====================
# TRAINER
# =====================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
)

# =====================
# TRAIN
# =====================
trainer.train()

# =====================
# FINAL EVAL
# =====================
metrics = trainer.evaluate()
print("\n📊 Final Evaluation Metrics:", metrics)

# =====================
# SAVE
# =====================
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("✅ Stage2 QA fine-tuning complete")

# #Rrandom Search...for 10% training it took aroung  10 hours........................................................................
# import yaml, torch, os, random
# from datasets import load_from_disk
# from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
# from peft import PeftModel

# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# with open("config.yaml") as f:
#     cfg = yaml.safe_load(f)

# BASE = cfg["model"]["model_path"]
# LORA = cfg["model"]["lora_path"]

# # =====================
# # RANDOM SEARCH
# # =====================
# def sample():
#     batch = random.choice([1, 2])
#     return {
#         "lr": random.choice([3e-7, 5e-7, 1e-6]),
#         "batch": batch,
#         "grad_acc": random.choice([4, 8]),
#         "warmup": random.uniform(0.03, 0.1),
#         "scheduler": random.choice(["cosine", "linear"])
#     }

# hp = sample()
# print("🔥 Stage2 HP:", hp)

# dataset = load_from_disk(cfg["qa_mongo"]["dataset_path"]).shuffle(seed=42)

# split = dataset.train_test_split(test_size=0.05)
# train, eval = split["train"], split["test"]

# tokenizer = AutoTokenizer.from_pretrained(LORA)
# tokenizer.pad_token = tokenizer.eos_token

# def format_fn(x):
#     text = f"<|user|>\n{x['q']}\n<|assistant|>\n{x['a']}{tokenizer.eos_token}"
#     return tokenizer(text, truncation=True, max_length=cfg["model"]["max_length"])

# train = train.map(format_fn, remove_columns=train.column_names)
# eval = eval.map(format_fn, remove_columns=eval.column_names)

# base = AutoModelForCausalLM.from_pretrained(BASE, device_map="auto")
# model = PeftModel.from_pretrained(base, LORA, is_trainable=True)

# class Collator:
#     def __init__(self, tok):
#         self.tok = tok

#     def __call__(self, batch):
#         out = self.tok.pad(batch, return_tensors="pt")
#         labels = out["input_ids"].clone()
#         labels[labels == self.tok.pad_token_id] = -100
#         out["labels"] = labels
#         return out

# args = TrainingArguments(
#     output_dir=cfg["model"]["stage2_output_dir"],
#     per_device_train_batch_size=hp["batch"],
#     gradient_accumulation_steps=hp["grad_acc"],
#     learning_rate=hp["lr"],
#     num_train_epochs=cfg["training_stage2"]["epochs"],
#     warmup_ratio=hp["warmup"],
#     lr_scheduler_type=hp["scheduler"],

#     logging_dir="runs/stage2",
#     report_to="tensorboard",

#     eval_strategy="epoch",
#     save_strategy="epoch",

#     fp16=True,
# )

# trainer = Trainer(
#     model=model,
#     args=args,
#     train_dataset=train,
#     eval_dataset=eval,
#     data_collator=Collator(tokenizer),
# )

# trainer.train()

# model.save_pretrained(cfg["model"]["stage2_output_dir"])
# tokenizer.save_pretrained(cfg["model"]["stage2_output_dir"])

# print("✅ Stage2 complete")

