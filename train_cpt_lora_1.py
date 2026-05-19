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
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

# =====================
# CONFIG
# =====================
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

MODEL_PATH = cfg["model"]["model_path"]
MAX_LENGTH = cfg["model"]["max_length"]

DATASET_PATH = cfg["chunk_data"]["dataset_path"]
REFRESH = cfg["chunk_data"].get("refresh_data", False)

train_cfg = cfg["training_stage1"]

LIMIT = train_cfg.get("dataset_limit", None)
SEED = train_cfg.get("shuffle_seed", 42)
VAL_SPLIT = train_cfg.get("val_split", 0.05)
EVAL_STEPS = train_cfg.get("eval_steps", 200)

print(f"Using model: {MODEL_PATH}")

# =====================
# DATA PREP
# =====================
if REFRESH or not os.path.exists(DATASET_PATH):
    print("\n🔄 Preparing chunk dataset...")
    result = subprocess.run(["python", "prepare_chunk_data.py"])

    if result.returncode != 0:
        raise RuntimeError("❌ prepare_chunk_data.py failed")
else:
    print("⚡ Using existing chunk dataset")

print("✅ Dataset ready\n")

# =====================
# LOAD DATASET
# =====================
dataset = load_from_disk(DATASET_PATH)

print(f"Total dataset size: {len(dataset)}")

# =====================
# SHUFFLE + LIMIT
# =====================
dataset = dataset.shuffle(seed=SEED)

if LIMIT and LIMIT > 0:
    dataset = dataset.select(range(min(LIMIT, len(dataset))))

print(f"After limit: {len(dataset)} samples")

# =====================
# TRAIN / VAL SPLIT
# =====================
split = dataset.train_test_split(test_size=VAL_SPLIT)

train_dataset = split["train"]
eval_dataset = split["test"]

print(f"Train samples: {len(train_dataset)}")
print(f"Validation samples: {len(eval_dataset)}\n")

# =====================
# TOKENIZER
# =====================
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    use_fast=True,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

print("Tokenizer vocab:", len(tokenizer))

# =====================
# MODEL
# =====================
USE_4BIT = train_cfg.get("use_4bit", False)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=USE_4BIT,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="auto",
    quantization_config=bnb_config if USE_4BIT else None,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

# vocab alignment
model.resize_token_embeddings(len(tokenizer))
model.config.vocab_size = len(tokenizer)

model.config.pad_token_id = tokenizer.pad_token_id
model.config.use_cache = False

# =====================
# LoRA
# =====================
lora_config = LoraConfig(
    r=cfg["lora"]["r"],
    lora_alpha=cfg["lora"]["alpha"],
    target_modules=cfg["lora"]["target_modules"],
    lora_dropout=cfg["lora"]["dropout"],
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# =====================
# TOKENIZE
# =====================
def tokenize(x):
    return tokenizer(
        x["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

train_dataset = train_dataset.map(tokenize, remove_columns=["text"], num_proc=4)
eval_dataset = eval_dataset.map(tokenize, remove_columns=["text"], num_proc=4)

# =====================
# COLLATOR
# =====================
class SafeCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        batch = self.tokenizer.pad(features, return_tensors="pt")

        labels = batch["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        batch["labels"] = labels
        return batch

data_collator = SafeCollator(tokenizer)

# =====================
# TRAINING
# =====================
training_args = TrainingArguments(
    output_dir=cfg["model"]["output_dir"],
    per_device_train_batch_size=train_cfg["batch_size"],
    gradient_accumulation_steps=train_cfg["grad_accumulation"],
    num_train_epochs=train_cfg["epochs"],
    learning_rate=float(train_cfg["learning_rate"]),
    fp16=True,
    logging_steps=train_cfg["logging_steps"],

    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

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
    eval_dataset=eval_dataset,   # ✅ REQUIRED
    data_collator=data_collator,
)

# =====================
# TRAIN
# =====================
trainer.train()

# =====================
# SAVE
# =====================
model.save_pretrained(cfg["model"]["output_dir"])
tokenizer.save_pretrained(cfg["model"]["output_dir"])

print("✅ Stage1 training complete")

# # Random Search.......gor 10% training  it took around 10 hours .........................................................
# import yaml, torch, os, subprocess, random
# from datasets import load_from_disk
# from transformers import (
#     AutoTokenizer, AutoModelForCausalLM,
#     TrainingArguments, Trainer, BitsAndBytesConfig
# )
# from peft import LoraConfig, get_peft_model

# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# torch.backends.cuda.matmul.allow_tf32 = True

# with open("config.yaml") as f:
#     cfg = yaml.safe_load(f)

# MODEL_PATH = cfg["model"]["model_path"]
# MAX_LENGTH = cfg["model"]["max_length"]
# DATASET_PATH = cfg["chunk_data"]["dataset_path"]

# # =====================
# # RANDOM SEARCH
# # =====================
# def sample_hyperparams():
#     batch = random.choice([1, 2])
#     grad_acc = random.choice([4, 8, 16])

#     return {
#         "lr": random.choice([5e-7, 1e-6, 2e-6]),
#         "batch": batch,
#         "grad_acc": grad_acc,
#         "warmup": random.uniform(0.03, 0.08),
#         "weight_decay": random.choice([0.0, 0.01]),
#         "r": random.choice([16, 32, 64]),
#         "scheduler": random.choice(["cosine", "linear"]),
#     }

# hp = sample_hyperparams()
# print("🔥 Stage1 HP:", hp)

# # =====================
# # DATA
# # =====================
# dataset = load_from_disk(DATASET_PATH).shuffle(seed=42)

# train_test = dataset.train_test_split(test_size=0.05)
# train_dataset = train_test["train"]
# eval_dataset = train_test["test"]

# tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
# tokenizer.pad_token = tokenizer.eos_token

# def tokenize(x):
#     text = x["text"] + tokenizer.eos_token
#     return tokenizer(text, truncation=True, max_length=MAX_LENGTH)

# train_dataset = train_dataset.map(tokenize, remove_columns=["text"])
# eval_dataset = eval_dataset.map(tokenize, remove_columns=["text"])

# # =====================
# # MODEL
# # =====================
# bnb = BitsAndBytesConfig(
#     load_in_4bit=False,
#     bnb_4bit_compute_dtype=torch.bfloat16
# )

# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_PATH,
#     device_map="auto",
#     torch_dtype=torch.bfloat16,
#     quantization_config=None
# )

# model.resize_token_embeddings(len(tokenizer))

# lora_config = LoraConfig(
#     r=hp.get("r", 16),
#     lora_alpha=hp.get("r", 16) * 2,
#     target_modules=cfg["lora"]["target_modules"],

#     # 🔥 FIX: MUST BE ZERO for your model
#     lora_dropout=0.0,

#     bias="none",
#     task_type="CAUSAL_LM",
# )
# model = get_peft_model(model, lora_config)

# # =====================
# # DATA COLLATOR
# # =====================
# class Collator:
#     def __init__(self, tok):
#         self.tok = tok

#     def __call__(self, batch):
#         out = self.tok.pad(batch, return_tensors="pt")
#         labels = out["input_ids"].clone()
#         labels[labels == self.tok.pad_token_id] = -100
#         out["labels"] = labels
#         return out

# # =====================
# # TRAINING ARGS
# # =====================
# args = TrainingArguments(
#     output_dir=cfg["model"]["output_dir"],
#     per_device_train_batch_size=hp["batch"],
#     gradient_accumulation_steps=hp["grad_acc"],
#     learning_rate=hp["lr"],
#     num_train_epochs=cfg["training_stage1"]["epochs"],
#     warmup_ratio=hp["warmup"],
#     weight_decay=hp["weight_decay"],
#     lr_scheduler_type=hp["scheduler"],

#     logging_dir="runs/stage1",
#     logging_steps=10,

#     eval_strategy="epoch",
#     save_strategy="epoch",

#     report_to="tensorboard",

#     fp16=True,
#     max_grad_norm=0.3
# )

# trainer = Trainer(
#     model=model,
#     args=args,
#     train_dataset=train_dataset,
#     eval_dataset=eval_dataset,
#     data_collator=Collator(tokenizer),
# )

# trainer.train()

# model.save_pretrained(cfg["model"]["output_dir"])
# tokenizer.save_pretrained(cfg["model"]["output_dir"])

# print("✅ Stage1 complete")


