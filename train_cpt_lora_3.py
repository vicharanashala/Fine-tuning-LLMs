# Model 3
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

model.gradient_checkpointing_enable()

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
