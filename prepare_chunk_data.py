import yaml
import os
import re
from pymongo import MongoClient
from datasets import Dataset, load_from_disk

# =====================
# LOAD CONFIG
# =====================
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

mongo_cfg = cfg["mongo"]
chunk_cfg = cfg["chunk_data"]

REFRESH = chunk_cfg.get("refresh_data", True)
DATASET_PATH = chunk_cfg.get("dataset_path", "chunk_dataset")

# =====================
# USE EXISTING DATASET
# =====================
if not REFRESH and os.path.exists(DATASET_PATH):
    print(f"⚡ Loading existing dataset from {DATASET_PATH}")
    dataset = load_from_disk(DATASET_PATH)
    print(f"✅ Loaded {len(dataset)} samples")
    exit(0)

# =====================
# FETCH FROM MONGO (NO LIMIT)
# =====================
print("🔄 Fetching chunk data from MongoDB (full dataset)...")

client = MongoClient(mongo_cfg["uri"])
collection = client[mongo_cfg["db"]][mongo_cfg["collection"]]

texts = []

cursor = collection.find({}, {mongo_cfg["text_field"]: 1})

for doc in cursor:
    txt = doc.get(mongo_cfg["text_field"], "").strip()

    if len(txt) > 20:
        txt = re.sub(r"\s+", " ", txt)
        texts.append(txt)

print(f"Collected {len(texts)} chunks")

assert len(texts) > 0, "No data found!"

dataset = Dataset.from_dict({"text": texts})

# =====================
# SAVE
# =====================
dataset.save_to_disk(DATASET_PATH)

print(f"✅ Chunk dataset saved to {DATASET_PATH}")