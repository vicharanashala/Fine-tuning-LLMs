import yaml
import os
from pymongo import MongoClient
from bson import ObjectId
from datasets import Dataset, load_from_disk

# =====================
# LOAD CONFIG
# =====================
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

qa_cfg = cfg["qa_mongo"]

REFRESH = qa_cfg.get("refresh_data", True)
DATASET_PATH = qa_cfg.get("dataset_path", "qa_dataset")

# =====================
# USE EXISTING DATASET
# =====================
if not REFRESH and os.path.exists(DATASET_PATH):
    print(f"⚡ Loading existing dataset from {DATASET_PATH}")
    dataset = load_from_disk(DATASET_PATH)
    print(f"✅ Loaded {len(dataset)} samples")
    exit(0)

# =====================
# FETCH FROM MONGO (FULL DATA)
# =====================
print("🔄 Fetching QA data from MongoDB (full dataset)...")

client = MongoClient(qa_cfg["uri"])
db = client[qa_cfg["db"]]

answers_col = db[qa_cfg["answers_collection"]]
questions_col = db[qa_cfg["questions_collection"]]

data = []

# =====================
# BUILD QUERY
# =====================
query = {}

if qa_cfg.get("answer_status_filter"):
    query["status"] = {"$in": qa_cfg["answer_status_filter"]}

if qa_cfg.get("only_final_answer"):
    query["isFinalAnswer"] = True

# =====================
# FETCH ANSWERS (NO LIMIT)
# =====================
cursor = answers_col.find(query).batch_size(500)

for ans in cursor:
    qid = ans.get("questionId")
    answer_text = ans.get("answer", "").strip()

    if not qid or len(answer_text) < 10:
        continue

    # =====================
    # FETCH QUESTION
    # =====================
    try:
        question_doc = questions_col.find_one({"_id": ObjectId(qid)})
    except:
        continue

    if not question_doc:
        continue

    question_text = question_doc.get("question", "").strip()
    details = question_doc.get("details", {})

    state = details.get("state", "")
    district = details.get("district", "")
    crop = details.get("crop", "")
    domain = details.get("domain", "")

    # =====================
    # NORMALIZATION
    # =====================
    state = state.strip().title()
    district = district.strip().title()
    crop = crop.strip().title()
    domain = domain.strip().title()

    if len(question_text) < 5:
        continue

    data.append({
        "q": question_text,
        "a": answer_text,
        "state": state,
        "district": district,
        "crop": crop,
        "domain": domain
    })

print(f"Collected {len(data)} QA pairs")

assert len(data) > 0, "No QA data found!"

# =====================
# CREATE DATASET
# =====================
dataset = Dataset.from_list(data)

# =====================
# SAVE
# =====================
dataset.save_to_disk(DATASET_PATH)

print(f"✅ QA dataset saved to {DATASET_PATH}")