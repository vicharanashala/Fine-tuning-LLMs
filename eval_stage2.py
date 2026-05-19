import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"   # ✅ GPU 1

import torch
import pandas as pd
import yaml
import re

from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer
from peft import PeftModel

# =====================
# CONFIG
# =====================
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

BASE_MODEL_PATH = cfg["model"]["model_path"]
STAGE2_PATH = cfg["model"]["stage2_output_dir"]
MAX_LENGTH = cfg["model"]["max_length"]

DEVICE = "cuda:0"
BATCH_SIZE = 8

df = pd.read_excel("Non-GDB reviewed questions (Test).xlsx")

# =====================
# METRICS (UNCHANGED)
# =====================
embedder = SentenceTransformer("all-MiniLM-L6-v2")
scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

def semantic_batch(gt_list, pred_list):
    emb1 = embedder.encode(gt_list, batch_size=32)
    emb2 = embedder.encode(pred_list, batch_size=32)

    return [
        float(cosine_similarity([emb1[i]], [emb2[i]])[0][0])
        for i in range(len(gt_list))
    ]

def rouge_l(gt, pred):
    return scorer.score(gt, pred)["rougeL"].fmeasure

# =====================
# TOKENIZER (UNCHANGED)
# =====================
tokenizer = AutoTokenizer.from_pretrained(
    STAGE2_PATH,
    trust_remote_code=True
)

tokenizer.padding_side = "left"

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# =====================
# MODEL (UNCHANGED)
# =====================
base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    device_map={"": DEVICE},
    dtype=torch.bfloat16,
    trust_remote_code=True
)

base.resize_token_embeddings(len(tokenizer))
model = PeftModel.from_pretrained(base, STAGE2_PATH)
model.eval()

# =====================
# CLEANING (SLIGHTLY RELAXED LENGTH)
# =====================
def clean_output(text):
    text = text.strip()

    text = re.split(r"<\|user\|>|<\|assistant\|>", text)[0]

    text = re.sub(
        r"(okay.*?|let me.*?|i think.*?|user is asking.*?|recall.*?\.)",
        "",
        text,
        flags=re.IGNORECASE
    )

    sentences = re.split(r'(?<=[.!?])\s+', text)

    clean = []
    for s in sentences:
        s = s.strip()
        if len(s) < 10:
            continue
        clean.append(s)

        # 🔥 INCREASED LIMIT (main reason for longer output)
        if len(" ".join(clean)) > 900:
            break

    return " ".join(clean).strip()

# =====================
# PROMPT (MINOR TWEAK FOR LENGTH)
# =====================
def build_prompt(row):

    return f"""<|user|>
You are an agricultural expert.

Context:
Crop: {row.get("Crop","")}
Season: {row.get("Season","")}
Domain: {row.get("Domain","")}

Question:
{row["Question"]}

Instructions:
- Adapt answer based on local climate conditions
- Provide detailed practical recommendations
- Include symptoms, causes, and management
- Include chemicals, dosage, and timing if applicable
- Give 8 to 12 complete sentences
- Ensure answer is detailed and complete
- Do NOT include reasoning steps
- Do NOT repeat the question

<|assistant|>
"""

# =====================
# GENERATION (ONLY CHANGE HERE 🔥)
# =====================
def generate_batch(rows):

    prompts = [build_prompt(r) for _, r in rows.iterrows()]

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=450,     # 🔥 increased (was 320)
            min_new_tokens=250,     # 🔥 increased (was 180)
            do_sample=False,
            repetition_penalty=1.15,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    results = []

    for i in range(len(prompts)):
        input_len = inputs["input_ids"][i].shape[0]
        gen_tokens = outputs[i][input_len:]
        text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        results.append(clean_output(text))

    return results

# =====================
# RUN (UNCHANGED)
# =====================
results = []

for i in range(0, len(df), BATCH_SIZE):

    batch_df = df.iloc[i:i+BATCH_SIZE]

    preds = generate_batch(batch_df)
    gts = batch_df["Answer"].tolist()

    sem_scores = semantic_batch(gts, preds)

    for j, (_, row) in enumerate(batch_df.iterrows()):
        results.append({
            "Question": row["Question"],
            "Answer_GT": row["Answer"],
            "FT_Pred": preds[j],
            "Semantic": sem_scores[j],
            "ROUGE": rouge_l(row["Answer"], preds[j])
        })

    print(f"Processed {min(i+BATCH_SIZE, len(df))}/{len(df)}")

pd.DataFrame(results).to_excel("final_location_aware1_improved.xlsx", index=False)

print("✅ Done (longer answers + same logic)")