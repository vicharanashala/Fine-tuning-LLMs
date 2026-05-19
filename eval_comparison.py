import pandas as pd

# =====================
# LOAD FILES
# =====================
base_df = pd.read_excel("base_eval.xlsx")
ft_df = pd.read_excel("stage2_eval.xlsx")

# =====================
# MERGE
# =====================
df = pd.merge(
    base_df,
    ft_df,
    on=["State", "Crop", "Question", "Answer_GT"],
    suffixes=("_Base", "_FT")
)

# =====================
# COMPARE PER ROW
# =====================
df["Semantic_Better"] = df["Semantic_Sim_FT"] > df["Semantic_Sim_Base"]
df["F1_Better"] = df["Token_F1_FT"] > df["Token_F1_Base"]

# Difference
df["Semantic_Improvement"] = df["Semantic_Sim_FT"] - df["Semantic_Sim_Base"]
df["F1_Improvement"] = df["Token_F1_FT"] - df["Token_F1_Base"]

# =====================
# SUMMARY
# =====================
total = len(df)

sem_better = df["Semantic_Better"].sum()
f1_better = df["F1_Better"].sum()

avg_base_sem = df["Semantic_Sim_Base"].mean()
avg_ft_sem = df["Semantic_Sim_FT"].mean()

avg_base_f1 = df["Token_F1_Base"].mean()
avg_ft_f1 = df["Token_F1_FT"].mean()

print("\n📊 ===== SUMMARY =====")

print(f"\nTotal Samples: {total}")

print("\n--- Semantic Similarity ---")
print(f"Base Avg: {avg_base_sem:.4f}")
print(f"FT Avg:   {avg_ft_sem:.4f}")
print(f"FT Better in: {sem_better}/{total} ({(sem_better/total)*100:.2f}%)")

print("\n--- Token F1 ---")
print(f"Base Avg: {avg_base_f1:.4f}")
print(f"FT Avg:   {avg_ft_f1:.4f}")
print(f"FT Better in: {f1_better}/{total} ({(f1_better/total)*100:.2f}%)")

# =====================
# SAVE FINAL FILE
# =====================
df.to_excel("final_comparison.xlsx", index=False)

print("\n✅ Saved: final_comparison.xlsx")