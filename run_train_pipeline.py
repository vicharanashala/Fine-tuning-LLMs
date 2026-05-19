# Model 3
import subprocess
import sys
import os

def run_step(name, cmd, env=None):
    print(f"\n🚀 Running: {name}")
    print(f"Command: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, env=env)

    if result.returncode != 0:
        print(f"❌ {name} failed with code {result.returncode}")
        sys.exit(result.returncode)

    print(f"✅ {name} completed\n")


if __name__ == "__main__":
    # =====================
    # ENV (shared)
    # =====================
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # =====================
    # STEP 1: Stage1 (Chunk training)
    # =====================
    run_step(
        "Stage1 - Chunk LoRA Training",
        ["python", "train_cpt_lora.py"],
        env
    )

    # =====================
    # STEP 2: Stage2 (QA training)
    # =====================
    run_step(
        "Stage2 - QA LoRA Training",
        ["python", "train_sft_lora.py"],
        env
    )

    print("🎯 Full pipeline completed successfully")
