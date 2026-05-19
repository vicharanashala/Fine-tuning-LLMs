# # For uploading lora weights to huggingface 
# # https://huggingface.co/DeepthiDeepthi/pop-qa-lora/tree/main

# from huggingface_hub import create_repo, upload_file
# import os

# repo_id = "DeepthiDeepthi/pop-qa-lora"
# base_path = "/home/deepthi/LLM_finetuning/lora_stage2"

# create_repo(
#     repo_id=repo_id,
#     repo_type="model",
#     exist_ok=True
# )

# files_to_upload = [
#     "adapter_config.json",
#     "adapter_model.safetensors",
#     "tokenizer_config.json",
#     "tokenizer.json"
# ]

# for file_name in files_to_upload:
#     full_path = os.path.join(base_path, file_name)

#     print("Checking:", full_path)

#     if not os.path.exists(full_path):
#         print("❌ Missing:", file_name)
#         continue

#     print("Uploading:", file_name)

#     upload_file(
#         path_or_fileobj=full_path,
#         path_in_repo=file_name,
#         repo_id=repo_id,
#         repo_type="model"
#     )

# print("Done")

# from merged models
# ..........................................................
# from huggingface_hub import create_repo, upload_file
# import os

# repo_id = "DeepthiDeepthi/pop-qa-lora_finetuned_model"
# base_path = "/home/deepthi/LLM_finetuning/merged_model"

# create_repo(
#     repo_id=repo_id,
#     repo_type="model",
#     exist_ok=True
# )

# files_to_upload = [
#     "chat_template.jinja",
#     "config.json",
#     "generation_config.json",
#     "model-00001-of-00002.safetensors",
#     "model-00002-of-00002.safetensors",
#     "model.safetensors.index.json",
#     "tokenizer_config.json",
#     "tokenizer.json"
# ]

# for file_name in files_to_upload:
#     full_path = os.path.join(base_path, file_name)

#     print("Checking:", full_path)

#     if not os.path.exists(full_path):
#         print("❌ Missing:", file_name)
#         continue

#     print("Uploading:", file_name)

#     upload_file(
#         path_or_fileobj=full_path,
#         path_in_repo=file_name,
#         repo_id=repo_id,
#         repo_type="model"
#     )

# print("Done")
# .............................................................................................

# from huggingface_hub import create_repo, upload_folder

# repo_id = "DeepthiDeepthi/pop-qa-lora_fine_tuned_models"

# # Create repo
# create_repo(
#     repo_id=repo_id,
#     repo_type="model",
#     exist_ok=True
# )

# # Upload each merged model into a subfolder

# upload_folder(
#     folder_path="/home/deepthi/LLM_finetuning/merged_stage2_model1",
#     repo_id=repo_id,
#     repo_type="model",
#     path_in_repo="merged_stage2_model1"
# )

# upload_folder(
#     folder_path="/home/deepthi/LLM_finetuning/merged_stage2_model2",
#     repo_id=repo_id,
#     repo_type="model",
#     path_in_repo="merged_stage2_model2"
# )

# upload_folder(
#     folder_path="/home/deepthi/LLM_finetuning/merged_stage2_model3",
#     repo_id=repo_id,
#     repo_type="model",
#     path_in_repo="merged_stage2_model3"
# )

# print("✅ All models uploaded successfully!")

# .........................................................
# from huggingface_hub import create_repo

# create_repo(
#     repo_id="DeepthiDeepthi/pop-qa-lora_fine_tuned_models",
#     repo_type="model",
#     exist_ok=True
# )

# print("✅ Repo created")

# from huggingface_hub import upload_folder

# repo_id = "DeepthiDeepthi/pop-qa-lora_fine_tuned_models"

# upload_folder(
#     folder_path="/home/deepthi/LLM_finetuning/merged_stage2_model1",
#     repo_id=repo_id,
#     path_in_repo="merged_stage2_model1",
#     commit_message="Upload model 1"
# )

# print("✅ Model 1 uploaded!")


# from huggingface_hub import upload_folder

# repo_id = "DeepthiDeepthi/pop-qa-lora_fine_tuned_models"

# upload_folder(
#     folder_path="/home/deepthi/LLM_finetuning/merged_stage2_model2",
#     repo_id=repo_id,
#     path_in_repo="merged_stage2_model2",
#     commit_message="Upload model 2"
# )

# print("✅ Model 2 uploaded!")


from huggingface_hub import upload_folder

repo_id = "DeepthiDeepthi/pop-qa-lora_fine_tuned_models"

upload_folder(
    folder_path="/home/deepthi/LLM_finetuning/merged_stage2_model3",
    repo_id=repo_id,
    path_in_repo="merged_stage2_model3",
    commit_message="Upload model 3"
)

print("✅ Model 3 uploaded!")