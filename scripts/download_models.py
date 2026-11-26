# import os

# MODEL_DIR = "checkpoints"

# os.makedirs(MODEL_DIR, exist_ok=True)

# print("Model download setup is not configured yet.")
# print("Expected model files:")

# models = [
#     "baseline_best.pt",
#     "resnet18_best.pt",
#     "efficientnet_b0_best.pt",
#     "efficientnet_b0_generalized.pt",
# ]

# for model in models:
#     print("-", os.path.join(MODEL_DIR, model))

# print(
#     "\nUpload these checkpoints to Hugging Face or GitHub Releases, "
#     "then add their download URLs to this script."
# )





import os
from huggingface_hub import hf_hub_download

# Hugging Face model repository
REPO_ID = "Durgjeet/RealTrace-AI"

# Local checkpoint directory
MODEL_DIR = "checkpoints"

os.makedirs(MODEL_DIR, exist_ok=True)

# All required trained model checkpoints
MODELS = [
    "baseline_best.pt",
    "resnet18_best.pt",
    "efficientnet_b0_best.pt",
    "efficientnet_b0_generalized.pt",
    "efficientnet_b0_robust.pt",
]


def download_models():
    print("\n====================================")
    print("      RealTrace AI Model Setup")
    print("====================================\n")

    for model in MODELS:
        local_path = os.path.join(MODEL_DIR, model)

        # Skip models that already exist
        if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
            print(f"[EXISTS] {model}")
            continue

        print(f"[DOWNLOADING] {model}")

        try:
            downloaded_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=model,
                repo_type="model",
                local_dir=MODEL_DIR,
            )

            print(f"[SUCCESS] {model}")
            print(f"Location: {downloaded_path}\n")

        except Exception as e:
            print(f"[FAILED] {model}")
            print(f"Error: {e}\n")

    print("====================================")
    print("       Model Setup Completed")
    print("====================================")

    print("\nCheckpoint status:")

    for model in MODELS:
        path = os.path.join(MODEL_DIR, model)

        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"[READY] {model}")
        else:
            print(f"[MISSING] {model}")


if __name__ == "__main__":
    download_models()
