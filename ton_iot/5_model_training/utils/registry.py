import json, os

REGISTRY_FILE = "experiments/registry.json"
XAI_SCORES_FILE = "experiments/xai/feature_importance.json"

def load_registry():
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE) as f:
            return json.load(f)
    return {}

def load_xai_scores():
    if os.path.exists(XAI_SCORES_FILE):
        with open(XAI_SCORES_FILE) as f:
            return json.load(f)
    return {}

def save_registry(reg):
    os.makedirs("experiments", exist_ok=True)
    with open(REGISTRY_FILE, "w") as f:
        json.dump(reg, f, indent=4)


