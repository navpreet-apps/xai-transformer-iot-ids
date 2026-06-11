import hashlib
import json

def feature_fingerprint(features):
    features = sorted(features)
    blob = json.dumps(features)
    return hashlib.sha256(blob.encode()).hexdigest()
