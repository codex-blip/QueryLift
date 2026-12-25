"""Download the original model (3.1 GB) and the small search model (0.4 GB) from Hugging Face, in exactly the versions we used.

All other scripts load them from the local cache and never ask the internet. Files that are already there are kept.

python scripts/download_model.py
"""
import os

os.environ["HF_HUB_OFFLINE"] = "0"  # before the imports, because model.py switches the internet off

from huggingface_hub import snapshot_download  # noqa: E402

from querylift.embed import EMBEDDER  # noqa: E402
from querylift.model import MODEL, REVISION  # noqa: E402

for name, revision in ((MODEL, REVISION), EMBEDDER):
    folder = snapshot_download(name, revision=revision, allow_patterns=["*.json", "*.txt", "*.safetensors"], ignore_patterns=["onnx/*"])
    print(name, "is in", folder)
