"""Download the local models into HF_HOME. Runs early in the image build, so it only needs huggingface_hub.
Keep the names in step with EMBED_MODEL / RERANK_MODEL (retrieval/components.py) and PII_MODEL (retrieval/guard.py)."""

from huggingface_hub import snapshot_download

MODELS = ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Reranker-0.6B", "urchade/gliner_multi_pii-v1"]
SKIP = ["*.onnx", "onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot"]

for name in MODELS:
    snapshot_download(name, ignore_patterns=SKIP)
# GLiNER's base model: only its config and tokenizer are read
snapshot_download("microsoft/mdeberta-v3-base", allow_patterns=["config.json", "spm.model", "tokenizer_config.json"])
print("models cached")
