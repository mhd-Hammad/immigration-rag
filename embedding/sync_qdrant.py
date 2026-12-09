"""Sync Qdrant with the chunk files: data fields, BM25 vectors, filter indexes; add new / delete removed chunks.

Dense vectors of existing chunks are kept (no GPU needed). New chunks get theirs from fill_dense() on Colab.
Needs QDRANT_URL and QDRANT_API_KEY in .env. Run: python -X utf8 embedding/sync_qdrant.py
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "embedding"))
from sparse import doc_vector, tokens  # noqa: E402

CHUNKS = {"laws": ROOT / "data/chunks/law_chunks.jsonl", "cases": ROOT / "data/chunks/case_chunks.jsonl"}
FILTERS = {  # same as embedding/embed.ipynb
    "laws": {"rule_id": "keyword", "path": "keyword", "parent_id": "keyword", "source": "keyword",
             "authority": "keyword", "categories": "keyword", "forms": "keyword", "cites_ids": "keyword",
             "version_year": "integer"},
    "cases": {"case_id": "keyword", "parent_id": "keyword", "section": "keyword", "source": "keyword",
              "authority": "keyword", "categories": "keyword", "forms": "keyword", "outcome": "keyword",
              "cites_ids": "keyword", "cite_targets": "keyword", "cite_paths": "keyword",
              "decision_year": "integer"},
}
BATCH = 64


def load_env() -> None:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))


def main() -> None:
    load_env()
    client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=120)
    for name, file in CHUNKS.items():
        chunks = [json.loads(l) for l in file.open(encoding="utf-8") if l.strip()]
        want = {str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])) for c in chunks}
        have, offset = set(), None
        while True:  # all point ids currently in Qdrant
            pts, offset = client.scroll(name, limit=1000, offset=offset, with_payload=False)
            have |= {str(p.id) for p in pts}
            if offset is None:
                break
        new = [c for c in chunks if str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])) not in have]
        if new:  # new chunks get BM25 and data now; their dense vector is filled on a GPU (fill_dense() on Colab)
            client.upsert(name, [models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])),
                                                    vector={"bm25": models.SparseVector(indices=[], values=[])},
                                                    payload={}) for c in new])
            print(f"{name}: added {len(new)} new chunks; run fill_dense() on Colab to give them dense vectors")
        if have - want:  # chunks removed from the data (e.g. a duplicate decision)
            client.delete(name, points_selector=models.PointIdsList(points=list(have - want)))
            print(f"{name}: deleted {len(have - want)} points no longer in the chunk file")
        texts = [c["keywords"] + "\n" + c["text"] for c in chunks]
        avg = sum(len(tokens(t)) for t in texts) / len(texts)
        for start in range(0, len(chunks), BATCH):
            ops = []
            for c, t in zip(chunks[start:start + BATCH], texts[start:start + BATCH]):
                pid = str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"]))
                idx, val = doc_vector(t, avg)
                ops.append(models.OverwritePayloadOperation(overwrite_payload=models.SetPayload(
                    payload={"page_content": c["text"], "metadata": {k: v for k, v in c.items() if k != "text"}},
                    points=[pid])))
                ops.append(models.UpdateVectorsOperation(update_vectors=models.UpdateVectors(points=[
                    models.PointVectors(id=pid, vector={"bm25": models.SparseVector(indices=idx, values=val)})])))
            client.batch_update_points(name, ops, wait=True)
            print(f"  {name}: {min(start + BATCH, len(chunks))}/{len(chunks)}", end="\r")
        # Filter indexes now live under metadata.*
        for field in client.get_collection(name).payload_schema:
            if not field.startswith("metadata."):
                client.delete_payload_index(name, field)
        for field, kind in FILTERS[name].items():
            client.create_payload_index(name, f"metadata.{field}", field_schema=kind)
        one = client.scroll(name, limit=1, with_payload=True)[0][0].payload
        print(f"\n{name}: {len(chunks)} points updated | payload keys {list(one)} | "
              f"indexes {sorted(client.get_collection(name).payload_schema)}")


if __name__ == "__main__":
    main()


def fill_dense(client: QdrantClient, dense, name: str = "cases") -> int:
    """On Colab (GPU): embed points that have no dense vector yet, from their page_content in Qdrant."""
    missing, offset = [], None
    flt = models.Filter(must_not=[models.HasVectorCondition(has_vector="dense")])
    while True:
        pts, offset = client.scroll(name, scroll_filter=flt, limit=256, offset=offset, with_payload=True)
        missing += pts
        if offset is None:
            break
    if missing:
        vecs = dense.embed_documents([p.payload["page_content"] for p in missing])
        client.update_vectors(name, [models.PointVectors(id=p.id, vector={"dense": v}) for p, v in zip(missing, vecs)])
    return len(missing)
