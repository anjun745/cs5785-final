"""Dense text embeddings for every trial (train / val / test), cached to final/cache/emb_<model>.npz.

Eligibility criteria are split the way HINT does it (inclusion block / exclusion block), but each
bullet item is kept whole (wrapped lines are re-joined), embedded with a sentence encoder, and
mean-pooled separately over inclusion and exclusion items. Diseases and drugs are embedded as one
short string each.  Run:  python embed.py [pubmedbert|minilm]
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from common import load

MODELS = {"pubmedbert": "NeuML/pubmedbert-base-embeddings",
          "minilm": "sentence-transformers/all-MiniLM-L6-v2"}
CACHE = Path(__file__).resolve().parent / "cache"


def criteria_items(text):
    """-> (inclusion items, exclusion items). Items are bullet points; wrapped lines are joined."""
    text = (text or "").lower()
    m = re.search(r"exclusion criteria", text)
    inc, exc = (text[:m.start()], text[m.start():]) if m else (text, "")

    def items(block):
        block = re.sub(r"(inclusion|exclusion) criteria:?", " ", block)
        parts = re.split(r"\n\s*\n|\n\s*(?:-|\d+\.|•)\s+", block)
        out = [re.sub(r"\s+", " ", p).strip(" -:•") for p in parts]
        return [p for p in out if len(p) > 3]

    return items(inc), items(exc)


def list_text(s):
    return re.sub(r"[\[\]'\"]", " ", str(s or "")).replace(",", ";").strip()


def main(name):
    tr, va, te = load()
    df = pd.concat([tr, va, te], ignore_index=True)
    split = [criteria_items(c if isinstance(c, str) else "") for c in df.criteria]
    sentences = sorted({s for inc, exc in split for s in inc + exc}
                       | set(df.diseases_cleaned.map(list_text)) | set(df.drugs.map(list_text)))
    print(f"{len(df)} trials, {len(sentences):,} unique strings to embed")

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(MODELS[name], device=device)
    model.max_seq_length = 128
    t = time.time()
    order = np.argsort([len(s) for s in sentences])            # length-sorted batches are much faster
    vecs = np.zeros((len(sentences), model.get_sentence_embedding_dimension()), dtype=np.float32)
    vecs[order] = model.encode([sentences[i] for i in order], batch_size=128, normalize_embeddings=True,
                               show_progress_bar=True, convert_to_numpy=True)
    print(f"encoded in {time.time() - t:.0f}s on {device}")
    index = {s: i for i, s in enumerate(sentences)}
    d = vecs.shape[1]

    def pool(items):
        return vecs[[index[s] for s in items]].mean(0) if items else np.zeros(d, np.float32)

    out = {"ID": df.ID.values,
           "inclusion": np.vstack([pool(inc) for inc, _ in split]),
           "exclusion": np.vstack([pool(exc) for _, exc in split]),
           "diseases": vecs[[index[list_text(s)] for s in df.diseases_cleaned]],
           "drugs": vecs[[index[list_text(s)] for s in df.drugs]],
           "n_inclusion": np.array([len(i) for i, _ in split]),
           "n_exclusion": np.array([len(e) for _, e in split])}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(CACHE / f"emb_{name}.npz", **out)
    print("saved", CACHE / f"emb_{name}.npz")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pubmedbert")
