"""The uibk model, in its own Python (uibk.py starts it; never imported by the bridge: it needs PyTorch).

    python -I uibk_worker.py MODEL_FOLDER VECTOR_FOLDER

One JSON line in, one JSON line out; it ends when its input closes, so it never outlives the bridge:
  {"op": "read", "texts": [...]}              the vectors of these records, kept in VECTOR_FOLDER; {"ok": true}
  {"op": "score", "query": q, "texts": [...]}  {"word": [...], "whole": [...]}, one number per text
A text is one vector per word piece, after 3 that stand for the whole text. word: for each word piece of the question its
best match in the record, added up. whole: the same over the 3 whole-text vectors.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

SLOTS = 3


def name_of(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:24] + ".npy"


def main(model, folder):
    folder = Path(folder)
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # a library that prints goes to the log, never between the answers
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      HF_MODULES_CACHE=str(Path(model).parent / "modules"))
    import numpy as np
    import torch
    from pylate import models

    torch.set_num_threads(max(1, min(6, (os.cpu_count() or 2) // 2)))
    m = models.ColBERT(model, device="cpu", trust_remote_code=True)  # its own code, checked by uibk.py before each start
    kept, table = {}, {}

    def read(texts, query):
        got = m.encode(texts, is_query=query, show_progress_bar=False, convert_to_numpy=False, batch_size=8,
                       prompt_name="query" if query else "document")
        return [torch.as_tensor(v).float() for v in got]

    def vectors(texts):
        names = [name_of(t) for t in texts]
        todo = {}
        for n, t in zip(names, texts):
            if n in kept or n in todo:
                continue
            try:
                kept[n] = torch.from_numpy(np.load(folder / n)).float()
            except (OSError, ValueError, EOFError):
                todo[n] = t
        order = sorted(todo, key=lambda n: len(todo[n]))
        for i in range(0, len(order), 8):
            part = order[i:i + 8]
            for n, v in zip(part, read([todo[n] for n in part], False)):
                kept[n] = v
                side = folder / (n + ".new")
                with open(side, "wb") as f:
                    np.save(f, v.numpy())
                os.replace(side, folder / n)
        return names

    def score(query, texts):
        names = vectors(texts)
        key = hashlib.sha1("".join(names).encode()).hexdigest()
        if key not in table:  # the records of one project, put in one block; the last 4 projects are kept
            while len(table) >= 4:
                del table[next(iter(table))]
            d = [kept[n] for n in names]
            table[key] = (torch.stack([v[:SLOTS] for v in d]), torch.cat([v[SLOTS:] for v in d]),
                          torch.repeat_interleave(torch.arange(len(d)), torch.tensor([len(v) - SLOTS for v in d])))
        whole, word, where = table[key]
        q = read([query], True)[0]
        best = torch.full((len(names), len(q) - SLOTS), -9.0).index_reduce_(0, where, word @ q[SLOTS:].T, "amax")
        return {"word": best.sum(1).tolist(), "whole": (whole @ q[:SLOTS].T).amax(1).sum(1).tolist()}

    def say(x):
        out.write(json.dumps(x) + "\n")
        out.flush()

    say({"ready": True})
    for line in sys.stdin:
        try:
            ask = json.loads(line)
            with torch.inference_mode():
                say(score(ask["query"], ask["texts"]) if ask["op"] == "score" else {"ok": bool(vectors(ask["texts"]) or True)})
        except Exception as e:  # noqa: BLE001: the next question still gets its answer
            say({"error": f"{type(e).__name__}: {str(e)[:300]}"})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
