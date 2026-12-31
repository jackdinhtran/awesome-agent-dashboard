"""Which search picks the records a run gets, chosen by the owner in Settings ("Knowledge base search", one choice for
every project; saved in settings/projects.kbSearch, so the bridge and the terminal hook read the same value).

  nomic        the original: places by meaning and by words, then a fixed cut-off on the meaning (records.py MATCH)
  nomic-bm25   nomic's meaning, scored per question, plus BM25
  uibk-bm25    the uibk model (uibk.py), which compares word by word, scored per question, plus BM25

The chosen search is always the one used. Only when its model does not answer are records found by words alone, as before,
and the run and Settings say so.

Scored per question: a raw cosine does not mean the same for every question, so no fixed cut-off fits all. A record's
meaning is how far it stands above the average record of the same question, in standard deviations; one cut-off then fits.

Measured 2026-12-30 on 10,121 questions not used to choose the values, over 1,531 records: 35.8% right against 22.7%,
with no more wrong records per question; uibk-bm25 41.5%.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ORIGINAL, NOMIC, UIBK = "nomic", "nomic-bm25", "uibk-bm25"
CHOICES = (ORIGINAL, NOMIC, UIBK)
SETTINGS = "settings/projects"  # .kbSearch: the owner's choice
STATE = "settings/kbSearch"     # what the page shows beside it: Ollama, the records per project, the search used last
A, HALF, CUT = 130.0, 510.0, 6.7038  # chosen on 9,879 other questions of the same set
# Under this many records the per question score has too little to compare with, and the original finds more. Measured
# 2026-12-31 on random smaller sets, right: 6 records 0% against 30%, 50 records 24.0% against 27.1%, 100 records 27.5%
# against 24.5%. Settings warns of it; the choice is still used (the owner, 2026-12-31: "We have to use the settings
# from what user choose, dont do thing implicitly")
FEW_RECORDS = 100
# BM25 adds up over the words of the message. The questions the values were chosen on hold at most 23 words; at 167 words
# BM25 alone put 500 of 1,531 records over CUT. A longer message's BM25 is scaled down to this many words
WORDS = 23
QUERY_CHARS = 2000  # as records.py search
RECORD_CHARS = 1500  # as records.py ollama_embed
NAME = {ORIGINAL: "meaning+words", NOMIC: "nomic + BM25", UIBK: "uibk + BM25"}


def chosen(store) -> str:
    got = str((store.get(SETTINGS) or {}).get("kbSearch") or ORIGINAL)
    return got if got in CHOICES else ORIGINAL


def choose(store, value) -> str:
    """The owner's choice from Settings."""
    if value not in CHOICES:
        raise ValueError(f"no knowledge base search {value!r}; the choices are {', '.join(CHOICES)}")
    from .store import is_local
    if value == UIBK and not is_local(store):
        raise ValueError("uibk needs the database on this machine (local mode).")
    store.put_many({SETTINGS: {**(store.get(SETTINGS) or {}), "kbSearch": value, "updatedAt": _now()}})
    return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def bm25(query: str, texts: list[str]) -> list[float]:
    """SQLite's BM25 of each text for the query, 0 for a text with none of its words."""
    asked = re.findall(r"\w+", query)
    out = [0.0] * len(texts)
    if not asked or not texts:
        return out
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE VIRTUAL TABLE t USING fts5(body, tokenize='porter unicode61')")
        db.executemany("INSERT INTO t(rowid, body) VALUES (?, ?)", enumerate(texts, 1))
        for i, x in db.execute("SELECT rowid, -bm25(t) FROM t WHERE t MATCH ?", (" OR ".join(f'"{w}"' for w in asked),)):
            out[i - 1] = max(0.0, x)
    finally:
        db.close()
    return out


def word_part(query: str, texts: list[str], a: float, half: float) -> list[float]:
    fit = min(1.0, WORDS / max(1, len(re.findall(r"\w+", query))))
    return [a * x * fit / (x * fit + half) for x in bm25(query, texts)]


def above(scores: dict[str, float]) -> dict[str, float]:
    """How far each record stands above the average record, in standard deviations."""
    if len(scores) < 2:
        return {i: 0.0 for i in scores}
    mean = sum(scores.values()) / len(scores)
    sd = math.sqrt(sum((x - mean) ** 2 for x in scores.values()) / (len(scores) - 1))
    return {i: (x - mean) / sd for i, x in scores.items()} if sd > 1e-9 else {i: 0.0 for i in scores}


def text_of(r: dict) -> str:
    """What a model reads of a record: the owner's words and the text, as plain_vecs; never the question it answers."""
    from .records import vec_text
    return vec_text(r.get("text") or "", r.get("words") or "")[:RECORD_CHARS]


def _nomic(rec, about: str, rows: list[dict]) -> dict[str, float]:
    from .records import dot
    q = rec.embed([about], "query")[0]
    return {i: dot(q, v) for i, v in rec.plain_vecs(rows).items()}


def _uibk(rec, about: str, rows: list[dict]) -> dict[str, float]:
    from . import uibk
    got = uibk.score(data_of(rec.store), about, [text_of(r) for r in rows], rec.uibk_wait)
    return {r["id"]: w + UIBK_WHOLE * t for r, w, t in zip(rows, got["word"], got["whole"])}


def data_of(store) -> Path:
    """The bridge's data folder: where the local database is."""
    from .config import data_dir
    path = getattr(store, "path", None)
    return Path(path).parent if path else data_dir()


# choice: (what gives a record's meaning, a and half of the word part, the cut-off)
SCORED = {NOMIC: (_nomic, A, HALF, CUT), UIBK: (_uibk, 23.0, 260.0, 6.0502)}
UIBK_WHOLE = 0.4  # the weight of uibk's whole-text part


def search(rec, about: str, rows: list[dict], choice: str = NOMIC) -> dict:
    """What Records.search gives, with "score" on each row and "cut": a row at or over it matches. OSError when the
    choice's model does not answer."""
    meaning, a, half, cut = SCORED[choice]
    about = about[:QUERY_CHARS]
    if not rows or not about.strip():
        return {"how": NAME[choice], "cut": cut, "results": []}
    sims = meaning(rec, about, rows)
    said = word_part(about, [r.get("text", "") + " " + (r.get("words") or "") for r in rows], a, half)
    far = above(sims)
    score = {r["id"]: far.get(r["id"], 0.0) + w for r, w in zip(rows, said)}
    ranked = sorted(rows, key=lambda r: -score[r["id"]])
    return {"how": NAME[choice], "cut": cut, "results": [
        {**r, "score": round(score[r["id"]], 4), "meaning": round(sims[r["id"]], 4) if r["id"] in sims else None} for r in ranked]}


# -- what the page shows ------------------------------------------------------------------------------------------------
def _keep(store, fields: dict) -> None:
    """Only these fields: the bridge, the hook and the runs each write their own."""
    if not store.update(STATE, fields):
        store.put_many({STATE: fields})


def note_used(store, project: str, choice: str, how: str) -> None:
    """The search used last, for Settings; written only when it differs from the one before. Never stops a run."""
    try:
        kept = store.get(STATE) or {}
        last = {"project": project, "choice": choice, "how": how}
        if {k: v for k, v in (kept.get("last") or {}).items() if k != "at"} != last:
            _keep(store, {"last": {**last, "at": _now()}})
    except Exception:  # noqa: BLE001
        pass


def ollama_state() -> str:
    """off: Ollama does not answer; no model: it runs without nomic-embed-text; ready."""
    from .localsearch import EMBED_MODEL, OLLAMA
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=2) as r:
            names = [str(m.get("name") or "") for m in json.load(r).get("models") or []]
    except (OSError, ValueError):
        return "off"
    return "ready" if any(n.split(":")[0] == EMBED_MODEL for n in names) else "no model"


_PULL = threading.Lock()  # held while the model downloads: one download at a time


def pull_lines():
    """Ollama's own download of nomic-embed-text: its progress lines."""
    from .localsearch import EMBED_MODEL, OLLAMA
    req = urllib.request.Request(OLLAMA + "/api/pull", data=json.dumps({"model": EMBED_MODEL}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            if line.strip():
                yield json.loads(line)


def pull(store, lines=pull_lines) -> None:
    """Downloads the model once (about 274 MB); Ollama keeps it, so the next times need nothing. The page shows how far it is."""
    if not _PULL.acquire(blocking=False):
        return
    try:
        _keep(store, {"ollama": "downloading", "percent": 0, "error": ""})
        shown, done = 0, False
        for x in lines():
            if x.get("error"):
                raise ValueError(str(x["error"]))
            done = done or x.get("status") == "success"
            now = int(100 * float(x.get("completed") or 0) / float(x["total"])) if x.get("total") else 0
            if now >= shown + 5:
                shown = now
                _keep(store, {"percent": shown})
        if not done:
            raise ValueError("the download stopped before its end")
        _keep(store, {"ollama": "ready", "percent": 100})
    except (OSError, ValueError) as e:
        _keep(store, {"ollama": "no model", "error": f"The download failed: {str(e)[:200]}"})
    finally:
        _PULL.release()


def set_up(store, state=ollama_state, pull=pull) -> None:
    """After a choice in Settings: what it needs is downloaded the first time, beside the bridge's round. uibk is set up
    by the bridge's next look (publish); a press after a failure tries again."""
    if _MODEL is not None:
        _MODEL.failed = ""
    if chosen(store) == UIBK:
        return  # it needs no Ollama

    def work():
        if state() == "no model":
            pull(store)
    threading.Thread(target=work, daemon=True).start()


_MODEL = None  # the bridge's uibk.Uibk, made at its first look; no other program has one


def model_of(store):
    global _MODEL
    if _MODEL is None:
        from .uibk import Uibk
        _MODEL = Uibk(data_of(store), lambda now: _keep(store, {"uibk": now}))
    return _MODEL


def publish(store, state: dict, every: float = 5.0, clock=time.time, on=ollama_state, fill=None, model=model_of) -> bool:
    """Writes STATE when Ollama's state or a project's number of records changed, looked at once every `every` seconds.
    state: the caller's dict, kept between rounds. The uibk model is started, fed and stopped from here. Each time Ollama
    gets ready, and after a new choice, the records that miss a vector get one beside the bridge's round: those saved
    while Ollama or its model was not there, and those of an older version."""
    if clock() - state.get("at", -every) < every or _PULL.locked():
        return False
    state["at"] = clock()
    seq = store.seq("records")
    if seq != state.get("seq"):
        from .projects import of_record
        counts: dict[str, int] = {}
        texts = []
        for r in store.find("records"):
            if r.get("status") not in ("duplicate", "superseded"):
                counts[of_record(r)] = counts.get(of_record(r), 0) + 1
                texts.append(text_of(r))
        state.update(seq=seq, counts=counts, texts=texts)
    up, choice = on(), chosen(store)
    model(store).round(choice == UIBK, state["texts"])
    if up != "ready":
        state["filled"] = ""
    elif state.get("filled") != choice:
        state["filled"] = choice
        threading.Thread(target=fill or _fill, args=(store,), daemon=True).start()
    body = {"ollama": up, "few": FEW_RECORDS, "records": state["counts"]}
    kept = store.get(STATE) or {}
    if all(kept.get(k) == v for k, v in body.items()):
        return False
    _keep(store, {**body, "at": _now()})
    return True


def _fill(store) -> None:
    from .records import Records
    try:
        Records(store, by="kb-search").reindex()
    except Exception:  # noqa: BLE001: tried again the next time Ollama gets ready
        pass
