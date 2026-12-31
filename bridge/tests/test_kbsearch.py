"""The knowledge base search the owner chose in Settings (kbsearch.py): each search, each fallback, the choice, the
first-time download of the model, and what the page is told."""

import threading

import pytest

from agent_bridge import kbsearch, projects
from agent_bridge.localdb import LocalStore
from agent_bridge.records import MATCH, WORDS_ONLY, Records
from test_records import down, fake_embed

TOPICS = [f"topic{i} alpha{i % 7} beta{i % 11} gamma{i % 13} note{i}" for i in range(kbsearch.FEW_RECORDS + 20)]
ASK = {"id": "q1", "title": "Which colour", "question": "Which colour should the harbour lamps have at night?", "options": [], "now": {}}


@pytest.fixture
def store(tmp_path):
    s = LocalStore(tmp_path / "db.sqlite")
    projects.ensure(s)
    return s


def full(store, texts=TOPICS, embed=fake_embed):
    """The records written straight to the store: add() compares each one with every other."""
    rec = Records(store, embed)
    store.put_many({f"records/dec:{i}": {"id": f"dec:{i}", "type": "dec", "n": i, "text": t, "title": t, "words": "", "status": "active",
                                         "project": "kai"} for i, t in enumerate(texts, 1)})
    Records(store, fake_embed).reindex()
    return rec


class NoModel:
    def __init__(self, store):
        pass

    def round(self, on, texts):
        pass


def last(store):
    return (store.get(kbsearch.STATE) or {}).get("last") or {}


def test_the_original_is_the_first_choice_and_a_wrong_one_is_refused(store):
    assert kbsearch.chosen(store) == kbsearch.ORIGINAL
    with pytest.raises(ValueError, match="no knowledge base search"):
        kbsearch.choose(store, "today")
    assert kbsearch.chosen(store) == kbsearch.ORIGINAL


def test_the_choice_is_saved_beside_the_other_settings(store, monkeypatch):
    asked = []
    monkeypatch.setattr(kbsearch, "set_up", asked.append)
    projects.set_cost_cap(store, 7)
    assert "nomic-bm25" in projects.owner(store, "set_kb_search", value="nomic-bm25")
    assert kbsearch.chosen(store) == kbsearch.NOMIC and projects.cost_cap(store) == 7 and asked == [store]


def test_the_per_question_search_gives_the_record_that_stands_out(store):
    rec = full(store)
    kbsearch.choose(store, kbsearch.NOMIC)
    got = rec.gate_for_run("topic42 alpha0 beta8 gamma2 note41")
    assert got["how"] == "nomic + BM25" and last(store)["how"] == "nomic + BM25"
    got = rec.gate_for_run(TOPICS[41])
    assert got["ids"][0] == "dec:42" and len(got["ids"]) <= 6
    assert rec.gate_for_run("zebra quilt marmalade")["ids"] == []


@pytest.mark.parametrize("n", [0, 1, 2, 6])
def test_few_records_still_use_the_chosen_search(store, n):
    """The owner, 2026-12-31: "We have to use the settings from what user choose, dont do thing implicitly"."""
    rec = full(store, TOPICS[:n])
    kbsearch.choose(store, kbsearch.NOMIC)
    assert rec.gate_for_run("topic1 note1")["how"] == "nomic + BM25" and last(store)["how"] == "nomic + BM25"


def test_ollama_off_goes_to_words_only_and_asks_ollama_once(store):
    calls = []
    def off(texts, kind="document"):
        calls.append(kind)
        raise OSError("Ollama down")
    rec = full(store, embed=off)
    kbsearch.choose(store, kbsearch.NOMIC)
    got = rec.gate_for_run("topic42 note41")
    assert got["how"] == WORDS_ONLY and "dec:42" in got["ids"] and calls == ["query"]
    assert Records(store, down).gate_for_run("nothing of this is there")["ids"] == []


def test_the_question_stays_out_of_the_new_vector_and_old_records_get_one(store):
    rec = Records(store, fake_embed)
    row = {"id": "dec:1", "type": "dec", "n": 1, "text": "Lamps are amber", "title": "Lamps are amber", "words": "make it amber",
           "status": "active", "project": "kai", "ask": ASK}
    store.put_many({"records/dec:1": row})
    rec.reindex()
    d = store.get("recordVecs/dec:1")
    assert d["n"] == fake_embed(["make it amber\nLamps are amber"])[0] and d["w"] != d["n"]
    assert list(rec.plain_vecs([row])["dec:1"]) == d["n"] and list(rec._vecs(search=True)["dec:1"]) == d["w"]
    store.put_many({"recordVecs/dec:1": {k: v for k, v in d.items() if k not in ("n", "nhash")}})  # written by the older code
    assert list(rec.plain_vecs([row])["dec:1"]) == d["v"]
    assert rec.reindex() == 1 and store.get("recordVecs/dec:1")["n"] == d["n"] and rec.reindex() == 0


def test_a_long_message_gets_no_more_from_its_words_than_a_short_one():
    texts = [f"{t} shared common words of every record number {i}" for i, t in enumerate(TOPICS)]
    short = max(kbsearch.word_part(" ".join(texts[:1]), texts, kbsearch.A, kbsearch.HALF))
    long = kbsearch.word_part(" ".join(texts[:40]), texts, kbsearch.A, kbsearch.HALF)
    assert sum(x >= kbsearch.CUT for x in long) == 0 and max(long) <= short


def test_bm25_takes_any_text():
    for q in ("", "?!", '"a" AND NOT (x* ^y', "NEAR OR", "\x00 lamp"):
        assert len(kbsearch.bm25(q, ["lamp", "a AND b", ""])) == 3
    assert kbsearch.bm25("lamp", ["the lamps", "x", "y", "z"])[0] > 0


def test_the_model_is_downloaded_once_with_its_progress(store):
    said = []
    kbsearch.pull(store, lines=lambda: iter([{"status": "pulling", "total": 100, "completed": c} for c in (1, 40, 100)] + [{"status": "success"}]))
    got = store.get(kbsearch.STATE)
    assert got["ollama"] == "ready" and got["percent"] == 100 and not kbsearch._PULL.locked()
    done = threading.Event()
    kbsearch.set_up(store, state=lambda: done.set() or "ready", pull=said.append)
    assert done.wait(5) and said == []


@pytest.mark.parametrize("lines", [[{"error": "no space left"}], [{"status": "pulling", "total": 10, "completed": 5}]])
def test_a_failed_download_says_so_and_can_be_tried_again(store, lines):
    kbsearch.pull(store, lines=lambda: iter(lines))
    got = store.get(kbsearch.STATE)
    assert got["ollama"] == "no model" and "The download failed" in got["error"] and not kbsearch._PULL.locked()


def test_the_page_is_told_only_what_changed(store):
    full(store, TOPICS[:6])
    state, fill = {}, lambda s: None
    look = lambda at, up: kbsearch.publish(store, state, clock=lambda: at, on=lambda: up, fill=fill, model=NoModel)
    assert look(100, "ready")
    got = store.get(kbsearch.STATE)
    assert got["ollama"] == "ready" and got["records"] == {"kai": 6} and got["few"] == kbsearch.FEW_RECORDS
    assert not look(101, "off")  # looked at a moment ago
    assert not look(200, "ready")
    kbsearch.note_used(store, "kai", "nomic", "meaning+words")
    assert look(300, "off") and last(store)["project"] == "kai"


def test_missing_vectors_are_made_when_ollama_gets_ready_and_after_a_choice(store):
    full(store, TOPICS[:2])
    state, made = {}, threading.Semaphore(0)
    look = lambda at, up: kbsearch.publish(store, state, clock=lambda: at, on=lambda: up, fill=lambda s: made.release(), model=NoModel)
    look(100, "no model")
    assert not made.acquire(timeout=0.2)
    look(200, "ready")
    assert made.acquire(timeout=5)
    look(300, "ready")
    assert not made.acquire(timeout=0.2)
    kbsearch.choose(store, kbsearch.NOMIC)
    look(400, "ready")
    assert made.acquire(timeout=5)
