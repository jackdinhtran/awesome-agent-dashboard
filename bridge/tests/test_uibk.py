"""The uibk model beside the bridge (uibk.py): installed once, started when needed, stopped with the choice, and what a
message gets while it is not there. A fake model stands in for PyTorch."""

import hashlib
import io
import json
import threading
import time

import pytest

from agent_bridge import kbsearch, projects, uibk
from agent_bridge.localdb import LocalStore
from agent_bridge.records import UIBK_OFF, Records
from agent_bridge.uibk_worker import name_of
from test_kbsearch import ASK, TOPICS, full, last
from test_records import fake_embed


class Fake:
    """Counts shared words; keeps a file per record, as the real worker does."""
    made = []

    def __init__(self, data):
        self.folder, self.up, self.asked = data / "uibk" / "vectors", True, []
        self.folder.mkdir(parents=True, exist_ok=True)
        Fake.made.append(self)

    def ask(self, body):
        self.asked.append(body)
        for t in body["texts"]:
            (self.folder / name_of(t)).write_text("x")
        if body["op"] == "read":
            return {"ok": True}
        q = set(body["query"].split())
        return {"word": [float(len(q & set(t.split()))) for t in body["texts"]], "whole": [0.0] * len(body["texts"])}

    def alive(self):
        return self.up

    def kill(self):
        self.up = False

    end = kill


def until(ok, seconds=5):
    end = time.time() + seconds
    while not ok():
        assert time.time() < end, "waited too long"
        time.sleep(0.01)


@pytest.fixture
def store(tmp_path):
    s = LocalStore(tmp_path / "db.sqlite")
    projects.ensure(s)
    return s


@pytest.fixture
def told():
    return []


@pytest.fixture
def model(tmp_path, told):
    Fake.made = []
    now = [0.0]
    m = uibk.Uibk(tmp_path, told.append, worker=Fake, install=lambda said: None, installed=lambda: True, clock=lambda: now[0])
    m.now = now
    yield m
    m.stop()


def texts_of(store):
    return [kbsearch.text_of(r) for r in store.find("records")]


def test_the_choice_is_used_through_the_bridge(store, model, told):
    rec = full(store)
    kbsearch.choose(store, kbsearch.UIBK)
    model.round(True, texts_of(store))
    until(lambda: told and told[-1]["state"] == "ready")
    got = rec.gate_for_run(TOPICS[41])
    assert got["how"] == "uibk + BM25" and got["ids"][0] == "dec:42" and last(store)["how"] == "uibk + BM25"
    assert len(Fake.made) == 1 and sum(len(a["texts"]) for a in Fake.made[0].asked if a["op"] == "read") == len(TOPICS)


def test_no_other_search_steps_in_when_uibk_is_not_there(store):
    """The owner, 2026-12-31: "We have to use the settings from what user choose, dont do thing implicitly"."""
    asked = []
    rec = full(store, embed=lambda t, k="document": asked.append(k) or fake_embed(t, k))
    kbsearch.choose(store, kbsearch.UIBK)
    got = rec.gate_for_run("topic42 note41")
    assert got["how"] == UIBK_OFF and "dec:42" in got["ids"] and asked == [] and last(store)["how"] == UIBK_OFF


def test_the_model_reads_no_question_of_a_record():
    r = {"text": "Lamps are amber", "words": "make it amber", "ask": ASK}
    assert kbsearch.text_of(r) == "make it amber\nLamps are amber"
    assert len(kbsearch.text_of({"text": "x" * 9000})) == kbsearch.RECORD_CHARS


def test_it_installs_the_first_time_only_and_says_how_far_it_is(tmp_path, told):
    there, runs = [False], []

    def install(said):
        runs.append(1)
        said("the model", 40)
        there[0] = True
    m = uibk.Uibk(tmp_path, told.append, worker=Fake, install=install, installed=lambda: there[0])
    m.round(False, [])
    assert told == [{"state": "not installed", "step": "", "percent": 0, "error": ""}]
    for _ in range(2):
        m.round(True, ["a b", "c d"])
        until(lambda: told and told[-1]["state"] == "ready" and not m.busy)
    m.round(False, [])
    m.round(True, ["a b", "c d"])
    until(lambda: not m.busy)
    assert runs == [1] and [t["state"] for t in told] == ["not installed", "installing", "reading", "ready"]
    m.stop()


def test_a_failed_install_waits_for_the_owners_next_press(tmp_path, told, store, monkeypatch):
    runs = []

    def install(said):
        runs.append(1)
        raise ValueError("no network")
    m = uibk.Uibk(tmp_path, told.append, worker=Fake, install=install, installed=lambda: False)
    m.round(True, ["a"])
    until(lambda: told and told[-1]["state"] == "failed" and not m.busy)
    m.round(True, ["a"])
    assert runs == [1] and told[-1]["error"] == "no network"
    monkeypatch.setattr(kbsearch, "_MODEL", m)
    kbsearch.set_up(store, state=lambda: "ready")
    m.round(True, ["a"])
    until(lambda: len(runs) == 2 and not m.busy)
    m.stop()


def test_another_choice_stops_it_and_its_listener(store, model, tmp_path):
    model.round(True, ["a b"])
    until(lambda: not model.busy and Fake.made)
    at = tmp_path / "uibk.json"
    assert at.exists() and uibk.score(tmp_path, "a", ["a b"])["word"] == [1.0]
    model.round(False, ["a b"])
    assert not at.exists() and not Fake.made[0].up and model.worker is None
    with pytest.raises(OSError):
        uibk.score(tmp_path, "a", ["a b"])


def test_its_memory_is_freed_when_idle_and_the_next_message_starts_it_again(model, tmp_path):
    model.round(True, ["a b"])
    until(lambda: not model.busy and Fake.made)
    model.now[0] = uibk.IDLE - 1
    model.round(True, ["a b"])
    assert Fake.made[0].up
    model.now[0] = uibk.IDLE + 1
    model.round(True, ["a b"])
    assert not Fake.made[0].up and model.worker is None
    assert uibk.score(tmp_path, "b", ["a b"])["word"] == [1.0] and len(Fake.made) == 2


def test_a_new_record_is_read_and_a_gone_one_is_forgotten(model, tmp_path):
    model.round(True, ["one", "two"])
    until(lambda: not model.busy and Fake.made)
    model.round(True, ["two", "three"])
    until(lambda: not model.busy)
    assert {f.name for f in (tmp_path / "uibk" / "vectors").iterdir()} == {name_of("two"), name_of("three")}


def test_many_unread_records_never_hold_a_message(model, tmp_path):
    model.on = True
    model.listen()
    with pytest.raises(OSError):
        uibk.score(tmp_path, "a", [f"text {i}" for i in range(uibk.INLINE + 1)])
    assert Fake.made == []


def test_the_listener_wants_its_key(model, tmp_path):
    model.round(True, ["a"])
    at = json.loads((tmp_path / "uibk.json").read_text())
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "uibk.json").write_text(json.dumps({**at, "key": "wrong"}))
    with pytest.raises(OSError, match="403"):
        uibk.score(tmp_path / "other", "a", ["a"])
    until(lambda: not model.busy)


def test_a_model_that_ends_is_started_again(model, tmp_path):
    model.round(True, ["a b"])
    until(lambda: not model.busy and Fake.made)
    Fake.made[0].up = False
    assert uibk.score(tmp_path, "a", ["a b"])["word"] == [1.0] and len(Fake.made) == 2


def test_only_the_checked_files_are_kept(tmp_path, monkeypatch):
    good = b"weights"
    monkeypatch.setenv("AAD_UIBK_DIR", str(tmp_path / "home"))
    monkeypatch.setattr(uibk, "FILES", {"sub/a.bin": (len(good), hashlib.sha256(good).hexdigest())})
    said, asked = [], []

    def opener(body):
        return lambda url, timeout: asked.append(url) or io.BytesIO(body)
    with pytest.raises(ValueError, match="not the version"):
        uibk._model(lambda *a: said.append(a), opener(b"changed"))
    assert not list((tmp_path / "home" / "model").rglob("*.*"))
    uibk.install(lambda *a: said.append(a), packages=lambda: None, model=lambda s: uibk._model(s, opener(good)))
    assert (tmp_path / "home" / "model" / "sub" / "a.bin").read_bytes() == good and said[-1] == ("the model", 100)
    uibk._model(lambda *a: None, opener(b"never asked"))
    assert len(asked) == 2 and not uibk.installed()  # its Python is not there
    env = uibk.python_in(tmp_path / "home" / "env")
    env.parent.mkdir(parents=True)
    env.write_text("")
    assert uibk.installed()
    monkeypatch.setattr(uibk, "FILES", {})
    assert not uibk.installed()  # another version installs again


def test_a_changed_model_file_is_not_run(tmp_path, monkeypatch):
    monkeypatch.setenv("AAD_UIBK_DIR", str(tmp_path / "home"))
    monkeypatch.setattr(uibk, "FILES", {"code.py": (1, "0" * 64)})
    (tmp_path / "home" / "model").mkdir(parents=True)
    (tmp_path / "home" / "model" / "code.py").write_text("x")
    with pytest.raises(OSError, match="was changed"):
        uibk.Worker(tmp_path)


def test_no_install_on_a_full_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("AAD_UIBK_DIR", str(tmp_path / "home"))
    monkeypatch.setattr(uibk, "ROOM", 2**60)
    with pytest.raises(ValueError, match="free disk"):
        uibk.install(lambda *a: None, packages=lambda: pytest.fail("started"))


def test_stopping_does_not_wait_for_a_long_read(tmp_path, told):
    gone = threading.Event()

    class Slow(Fake):
        def ask(self, body):
            assert gone.wait(5)
            raise OSError("killed")

        def kill(self):
            gone.set()
        end = kill
    m = uibk.Uibk(tmp_path, told.append, worker=Slow, install=None, installed=lambda: True)
    m.round(True, ["a"])
    until(lambda: m.worker is not None)
    start = time.time()
    m.round(False, ["a"])
    until(lambda: not m.busy)
    assert time.time() - start < 3 and told[-1]["state"] != "failed"


def test_choosing_uibk_downloads_no_ollama_model(store):
    kbsearch.choose(store, kbsearch.UIBK)
    asked = []
    kbsearch.set_up(store, state=lambda: asked.append(1) or "no model", pull=asked.append)
    time.sleep(0.1)
    assert asked == []
