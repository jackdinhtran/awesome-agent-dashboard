"""The uibk model beside the bridge (kbsearch.py, the choice uibk-bm25): installed the first time it is chosen, started
when a message needs it, its memory freed after IDLE seconds without one, stopped with the choice or with the bridge.

It needs PyTorch and Python 3.12, so it has its own Python, apart from the bridge's:
  HOME/env        that Python and its packages (../uibk/requirements.txt), made with uv, which also brings Python 3.12
  HOME/model      the model at one fixed version, every file checked by its sha256: it runs its own Python code
  HOME/installed  what is installed (stamp()); another version installs again
HOME is shared by every copy of the dashboard of this user, so a second copy downloads nothing.

  <data>/uibk/vectors   one file per record text: the model reads a record once
  <data>/uibk.json      where the bridge listens for the other programs (the terminal hook, a session's inbox server):
                        127.0.0.1, a port and a one-time key
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .uibk_worker import name_of

MODEL = "https://huggingface.co/DataScience-UIBK/uibk-embedding-v1/resolve/b18df82e77306006a1dd0162199f6dfeacb5492e/"
FILES = {  # name: (bytes, sha256)
    "1_HybridTokens/config.json": (364, "c462369d4f66f5d7aea607eb8fc70f7f362b85561cdcb2b6791a711f34395a5e"),
    "1_HybridTokens/model.safetensors": (41000912, "c42363bb43bcfadef8154bc5d13cdc14231242e8b57676c5242590bde2dfbc6f"),
    "branched_transformer.py": (6383, "846cd532c56aeae03479e5d098a5d663ebbf705188d14ea71e3812d67ccc0da4"),
    "config.json": (1897, "96bb04f4a23e761660ab3f9eff9c6b63ad63d33d707aeaf1a0d8bf7c64150675"),
    "config_sentence_transformers.json": (1516, "0e5d228d692068d5fa8375ed7dfe6a9737e71a3c007caa3eb4f42bd29209d187"),
    "dense_branch.safetensors": (80246240, "1e924278f9c2ec9c7dc326892a19ade45feb72cf2a780bef77006e0bc07ccac6"),
    "hybrid_tokens.py": (14729, "f4ea6f286eeccff8622efeef8e5dd3a20aac27f627acff2fbc412578c0e836e2"),
    "model.safetensors": (596076280, "8a66be0525cff10c0b1ba931336c49f1637fc4791a34a7d63eca3ee2dae67636"),
    "modules.json": (224, "64390edd440445f64829a8f03d12de843736d41473e50093bb9cbd5231ca3e98"),
    "sentence_bert_config.json": (82, "d49d65963771993c383e5b62725f7669525a04c63f64db47503c84e58d475e49"),
    "tokenizer.json": (3583846, "23abe2a8f5640f8836c24cead7b76e77613b846824d7540151c6d90d7c2f4869"),
    "tokenizer_config.json": (541, "008503cd9e0f0b60f59c1813156a6f9f11e28e46ce6c044b211eace9f5780c8e"),
}
NEEDS = Path(__file__).resolve().parents[1] / "uibk" / "requirements.txt"
WORKER = Path(__file__).with_name("uibk_worker.py")
TORCH_CPU = "https://download.pytorch.org/whl/cpu"  # without it the GPU build comes, several GB
ROOM = 4 * 2**30     # free disk an install needs: 2.2 GB stay, the rest is for the downloads
IDLE = 30 * 60       # seconds without a message until the model's memory is freed (the owner, 2026-12-31)
WAIT = 30            # seconds a message waits for its records: the model loads in about 8
INLINE = 8           # at most this many unread records are read while a message waits, about half a second each
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def home() -> Path:
    return Path(os.environ.get("AAD_UIBK_DIR") or Path.home() / ".cache" / "awesome-agent-dashboard" / "uibk")


def python_in(env: Path) -> Path:
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def stamp() -> str:
    return hashlib.sha256((NEEDS.read_text(encoding="utf-8") + MODEL + json.dumps(FILES)).encode()).hexdigest()


def installed() -> bool:
    try:
        return (home() / "installed").read_text(encoding="utf-8") == stamp() and python_in(home() / "env").exists()
    except OSError:
        return False


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(2**20):
            h.update(part)
    return h.hexdigest()


# -- the install --------------------------------------------------------------------------------------------------------
def _run(args: list) -> None:
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       stdin=subprocess.DEVNULL, timeout=3600, **NO_WINDOW)
    if r.returncode:
        raise ValueError((r.stderr or r.stdout).strip()[-300:] or f"{args[0]} ended with {r.returncode}")


def _uv() -> str:
    """uv from the PATH, else one of its own."""
    if got := shutil.which("uv"):
        return got
    tools = home() / "tools"
    if not python_in(tools).exists():
        _run([sys.executable, "-m", "venv", tools])
    _run([python_in(tools), "-m", "pip", "install", "--quiet", "uv"])
    return str(python_in(tools).with_name("uv.exe" if os.name == "nt" else "uv"))


def _packages() -> None:
    uv, env = _uv(), home() / "env"
    if not python_in(env).exists():
        _run([uv, "venv", "--quiet", "--python", "3.12", env])
    needs = NEEDS
    if sys.platform == "darwin":  # no build of PyTorch is named +cpu there: every one is
        needs = home() / "requirements.txt"
        needs.write_text(NEEDS.read_text(encoding="utf-8").replace("+cpu", ""), encoding="utf-8")
    _run([uv, "pip", "install", "--quiet", "--python", python_in(env), "-r", needs, "--extra-index-url", TORCH_CPU,
          "--index-strategy", "unsafe-best-match"])


def _model(said, opener=urllib.request.urlopen) -> None:
    folder, total, done = home() / "model", sum(n for n, _ in FILES.values()), 0
    for name, (size, want) in FILES.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not (path.exists() and path.stat().st_size == size and sha(path) == want):
            side = path.with_name(path.name + ".part")
            with opener(MODEL + name, timeout=60) as r, open(side, "wb") as f:
                while part := r.read(2**20):
                    f.write(part)
                    said("the model", int(100 * (done + f.tell()) / total))
            if sha(side) != want:
                side.unlink()
                raise ValueError(f"{name} is not the version that was checked")
            os.replace(side, path)
        done += size
        said("the model", int(100 * done / total))


def install(said, packages=_packages, model=_model) -> None:
    """said(step, percent). A step that is done is not done again, so a broken download goes on where it stopped."""
    home().mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(home()).free
    if free < ROOM:
        raise ValueError(f"it needs {ROOM / 2**30:.0f} GB of free disk, {free / 2**30:.1f} GB are free at {home()}")
    said("the packages", 0)
    packages()
    model(said)
    (home() / "installed").write_text(stamp(), encoding="utf-8")


# -- the bridge's side --------------------------------------------------------------------------------------------------
class Worker:
    """The running model."""

    def __init__(self, data: Path):
        for name, (_, want) in FILES.items():
            if name.endswith(".py") and sha(home() / "model" / name) != want:
                raise OSError(f"{name} of the model was changed: it is not run")
        vectors = data / "uibk" / "vectors"
        vectors.mkdir(parents=True, exist_ok=True)
        with open(data / "uibk" / "worker.log", "wb") as log:
            self.p = subprocess.Popen([str(python_in(home() / "env")), "-I", str(WORKER), str(home() / "model"), str(vectors)],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", **NO_WINDOW)
        self._answer()

    def _answer(self) -> dict:
        line = self.p.stdout.readline()
        if not line:
            raise OSError("the uibk model ended; see uibk/worker.log in the bridge's data folder")
        got = json.loads(line)
        if got.get("error"):
            raise OSError(got["error"])
        return got

    def ask(self, body: dict) -> dict:
        self.p.stdin.write(json.dumps(body) + "\n")
        self.p.stdin.flush()
        return self._answer()

    def alive(self) -> bool:
        return self.p.poll() is None

    def kill(self) -> None:
        self.p.kill()

    def end(self) -> None:
        self.p.kill()
        self.p.wait()
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except OSError:
                pass


class Uibk:
    """One per bridge. tell({"state", "step", "percent", "error"}) is what Settings shows. state: not installed,
    installing, failed, reading (the records, the first time), ready."""

    def __init__(self, data: Path, tell, worker=Worker, install=install, installed=installed, clock=time.monotonic):
        self.data, self.tell, self.new_worker, self.install, self.installed, self.clock = Path(data), tell, worker, install, installed, clock
        self.on, self.busy, self.failed = False, False, ""
        self.worker, self.used, self.server, self.said = None, 0.0, None, None
        self.lock = threading.Lock()   # one question to the model at a time
        self.state = threading.Lock()  # guards busy and the listener

    def say(self, state: str, step: str = "", percent: int = 0, error: str = "") -> None:
        now = {"state": state, "step": step, "percent": percent, "error": error}
        if now != self.said:
            self.said = now
            self.tell(now)

    def unread(self, texts: list[str]) -> list[str]:
        folder = self.data / "uibk" / "vectors"
        return [t for t in dict.fromkeys(texts) if not (folder / name_of(t)).exists()]

    def round(self, on: bool, texts: list[str]) -> None:
        """The bridge's look every few seconds. on: uibk is the choice. texts: every record as the model reads it."""
        self.on = on
        if not on:
            self.stop()
            if not self.busy:
                self.say("ready" if self.installed() else "not installed")
            return
        self.listen()
        if self.worker and self.clock() - self.used > IDLE and self.lock.acquire(blocking=False):
            try:
                self._end()
            finally:
                self.lock.release()
        if self.failed:
            return
        with self.state:
            if self.busy:
                return
            if self.installed() and not self.unread(texts):
                self.say("ready")
                return
            self.busy = True
        threading.Thread(target=self._prepare, args=(texts,), daemon=True).start()

    def _prepare(self, texts: list[str]) -> None:
        """The install, then the records the model has not read; a message in between is still answered."""
        try:
            if not self.installed():
                self.install(lambda step, percent: self.say("installing", step, percent))
            todo = sorted(self.unread(texts), key=len)
            for i in range(0, len(todo), 8):
                if not self.on:
                    return
                self.say("reading", f"{len(todo)} records", int(100 * i / len(todo)))
                self.ask({"op": "read", "texts": todo[i:i + 8]})
                time.sleep(0.02)  # a message that waits for the model gets its turn
            self._forget(texts)
            self.say("ready")
        except Exception as e:  # noqa: BLE001: Settings says why; the owner's next press tries again
            if self.on:
                self.failed = f"{str(e)[:300]}"
                self.say("failed", error=self.failed)
        finally:
            self.busy = False

    def _forget(self, texts: list[str]) -> None:
        """Vectors of texts no record has any more."""
        keep = {name_of(t) for t in texts}
        for f in (self.data / "uibk" / "vectors").glob("*.npy"):
            if f.name not in keep:
                f.unlink(missing_ok=True)

    def ask(self, body: dict) -> dict:
        with self.lock:
            if not self.on:
                raise OSError("uibk is not the chosen search")
            if self.worker is None or not self.worker.alive():
                self.worker = self.new_worker(self.data)
            self.used = self.clock()
            try:
                return self.worker.ask(body)
            finally:
                self.used = self.clock()

    def score(self, query: str, texts: list[str]) -> dict:
        if not self.installed():
            raise OSError("uibk is not installed yet")
        if len(self.unread(texts)) > INLINE:
            raise OSError("uibk is still reading the records")
        return self.ask({"op": "score", "query": query, "texts": texts})

    def _end(self) -> None:
        if self.worker is not None:
            self.worker.end()
            self.worker = None

    def stop(self) -> None:
        self.on = False
        with self.state:
            if self.server is not None:
                (self.data / "uibk.json").unlink(missing_ok=True)
                self.server.shutdown()
                self.server.server_close()
                self.server = None
        if (w := self.worker) is not None:
            w.kill()  # a long read ends now, not at its end
            with self.lock:
                self._end()

    def listen(self) -> None:
        with self.state:
            if self.server is not None:
                return
            me, key = self, secrets.token_hex(16)

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_POST(self):
                    if not secrets.compare_digest(self.headers.get("X-Key") or "", key):
                        return self.send_error(403)
                    try:
                        d = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                        code, got = 200, me.score(str(d["query"]), [str(t) for t in d["texts"]])
                    except (OSError, ValueError, KeyError) as e:
                        code, got = 503, {"error": str(e)[:300]}
                    raw = json.dumps(got).encode()
                    try:
                        self.send_response(code)
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                    except OSError:
                        pass  # the message waited WAIT seconds and went on

            self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            self.server.daemon_threads = True
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
            path = self.data / "uibk.json"
            side = path.with_name("uibk.json.new")
            side.unlink(missing_ok=True)
            with os.fdopen(os.open(side, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
                json.dump({"port": self.server.server_address[1], "key": key}, f)
            os.replace(side, path)


# -- every program's side -----------------------------------------------------------------------------------------------
def score(data: Path, query: str, texts: list[str], timeout: float = WAIT) -> dict:
    """{"word", "whole"}: one number per text. OSError when uibk does not answer in time: not chosen, still installing or
    reading, or the bridge is off."""
    try:
        at = json.loads((Path(data) / "uibk.json").read_text(encoding="utf-8"))
    except ValueError as e:
        raise OSError(f"uibk.json: {e}") from None
    req = urllib.request.Request(f"http://127.0.0.1:{at['port']}/score", data=json.dumps({"query": query, "texts": texts}).encode(),
                                 headers={"Content-Type": "application/json", "X-Key": at["key"]})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        got = json.load(r)
    if len(got["word"]) != len(texts) or len(got["whole"]) != len(texts):
        raise OSError("uibk answered for other records")
    return got
