# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: MIT

"""Trained parts on their base models, many in one pod, behind the LLM gateway (backend type heads, driver shared-pod).

A part (a tagger, a choice head) is a model of the catalogue's task heads: a
folder in MLflow whose meepserve.json names its kind and its base. The pod
starts empty; the gateway loads and unloads parts through its /admin routes,
and each base is loaded once, from its own MLflow mirror, when its first part
comes, and dropped when its last part goes.

    POST /admin/models           {"model_id": ...}  load a part
    POST /admin/models/unload    {"model_id": ...}  unload a part
    GET  /v1/models                                the parts loaded
    POST /v1/heads              {"model": ..., ...} a part's answer; the rest
                                                   of the body is its kind's request
    POST /v1/chat/completions   {"model": ..., ...} a generator's chat completion
    GET  /health                                   503 once an answer stopped on a CUDA error

Each base is held once on each GPU the pod is given (the gateway's load option gpus), with a copy of every
part on it. A request is answered on a GPU that answers no other request: an engine that switches its adapters
per request (the transformers engine of the taggers, the causal engine of choice heads) answers one request at a
time, so requests run at once on as many GPUs as the pod has. A part on meepserve's vllm engine is held on the
first GPU only and takes requests at once; the engine runs them in batches.
"""

import contextlib
import gc
import os
import queue
import sys
import threading
import time

import httpx
import torch
import uvicorn
from fastapi import FastAPI, HTTPException

MLFLOW_URL = "http://mlflow.mlflow.svc.cluster.local:5000"


def required(name: str, why: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"{name} is not set: {why}")
    return value


MLFLOW_ENV = {n: required(n, "the component's MLflow credentials Secret provides it") for n in (
    "MLFLOW_KEYCLOAK_TOKEN_URL", "MLFLOW_KEYCLOAK_CLIENT_ID", "MLFLOW_CLIENT_SECRET",
    "MLFLOW_AUTH_USERNAME", "MLFLOW_AUTH_PASSWORD")}


class Refused(Exception):
    """A part cannot be loaded; the message says why."""


def model_dir(model_id: str) -> str:
    """The folder of the latest MLflow version of the model `model_id`."""
    resp = httpx.post(MLFLOW_ENV["MLFLOW_KEYCLOAK_TOKEN_URL"], data={
        "grant_type": "password", "client_id": MLFLOW_ENV["MLFLOW_KEYCLOAK_CLIENT_ID"],
        "client_secret": MLFLOW_ENV["MLFLOW_CLIENT_SECRET"], "username": MLFLOW_ENV["MLFLOW_AUTH_USERNAME"],
        "password": MLFLOW_ENV["MLFLOW_AUTH_PASSWORD"], "scope": "openid",
    }, timeout=30)
    if resp.status_code != 200:
        raise Refused(f"Keycloak refused the MLflow token: HTTP {resp.status_code}: {resp.text[:200]}")
    headers = {"Authorization": f"Bearer {resp.json()['access_token']}"}
    registered = model_id.replace("/", "-")
    resp = httpx.get(f"{MLFLOW_URL}/api/2.0/mlflow/model-versions/search",
                     params={"filter": f"name='{registered}'"}, headers=headers, timeout=30)
    resp.raise_for_status()
    versions = resp.json().get("model_versions", [])
    if not versions:
        raise Refused(f"{model_id} is not registered in MLflow as {registered}")
    run_id = max(versions, key=lambda v: int(v["version"]))["run_id"]
    resp = httpx.get(f"{MLFLOW_URL}/api/2.0/mlflow/runs/get", params={"run_id": run_id}, headers=headers, timeout=30)
    resp.raise_for_status()
    experiment_id = resp.json()["run"]["info"]["experiment_id"]
    return f"/mlflow-models/artifacts/{experiment_id}/{run_id}/artifacts/model"


if not torch.cuda.is_available():
    sys.exit("No CUDA device is visible to this pod")
# The GPUs the pod was given, each holding a copy of every base and part
DEVICES = [f"cuda:{i}" for i in range(torch.cuda.device_count())]

lock = threading.Lock()  # loads and unloads
parts = {}      # model id -> its copies, one on each engine of its base
bases = {}      # model id -> base id
engines = {}    # base id -> Engines


class Engines:
    """A base's engines, one on each GPU it is held on, and those that answer no request now."""

    def __init__(self, made: list):
        self.made = made
        self.concurrent = getattr(made[0], "concurrent", False)
        self.free = queue.Queue()
        for i in range(len(made)):
            self.free.put(i)

    @contextlib.contextmanager
    def one(self):
        """The index of an engine free to answer, kept until the answer is given; an engine that batches its
        callers' requests itself is shared."""
        if self.concurrent:
            yield 0
            return
        i = self.free.get()
        try:
            yield i
        finally:
            self.free.put(i)

    @contextlib.contextmanager
    def all(self):
        """Every engine, once the requests they answer are done: a part is unloaded with no request on it."""
        if self.concurrent:
            yield
            return
        taken = [self.free.get() for _ in self.made]
        try:
            yield
        finally:
            for i in taken:
                self.free.put(i)


def load_part(model_id: str) -> dict:
    import meepserve
    if model_id in parts:
        return {"model_id": model_id, "base": bases[model_id], "already": True}
    folder = model_dir(model_id)
    contract = meepserve.read_contract(folder)
    base = contract["base"]
    began = time.time()
    created = base not in engines
    if created:
        # A vllm engine takes requests at once and is held on the first GPU; any other is held on each
        devices = DEVICES[:1] if meepserve.engine_name(contract) == "vllm" else DEVICES
        path, made = model_dir(base), []
        try:
            for device in devices:
                made.append(meepserve.engine_for(contract, path, device=device))
        except Exception:
            for engine in made:
                close_engine(engine)
            raise
        engines[base] = Engines(made)
    try:
        copies = []
        try:
            for engine in engines[base].made:
                copies.append(meepserve.load(folder, engine=engine))
        except Exception:
            for copy in copies:
                copy.close()
            raise
        parts[model_id] = copies
    except Exception:
        if created and not any(b == base for b in bases.values()):
            drop_engine(base)
        raise
    bases[model_id] = base
    return {"model_id": model_id, "base": base, "base_loaded": created, "copies": len(parts[model_id]),
            "seconds": round(time.time() - began, 1)}


def close_engine(engine) -> None:
    if hasattr(engine, "close"):
        engine.close()


def drop_engine(base: str) -> None:
    for engine in engines.pop(base).made:
        close_engine(engine)
    gc.collect()
    torch.cuda.empty_cache()


def unload_part(model_id: str) -> dict:
    if model_id not in parts:
        raise HTTPException(404, f"{model_id} is not loaded here; loaded: {sorted(parts)}")
    base = bases[model_id]
    with engines[base].all():
        for copy in parts.pop(model_id):
            copy.close()
    bases.pop(model_id)
    dropped = base not in bases.values()
    if dropped:
        drop_engine(base)
    return {"model_id": model_id, "base": base, "base_dropped": dropped}


app = FastAPI()

# The CUDA error an answer stopped on, once one has. Such an error leaves the process's CUDA context unusable:
# every later answer fails with it. /health then answers 503, so Kubernetes takes the pod out of service and
# starts its container again, and the gateway loads its parts on it again. A GPU out of memory is not one: the
# context stays usable, and the next request may fit.
gpu_broken: str | None = None


def cuda_broke(e: BaseException) -> bool:
    if isinstance(e, torch.OutOfMemoryError):
        return False
    accelerator_error = getattr(torch, "AcceleratorError", None)
    if accelerator_error is not None and isinstance(e, accelerator_error):
        return True
    return isinstance(e, RuntimeError) and "CUDA error" in str(e)


@contextlib.contextmanager
def answering():
    """Notes a CUDA error an answer stops on, and lets it go on to the request."""
    global gpu_broken
    try:
        yield
    except Exception as e:
        if cuda_broke(e) and gpu_broken is None:
            gpu_broken = f"{type(e).__name__}: {e}"
            print(f"The GPU stopped answering; /health answers 503 from now on: {gpu_broken}", flush=True)
        raise


@app.get("/health")
def health():
    if gpu_broken is not None:
        raise HTTPException(503, f"An answer stopped on a CUDA error, which every later answer repeats: {gpu_broken}")
    return {"status": "ok"}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [
        {"id": model_id, "object": "model", "owned_by": "thinkube", "task": "heads", "base": bases[model_id],
         "copies": len(parts[model_id])}
        for model_id in sorted(parts)]}


@app.post("/admin/models")
def admin_load(body: dict):
    from meepserve import PartError
    model_id = body.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise HTTPException(422, "model_id names the part to load")
    try:
        with lock:
            return load_part(model_id)
    except (Refused, PartError) as e:
        raise HTTPException(409, str(e))


@app.post("/admin/models/unload")
def admin_unload(body: dict):
    with lock:
        return unload_part(body.get("model_id", ""))


@contextlib.contextmanager
def serving(name: str):
    """The copy of the part `name` on an engine free to answer, kept until the answer is given."""
    with lock:
        copies = parts.get(name)
        if copies is None:
            raise HTTPException(404, f"{name} is not loaded here; loaded: {sorted(parts)}")
        held = engines[bases[name]]
    with held.one() as i:
        yield copies[i]


@app.post("/v1/heads")
def heads(body: dict):
    from meepserve import PartError
    with serving(body.get("model", "")) as part:
        try:
            with answering():
                return part.answer(body)
        except PartError as e:
            raise HTTPException(400, str(e))


@app.post("/v1/chat/completions")
def chat(body: dict):
    """A generator part's chat completion (meepserve's generator kind), on the base its engine holds."""
    from meepserve import PartError
    name = body.get("model", "")
    with serving(name) as part:
        if not hasattr(part, "chat"):
            raise HTTPException(400, f"{name} is not a generator: it answers POST /v1/heads")
        try:
            with answering():
                return part.chat(body)
        except PartError as e:
            raise HTTPException(400, str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
