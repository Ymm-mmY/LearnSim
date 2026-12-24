"""Client for any OpenAI-compatible chat endpoint, with a persistent cache, retries and token accounting.

Configuration (environment variables, or a .env file in the repository root; see .env.example):
  LEARNSIM_BASE_URL, LEARNSIM_API_KEY    default endpoint
  LEARNSIM_BASE_URL_GLM, ..._API_KEY_GLM endpoint for models whose name starts with "glm-" (any prefix works)
  LEARNSIM_STUDENT_MODEL                 executes the cards and plays the baselines
  LEARNSIM_JUDGE_MODEL                   writes the materials, plays the tutor and judges

Every reply is cached under (model, messages, parameters, nonce). The nonce identifies the simulated student and the
step, so that two students with identical prompts still get independent samples, while running the same student again
reproduces it without new calls.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.lstrip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv(ROOT / ".env")
STUDENT_MODEL = os.environ.get("LEARNSIM_STUDENT_MODEL", "deepseek-v4.1-flash")
JUDGE_MODEL = os.environ.get("LEARNSIM_JUDGE_MODEL", "glm-5.3")
CACHE_DIR = Path(os.environ.get("LEARNSIM_CACHE", ROOT / "runs"))
TAG = contextvars.ContextVar("llm_tag", default="untagged")  # labels the calls of an experiment in the token log


def _endpoint(model: str) -> tuple[str, str]:
    prefix = model.split("-")[0].upper()
    url = os.environ.get(f"LEARNSIM_BASE_URL_{prefix}") or os.environ.get("LEARNSIM_BASE_URL")
    key = os.environ.get(f"LEARNSIM_API_KEY_{prefix}") or os.environ.get("LEARNSIM_API_KEY", "")
    if not url:
        raise RuntimeError("Set LEARNSIM_BASE_URL and LEARNSIM_API_KEY (see .env.example).")
    return url.rstrip("/") + "/chat/completions", key


def _model_params(model: str) -> dict:
    """Settings used in the paper. Reasoning is switched off, or set to low for GLM-5.3, which always reasons."""
    if model.startswith(("deepseek", "glm-5.2")):
        return {"thinking": {"type": "disabled"}}
    return {"reasoning_effort": "low"} if model.startswith("glm") else {}


# ------------------------------------------------------------------ cache and token accounting
class _Store:
    """SQLite cache, token log and counters, shared by all threads."""

    def __init__(self):
        self.lock, self.conn = threading.Lock(), None
        self.calls = self.cached = self.prompt = self.completion = 0

    def _open(self):
        if self.conn is None:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(CACHE_DIR / "llm_cache.sqlite"), check_same_thread=False, timeout=60)
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, reply TEXT)")
        return self.conn

    def get(self, key):
        with self.lock:
            row = self._open().execute("SELECT reply FROM replies WHERE key=?", (key,)).fetchone()
            self.cached += row is not None
        return json.loads(row[0]) if row else None

    def put(self, key, reply, model):
        u = reply["usage"] or {}
        record = {
            "time": round(time.time(), 2),
            "tag": TAG.get(),
            "model": model,
            "prompt": u.get("prompt_tokens", 0),
            "completion": u.get("completion_tokens", 0),
        }
        with self.lock:
            conn = self._open()
            conn.execute("INSERT OR REPLACE INTO replies VALUES (?,?)", (key, json.dumps(reply)))
            conn.commit()
            with open(CACHE_DIR / "token_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            self.calls += 1
            self.prompt += record["prompt"]
            self.completion += record["completion"]


STORE = _Store()
_CLIENT = httpx.Client(timeout=240, limits=httpx.Limits(max_connections=256, max_keepalive_connections=128))


# ------------------------------------------------------------------ calls
def _stream(url: str, key: str, body: dict) -> dict:
    """One streamed chat completion. Streaming keeps the connection active while a model reasons; a stream that ends
    before the model has finished counts as an error."""
    headers = {"Accept": "text/event-stream", **({"Authorization": f"Bearer {key}"} if key else {})}
    body = dict(body, stream=True, stream_options={"include_usage": True})
    content, usage, finished, reason = [], None, False, None
    with _CLIENT.stream("POST", url, json=body, headers=headers) as r:
        if r.status_code != 200:
            r.read()
            r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                finished = True
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError(f"stream error: {str(chunk['error'])[:200]}")
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                content.append((choice.get("delta") or {}).get("content") or "")
                reason = choice.get("finish_reason") or reason
    if not (finished or reason):
        raise RuntimeError("stream ended before the model finished")
    return {"content": "".join(content), "usage": usage, "finish_reason": reason}


def chat(
    messages: list[dict],
    model: str = STUDENT_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 900,
    nonce: str = "",
    retries: int = 6,
) -> dict:
    """Returns {"content": str, "usage": dict, "finish_reason": str}, from the cache if this call was made before."""
    params = _model_params(model)
    if "reasoning_effort" in params:
        max_tokens = max(max_tokens, 6000)  # leave room for the reasoning tokens
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, **params}
    cache_key = hashlib.sha256(json.dumps([body, nonce], sort_keys=True).encode()).hexdigest()
    hit = STORE.get(cache_key)
    if hit is not None:
        return hit
    url, api_key = _endpoint(model)
    error = None
    for attempt in range(retries):
        try:
            out = _stream(url, api_key, body)
            cut_off = "reasoning_effort" in params and out["finish_reason"] == "length"
            if out["content"].strip() and not cut_off:
                STORE.put(cache_key, out, model)
                return out
            error = "reply cut off by the token limit" if cut_off else "empty reply"
            body["max_tokens"] = max(16000, body["max_tokens"])  # reasoning tokens count towards the limit
            continue
        except httpx.HTTPStatusError as e:
            code, error = e.response.status_code, f"HTTP {e.response.status_code}: {e.response.text[:200]}"
            if code in (400, 401, 403, 404):  # wrong key, model or request: trying again does not help
                raise RuntimeError(f"{model}: {error}") from None
            if code == 429:
                time.sleep(20 + 20 * random.random())
        except Exception as e:  # noqa: BLE001
            error = str(e)
        time.sleep(min(30, 1.5 * 2**attempt) * (0.5 + random.random()))
    raise RuntimeError(f"{model}: no reply after {retries} attempts: {error}")


def parse_json(text: str) -> dict | None:
    """The first JSON object in a model reply, or None."""
    start = (text or "").find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            try:
                return json.loads(text[start : i + 1])
            except json.JSONDecodeError:
                return None
    return None
