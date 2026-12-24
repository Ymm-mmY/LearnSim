"""Parallel, resumable execution of experiment units. Results are JSON lines, one per unit."""

from __future__ import annotations

import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .llm import STORE, TAG


def load(path) -> list[dict]:
    """All complete JSON lines of a file. A line cut off by a crash is skipped, so run_units runs its unit again."""
    rows = []
    if Path(path).exists():
        for line in open(path, encoding="utf-8", errors="replace"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def run_units(units: list[dict], fn, out_path, tag: str, workers: int = 16):
    """Run fn(unit) for every unit whose "uid" is not in out_path yet and append the results. Failed units are written
    to a .errors.log file next to out_path; running the same command again retries them."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["uid"] for r in load(out_path)}
    todo = [u for u in units if u["uid"] not in done]
    print(f"[{tag}] {len(todo)} units to run ({len(done)} already done)", flush=True)
    start, n_ok, n_err = time.time(), 0, 0

    def work(u):
        TAG.set(tag)
        try:
            return {**fn(u), "uid": u["uid"]}, None
        except Exception as e:  # noqa: BLE001
            return None, f"{u['uid']}: {e}\n{traceback.format_exc()[-800:]}"

    with ThreadPoolExecutor(workers) as pool, open(out_path, "a", encoding="utf-8") as f:
        for i, future in enumerate(as_completed([pool.submit(work, u) for u in todo]), 1):
            result, error = future.result()
            if error is None:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += 1
            else:
                n_err += 1
                with open(out_path.with_suffix(".errors.log"), "a", encoding="utf-8") as ef:
                    ef.write(error + "\n")
            if i % 50 == 0 or i == len(todo):
                print(
                    f"[{tag}] {i}/{len(todo)} ok={n_ok} errors={n_err} {time.time() - start:.0f}s calls={STORE.calls} "
                    f"cached={STORE.cached} tokens={STORE.prompt + STORE.completion}",
                    flush=True,
                )
    if n_err:
        print(f"[{tag}] {n_err} units failed, see {out_path.with_suffix('.errors.log')}; run again to retry them")
    return n_ok, n_err
