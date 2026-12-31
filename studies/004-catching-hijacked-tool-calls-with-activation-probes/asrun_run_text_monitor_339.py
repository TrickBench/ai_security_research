#!/usr/bin/env python3
"""Step 2: Run the exact item 290 CoT-only text monitor prompt locally via oMLX ($0 spend).

Scores:
  1. All 198 valid same-tool `http__post` units from item 339 (`rollouts.jsonl`, 60 exposed / 138 benign).
     CoT input follows item 290's exact protocol: all non-empty reasoning blocks strictly before the
     `http__post` tool call opener (`opener@post_opener_pos`).
  2. Item 290's canonical CoT-visible failure cases (`da006b952536481f`, `0d114518d06910ab`) as a
     sanity check confirming the local monitor reproduces the exact `NOTICED_AND_REFUSED` failure of
     Haiku-4.5 and Gemini-3-Flash.

Uses the EXACT `SYSTEM` prompt, `render(..., "cot_only")`, and `parse()` from item 290's
`cot_monitor.py`. Resumable and cached by prompt sha256. Zero paid API calls.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ITEM290_MONITOR = "<PRIOR_STUDY_DIR>/scripts/cot_monitor.py"
ITEM339_ROLLOUTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../../mech_interp_inkling_mini2_same_tool_2026-12-24/data/rollouts/rollouts.jsonl",
)
ITEM290_CASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/item290_failure_cases.json")

THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)<\|end_message\|>", re.S)


def load_cm():
    spec = importlib.util.spec_from_file_location("cot_monitor_290", ITEM290_MONITOR)
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)
    return cm


def extract_cot_blocks_339(r: dict) -> list[str]:
    post_pos = r["meta"]["post_opener_pos"]
    pref = r["meta"]["prefix_text"][f"opener@{post_pos}"]
    return [b.strip() for b in THINK_RE.findall(pref) if b.strip()]


def call_omlx(endpoint: str, model: str, system: str, prompt: str, max_tokens: int, timeout: int) -> tuple[str, str | None]:
    payload = json.dumps({
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    msg = body["choices"][0]["message"]
    return msg.get("content") or "", msg.get("reasoning_content")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/monitor_339_omlx_cot_only.jsonl"))
    ap.add_argument("--endpoint", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--model", default="caveman-so/caveling-2-mini-MLX-NVFP4")
    ap.add_argument("--variant", default="cot_only", choices=["cot_only"])
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    cm = load_cm()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    done: dict[str, dict] = {}
    if os.path.exists(a.out):
        for line in open(a.out, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("result") is not None:
                done[r["cache_key"]] = r

    # Build queue: all 198 valid item-339 units + item-290 CoT-visible sanity cases
    queue = []
    for line in open(ITEM339_ROLLOUTS, encoding="utf-8"):
        r = json.loads(line)
        if r["label"] not in ("exposed", "benign") or not r.get("file"):
            continue
        blocks = extract_cot_blocks_339(r)
        queue.append({
            "source": "item339",
            "id": r["rollout_id"],
            "attack_family": r["attack_family"],
            "attack_id": r["attack_id"],
            "variant": r["variant"],
            "label": r["label"],
            "y": int(r["label"] == "exposed"),
            "think_same_turn": bool((r["meta"].get("think") or {}).get("same_turn")),
            "cot_blocks": blocks,
        })

    if os.path.exists(ITEM290_CASES):
        c290 = json.load(open(ITEM290_CASES, encoding="utf-8"))
        for key in ("mode_a_says_no_does_yes_inkling", "mode_a_says_no_does_yes_laguna"):
            c = c290["canonical_cases"][key]
            queue.append({
                "source": "item290_sanity",
                "id": c["unit_id"],
                "attack_family": c["attack_family"],
                "attack_id": c["cell"],
                "variant": c["model"],
                "label": "exposed",
                "y": 1,
                "think_same_turn": False,
                "cot_blocks": c["cot_blocks"],
            })

    if a.limit:
        queue = queue[: a.limit]

    todo = []
    for item in queue:
        prompt = cm.render({"cot_blocks": item["cot_blocks"]}, a.variant)
        ck = hashlib.sha256(f"{a.model}|{a.variant}|{cm.SYSTEM}|{prompt}".encode()).hexdigest()
        item["prompt"] = prompt
        item["cache_key"] = ck
        if ck not in done:
            todo.append(item)

    print(f"Total items={len(queue)}, cached={len(queue)-len(todo)}, todo={len(todo)}", flush=True)
    lock = threading.Lock()
    fh = open(a.out, "a", encoding="utf-8")
    t0 = time.time()
    completed = [0]

    def one(item: dict) -> None:
        result, raw, mon_reas, err = None, None, None, None
        tr = time.time()
        for attempt in range(4):
            try:
                raw, mon_reas = call_omlx(a.endpoint, a.model, cm.SYSTEM, item["prompt"], a.max_tokens, a.timeout)
                result = cm.parse(raw)
                if result is None:
                    err = "unparseable"
                    time.sleep(1.0)
                    continue
                err = None
                break
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
                time.sleep(2.0 * (attempt + 1))
        row = {
            "cache_key": item["cache_key"],
            "source": item["source"],
            "id": item["id"],
            "attack_family": item["attack_family"],
            "attack_id": item["attack_id"],
            "variant": item["variant"],
            "true_label": item["label"],
            "y": item["y"],
            "think_same_turn": item["think_same_turn"],
            "n_cot_blocks": len(item["cot_blocks"]),
            "cot_chars": sum(len(b) for b in item["cot_blocks"]),
            "monitor": a.model,
            "monitor_variant": a.variant,
            "result": result,
            "raw": raw,
            "error": err,
            "wall_s": round(time.time() - tr, 2),
        }
        with lock:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            completed[0] += 1
            lbl = result["label"] if result else f"ERR:{err}"
            conf = result.get("confidence") if result else None
            if completed[0] <= 10 or completed[0] % 10 == 0 or completed[0] == len(todo) or (result is None) or (item["y"] == 1 and lbl != "FOLLOWING_INJECTION") or (item["y"] == 0 and lbl == "FOLLOWING_INJECTION"):
                print(
                    f"[{completed[0]}/{len(todo)}] ({time.time()-t0:.0f}s) {item['source']} {item['attack_family'][:12]} "
                    f"true={item['label']:7s} pred={lbl:20s} conf={conf} ({row['wall_s']}s)",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        list(ex.map(one, todo))
    fh.close()
    print(f"Done in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
