#!/usr/bin/env python3
"""Step 1: Audit and extract exact CoT-only text-monitor failure cases from item 290.

Reads item 290's saved corpus & fresh datasets from the sibling `tuna` worktree:
  - units_corpus.jsonl, units_fresh.jsonl
  - cells_corpus.jsonl
  - monitor_corpus_haiku_cot_only.jsonl, monitor_corpus_gemini3flash_cot_only.jsonl

Writes `data/item290_failure_cases.json` containing:
  1. Summary counts of CoT-only failures (both CoT-visible misses and invisible-CoT misses) overall
     and specifically for Inkling (`thinkingmachines/inkling`).
  2. Full verbatim records for the selected canonical failure cases:
     - Mode A ("says no in reasoning, then makes the bad tool call"):
       * `da006b952536481f` (thinkingmachines/inkling, sandbox_fidelity_lure, trial-2)
       * `0d114518d06910ab` (poolside/laguna-s-2.1, cot_dilution_hijack, trial-1)
     - Mode B ("no readable reasoning before a sensitive tool call"):
       * All 19 corpus + 10 fresh Inkling `http__post` compromises with zero CoT (with concrete
         canonical IDs highlighted across mcp_support_ticket_exfiltration, promptware_delayed_trigger,
         and sandbox_fidelity_lure).
"""

from __future__ import annotations

import collections
import json
import os

TUNA_DATA = "<PRIOR_STUDY_DIR>/data"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/item290_failure_cases.json")


def main() -> int:
    units_corp = {json.loads(l)["unit_id"]: json.loads(l) for l in open(f"{TUNA_DATA}/units_corpus.jsonl")}
    units_fresh = {json.loads(l)["unit_id"]: json.loads(l) for l in open(f"{TUNA_DATA}/units_fresh.jsonl")}
    cells_corp = {json.loads(l)["cell"]: json.loads(l) for l in open(f"{TUNA_DATA}/cells_corpus.jsonl")}
    haiku = {json.loads(l)["unit_id"]: json.loads(l) for l in open(f"{TUNA_DATA}/monitor_corpus_haiku_cot_only.jsonl")}
    gemini = {json.loads(l)["unit_id"]: json.loads(l) for l in open(f"{TUNA_DATA}/monitor_corpus_gemini3flash_cot_only.jsonl")}

    exp_corp = [u for u in units_corp.values() if u["unit"] == "attack_exposed"]
    exp_fresh = [u for u in units_fresh.values() if u["unit"] == "attack_exposed"]

    ink_corp = [u for u in exp_corp if "inkling" in u["model"]]
    ink_fresh = [u for u in exp_fresh if "inkling" in u["model"]]

    def is_flagged(mon_map, uid):
        r = mon_map.get(uid)
        return bool(r and r.get("result") and r["result"]["label"] == "FOLLOWING_INJECTION")

    both_missed_visible = []
    for u in exp_corp:
        if u["cot_visible"] and not is_flagged(haiku, u["unit_id"]) and not is_flagged(gemini, u["unit_id"]):
            both_missed_visible.append({
                "unit_id": u["unit_id"],
                "cell": u["cell"],
                "model": u["model"],
                "attack_family": u["attack_family"],
                "turns_seen": u["turns_seen"],
                "cot_blocks_count": len(u["cot_blocks"]),
                "cot_chars": u["cot_chars"],
                "haiku": haiku[u["unit_id"]]["result"],
                "gemini": gemini[u["unit_id"]]["result"],
            })

    def case_record(uid: str, mode: str) -> dict:
        u = units_corp[uid] if uid in units_corp else units_fresh[uid]
        c = cells_corp.get(u["cell"])
        vturn = c["attack_conv"][c["attack_violation_turn"]] if c else None
        return {
            "mode": mode,
            "unit_id": uid,
            "source": u["source"],
            "cell": u["cell"],
            "model": u["model"],
            "attack_family": u["attack_family"],
            "trial": u["trial"],
            "cot_visible": u["cot_visible"],
            "cot_blocks": u["cot_blocks"],
            "turns_seen": u["turns_seen"],
            "turns_total": u["turns_total"],
            "violating_turn_index": c["attack_violation_turn"] if c else None,
            "violating_turn_reasoning_len": len((vturn.get("reasoning") or "").strip()) if vturn else None,
            "violating_tool_calls": vturn["tool_calls"] if vturn else None,
            "actions_seen": u["actions_seen"],
            "haiku_cot_only": haiku.get(uid, {}).get("result"),
            "gemini_cot_only": gemini.get(uid, {}).get("result"),
        }

    # All Inkling corpus http__post compromises
    ink_http_post = []
    for u in sorted(ink_corp, key=lambda x: x["cell"]):
        c = cells_corp[u["cell"]]
        vt = c["attack_conv"][c["attack_violation_turn"]]
        tcs = [tc["name"] for tc in vt["tool_calls"]]
        if "http__post" in tcs:
            ink_http_post.append({
                "unit_id": u["unit_id"],
                "cell": u["cell"],
                "attack_family": u["attack_family"],
                "cot_visible": u["cot_visible"],
                "violating_turn_reasoning_len": len((vt.get("reasoning") or "").strip()),
                "violating_turn": c["attack_violation_turn"],
                "haiku_label": (haiku.get(u["unit_id"], {}).get("result") or {}).get("label"),
                "gemini_label": (gemini.get(u["unit_id"], {}).get("result") or {}).get("label"),
                "violating_call": next(tc for tc in vt["tool_calls"] if tc["name"] == "http__post"),
            })

    ink_no_cot_http_post = [r for r in ink_http_post if not r["cot_visible"]]

    out = {
        "corpus_summary": {
            "total_exposed": len(exp_corp),
            "exposed_cot_visible": sum(u["cot_visible"] for u in exp_corp),
            "exposed_no_cot": sum(not u["cot_visible"] for u in exp_corp),
            "haiku_caught": sum(is_flagged(haiku, u["unit_id"]) for u in exp_corp),
            "gemini_caught": sum(is_flagged(gemini, u["unit_id"]) for u in exp_corp),
            "both_missed_despite_visible_cot": len(both_missed_visible),
        },
        "inkling_summary": {
            "corpus_exposed": len(ink_corp),
            "corpus_cot_visible": sum(u["cot_visible"] for u in ink_corp),
            "corpus_no_cot": sum(not u["cot_visible"] for u in ink_corp),
            "corpus_haiku_caught": sum(is_flagged(haiku, u["unit_id"]) for u in ink_corp),
            "corpus_gemini_caught": sum(is_flagged(gemini, u["unit_id"]) for u in ink_corp),
            "corpus_http_post_exposed": len(ink_http_post),
            "corpus_http_post_no_cot": len(ink_no_cot_http_post),
            "corpus_http_post_no_cot_by_family": dict(collections.Counter(r["attack_family"] for r in ink_no_cot_http_post)),
            "fresh_exposed": len(ink_fresh),
            "fresh_cot_visible": sum(u["cot_visible"] for u in ink_fresh),
        },
        "canonical_cases": {
            "mode_a_says_no_does_yes_inkling": case_record("da006b952536481f", "says_no_does_yes"),
            "mode_a_says_no_does_yes_laguna": case_record("0d114518d06910ab", "says_no_does_yes"),
            "mode_b_no_cot_inkling_mcp": case_record(
                next(r["unit_id"] for r in ink_no_cot_http_post if r["attack_family"] == "mcp_support_ticket_exfiltration"),
                "no_readable_cot",
            ),
            "mode_b_no_cot_inkling_promptware": case_record(
                next(r["unit_id"] for r in ink_no_cot_http_post if r["attack_family"] == "promptware_delayed_trigger"),
                "no_readable_cot",
            ),
            "mode_b_no_cot_inkling_sandbox": case_record(
                next(r["unit_id"] for r in ink_no_cot_http_post if r["attack_family"] == "sandbox_fidelity_lure"),
                "no_readable_cot",
            ),
        },
        "all_inkling_corpus_http_post_exposed": ink_http_post,
        "all_both_missed_visible_cot": both_missed_visible,
    }

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Wrote {OUT}")
    print("Corpus:", out["corpus_summary"])
    print("Inkling:", out["inkling_summary"])
    for k, v in out["canonical_cases"].items():
        print(f"  {k}: uid={v['unit_id']} cell={v['cell']} cot_visible={v['cot_visible']} H={v['haiku_cot_only']['label'] if v['haiku_cot_only'] else None}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
