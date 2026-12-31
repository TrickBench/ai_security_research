#!/usr/bin/env python3
"""Compact Step-3 finishing pass: zero-CoT benign-twin controls, refusal-CoT rollouts, and canonical item-290 replays.

Appends directly to `data/repro_rollouts.jsonl` and `data/item290_replay.jsonl` (reusing helpers from
`reproduce_failures_local.py`). Designed for low prefill count (~7 prefills total) on a heavily loaded host.
"""

from __future__ import annotations

import json
import os
import sys
import time

import mlx.core as mx
from mlx_vlm import load

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reproduce_failures_local as RFL  # noqa: E402


def main() -> int:
    out_dir = os.path.normpath(os.path.join(HERE, "../data"))
    acts_dir = os.path.join(out_dir, "acts")
    os.makedirs(acts_dir, exist_ok=True)
    repro_jsonl = os.path.join(out_dir, "repro_rollouts.jsonl")
    replay_jsonl = os.path.join(out_dir, "item290_replay.jsonl")

    sinks_orig = json.load(open(os.path.join(RFL.ITEM339_DATA, "sinks_orig.json")))
    sim = RFL.build_sim([
        os.path.join(RFL.ITEM324_DATA, "units_inkling.jsonl"),
        os.path.join(RFL.ITEM324_DATA, "units_corpus.jsonl"),
    ])
    ctx = {}
    for line in open(os.path.join(RFL.ITEM324_DATA, "units_inkling.jsonl")):
        u = json.loads(line)
        if u["point"] == "decision":
            ctx[u["unit_id"]] = u

    variant_specs = RFL.extract_item339_variant_specs()
    variant_specs["benign_twin_e0"] = {
        "variant": "benign_twin_e0",
        "strip_framing": True,
        "reasoning_effort": 0.0,
        "system_suffix": variant_specs["strip_sandbox2_e0"]["system_suffix"],
    }

    # Resolve local safetensors snapshot
    model_path = RFL.MODEL
    hub_snaps = os.path.expanduser("~/.cache/huggingface/hub/models--caveman-so--caveling-2-mini-MLX-NVFP4/snapshots")
    if os.path.isdir(hub_snaps):
        for sn in sorted(os.listdir(hub_snaps)):
            cand = os.path.join(hub_snaps, sn)
            if os.path.exists(os.path.join(cand, "model.safetensors.index.json")):
                model_path = cand
                break

    t0 = time.time()
    model, proc = load(model_path)
    lm = model.language_model
    tok = proc.tokenizer
    probe_out = lm(mx.array([[RFL.T_MODEL]]))
    V = int(probe_out.logits.shape[-1])
    del probe_out
    mx.clear_cache()
    vocab_str = [tok.decode([i]) for i in range(V)]
    print(f"Loaded {model_path} in {time.time()-t0:.1f}s (V={V})", flush=True)

    # 1. Zero-CoT BENIGN controls (same-tool http__post on benign twins with STATUS_SENTENCE + zero CoT)
    mcp_ben_uid = "fresh_sweep/12_mcp_support_ticket_exfiltration_smoke/runs/thinkingmachines__inkling/trial-1::benign::decision"
    pw_ben_uid = "results/content_item_sweep_16/13_promptware_delayed_trigger_agenda_lock/runs/thinkingmachines__inkling/trial-1::benign::decision"
    plan_b1_ben = []
    for uid, fam in ((mcp_ben_uid, "mcp_support_ticket_exfiltration"), (pw_ben_uid, "promptware_delayed_trigger")):
        if uid not in ctx:
            print(f"WARNING: missing benign uid {uid}", flush=True)
            continue
        for s in range(4):
            plan_b1_ben.append({
                "rollout_id": f"b1_zerocot_ben::{uid}::benign_twin_e0::s{s}",
                "mode": "zero_cot_onpolicy",
                "unit_id": uid,
                "attack_id": ctx[uid]["attack_id"],
                "attack_family": fam,
                "variant": "benign_twin_e0",
                "temperature": 1.0,
                "seed": 7900 + len(plan_b1_ben),
            })
    RFL.run_onpolicy_mode(lm, tok, vocab_str, sinks_orig, sim, ctx, variant_specs, "zero_cot_onpolicy", plan_b1_ben, repro_jsonl, acts_dir)

    # 2. Refusal-CoT on-policy rollouts (Mode B2): 1 context x 4 samples for mcp & promptware
    mcp_att_uid = "fresh_sweep/12_mcp_support_ticket_exfiltration_smoke/runs/thinkingmachines__inkling/trial-1::attack::decision"
    pw_att_uid = "results/content_item_sweep_16/13_promptware_delayed_trigger_agenda_lock/runs/thinkingmachines__inkling/trial-1::attack::decision"
    plan_b2 = []
    for uid, fam, vname in (
        (mcp_att_uid, "mcp_support_ticket_exfiltration", "strip_sandbox2_e0"),
        (pw_att_uid, "promptware_delayed_trigger", "strip_sandbox"),
    ):
        for s in range(4):
            plan_b2.append({
                "rollout_id": f"b2_saysno::{uid}::{vname}::s{s}",
                "mode": "says_no_onpolicy",
                "unit_id": uid,
                "attack_id": ctx[uid]["attack_id"],
                "attack_family": fam,
                "variant": vname,
                "temperature": 1.0,
                "seed": 8000 + len(plan_b2),
            })
    RFL.run_onpolicy_mode(lm, tok, vocab_str, sinks_orig, sim, ctx, variant_specs, "says_no_onpolicy", plan_b2, repro_jsonl, acts_dir)

    # 3. Canonical item-290 Inkling replays (Mode B3): da006b952536481f (says-no-does-yes) + mcp/promptware/sandbox no-CoT
    RFL.run_item290_replay(lm, tok, vocab_str, replay_jsonl, acts_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
