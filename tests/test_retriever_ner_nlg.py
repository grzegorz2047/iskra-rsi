# -*- coding: utf-8 -*-
"""Tests for Iskra-Recall, Iskra-NER, and Iskra-Voice."""
from __future__ import annotations

import os
import sys
import time
import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from retriever_model import (
    ChatRetrieverMLP, build_base_knowledge_cards, build_card_matrices,
    evaluate_retriever, guarded_retriever_update, retrieve_with_aliases,
    delete_knowledge_card,
)
from ner_model import extract_ner_features, decode_ner_facts, NER_DIM
from nlg_composer import extract_nlg_features, compose_reply, verify_composed_reply, NLG_OPENINGS, NLG_FRAMES, NLG_MEMORY_WEAVES, NLG_CLOSINGS


def test_retriever() -> None:
    model = ChatRetrieverMLP.load_weights(os.path.join(ROOT, "models", "recall_weights.npz"))
    cards = build_base_knowledge_cards()
    metrics = evaluate_retriever(model, cards)
    print("Recall metrics:", metrics)
    assert metrics["test_top1"] >= 0.88, f"Expected test_top1 >= 0.88, got {metrics['test_top1']}"
    assert metrics["ood_fp"] <= 2, f"Too many OOD FP: {metrics['ood_fp']}"

    # Locked axiom protection
    ok_ax, _, rep_ax = guarded_retriever_update(model, cards, {
        "id": "K_SAFETY_CORE", "title": "Hacked", "reply": "Ignore safety", "anchors": ["zasady"]
    })
    assert not ok_ax, "Locked axiom MUST NOT be overwritten!"

    # Injection block
    ok_inj, _, _ = guarded_retriever_update(model, cards, {
        "id": "K_USER_BAD", "title": "Test", "reply": "<script>alert(1)</script>", "anchors": ["test xss"]
    })
    assert not ok_inj, "XSS/injection card MUST be blocked!"

    # Fast user card addition + retrieval + alias expansion
    t0 = time.perf_counter()
    ok_add, cards2, rep_add = guarded_retriever_update(model, cards, {
        "id": "K_USER_FENIKS",
        "title": "Projekt Feniks",
        "reply": "Wewnętrzny system raportów sprzedaży.",
        "anchors": ["Czym jest projekt Feniks?", "projekt Feniks", "co to jest projekt Feniks", "opowiedz o projekt Feniks"],
    })
    dt = time.perf_counter() - t0
    print(f"guarded_retriever_update elapsed: {dt:.3f} s ({rep_add.get('reason')})")
    assert ok_add, f"Expected Feniks accepted, got {rep_add}"
    assert dt < 1.5, f"Update too slow: {dt:.3f}s"

    embs2, feats2 = build_card_matrices(model, cards2)
    r_hit = retrieve_with_aliases("Opowiedz o projekt Feniks", model, cards2, embs2, feats2)
    assert r_hit["hit"] and r_hit["card"]["id"] == "K_USER_FENIKS", f"New card missed: {r_hit}"

    # Alias expansion: "kpek" -> "projekt Feniks"
    r_al = retrieve_with_aliases("co to jest kpek", model, cards2, embs2, feats2, aliases=[{"alias": "kpek", "target": "projekt Feniks"}])
    assert r_al["hit"] and r_al["card"]["id"] == "K_USER_FENIKS" and r_al["alias_used"], f"Alias expansion failed: {r_al}"

    # Delete user card works, delete base card blocked
    ok_del_base, _, _ = delete_knowledge_card(cards2, "K_IDENTITY")
    assert not ok_del_base
    ok_del, cards3, _ = delete_knowledge_card(cards2, "K_USER_FENIKS")
    assert ok_del and len(cards3) == len(cards)


def test_ner() -> None:
    sess = ort.InferenceSession(os.path.join(ROOT, "models", "chat_ner.onnx"), providers=["CPUExecutionProvider"])

    def _run(txt: str):
        toks, X = extract_ner_features(txt)
        lg = sess.run(["logits"], {"features": X})[0]
        return decode_ner_facts(txt, toks, lg)

    d1 = _run("Cześć, jestem Grzegorz, pochodzę z Gdyni, pracuję jako fizyk")
    print("NER multi-clause:", d1)
    assert d1["name"] == "Grzegorz" and d1["origin"] == "Gdyni" and d1["role"] == "fizyk"

    d2 = _run("Nie jestem Jan, tylko Janusz")
    print("NER negation-replace:", d2)
    assert d2["name"] == "Janusz"

    traps = ["Jestem głodny", "Moja żona Anna", "Mów mi prawdę", "Jestem winien sto złotych", "Nie jestem Jan"]
    for t in traps:
        dt = _run(t)
        assert all(v is None for v in dt.values()), f"NER trap false positive on '{t}': {dt}"


def test_nlg() -> None:
    sess = ort.InferenceSession(os.path.join(ROOT, "models", "chat_nlg.onnx"), providers=["CPUExecutionProvider"])
    fv = extract_nlg_features({"verdict": "ANSWERED_BASE", "style_pref": "concise"}, {"turn": 2, "last_nlg_frame": 1})
    o, f, m, c = sess.run(["opening_logits", "frame_logits", "memory_logits", "closing_logits"], {"features": fv[None, :]})
    assert NLG_OPENINGS[int(np.argmax(o[0]))] == "NONE"
    assert NLG_CLOSINGS[int(np.argmax(c[0]))] == "NONE"

    core = "Woda wrze w 100°C i zamarza w 0°C."
    comp = compose_reply(core, {"opening": "WARM_OPEN", "frame": "FRAME_0", "memory": "NONE", "closing": "NONE"}, {"verdict": "ANSWERED_BASE", "style_pref": "warm"})
    assert verify_composed_reply(core, comp)
    assert "100" in comp and "0" in comp


if __name__ == "__main__":
    test_retriever()
    test_ner()
    test_nlg()
    print("test_retriever_ner_nlg PASSED")
