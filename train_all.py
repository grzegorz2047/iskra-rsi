# -*- coding: utf-8 -*-
"""Unified trainer for all 4 Iskra models (pure-NumPy -> ONNX) + 5-seed RSI benchmark."""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time

from retriever_model import train_retriever
from ner_model import train_ner
from nlg_composer import train_nlg
from train_pragmatics_rsi import train_pragmatics_rsi
from math_model import train_math


def main() -> None:
    t0 = time.perf_counter()
    print("1/5 Training Iskra-Recall (chat_recall.onnx)...")
    r_ret = train_retriever()
    print("   ", r_ret["metrics"])

    print("2/5 Training Iskra-NER (chat_ner.onnx)...")
    r_ner = train_ner()
    print("   ", r_ner["metrics"])

    print("3/5 Training Iskra-Voice (chat_nlg.onnx)...")
    r_nlg = train_nlg()
    print("   ", r_nlg["metrics"])

    print("4/5 Training Iskra-Pragmatics + 5-seed DGM/RSI benchmark (chat_pragmatics.onnx)...")
    r_prag = train_pragmatics_rsi()
    print("   ", json.dumps(r_prag["methods"], ensure_ascii=False, indent=2))

    print("5/5 Training Iskra-MathNet research model (chat_math.onnx)...")
    r_math = train_math()
    print("   ", json.dumps(r_math["metrics"], ensure_ascii=False), f"({r_math['file_bytes']} B, {r_math['train_seconds']} s)")

    dt = time.perf_counter() - t0
    print(f"All 5 Iskra models trained & exported in {dt:.1f} s.")


if __name__ == "__main__":
    main()
