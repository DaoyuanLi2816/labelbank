"""v0.3.0 End-to-End Two-Stage Closed-Bank Benchmark (banking77 + clinc_oos 150-intent).

Measures the full Retrieve (Bootstrap -> Mined R1 -> Mined R2) + Stage 2 Generative
Listwise Reranker (raw and position-debiased) pipeline on TWO real fine-grained closed
label banks using Qwen/Qwen2.5-1.5B-Instruct (LoRA r=16):

  1. banking77 (77 banking intents, 2,000 train / 1,000 test)
  2. clinc_oos (150 fine-grained assistant intents, 3,000 train / 1,000 test)

Reproduce on one A100/Blackwell/L4 GPU (~15-20 min on 96 GB Blackwell):
    pip install -e ".[train]" datasets
    python examples/two_stage_benchmark_v030.py --out results/two-stage-v0.3.0.json
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from labelbank import (
    BiEncoderRetriever,
    LabelBank,
    ListwiseReranker,
    RetrieverTrainConfig,
    build_pools,
    build_training_rows,
    mining_overlap_stats,
    train_retriever,
)

DATASETS = {
    "banking77": {
        "hf_id": "PolyAI/banking77",
        "hf_kwargs": {"revision": "refs/convert/parquet"},
        "query_prefix": (
            "<instruct>Match the customer message to the banking intent it expresses.\n<query>"
        ),
        "candidate_noun": "banking intent",
        "rerank_system": (
            "Given a customer support message, identify the exact banking intent from the options."
        ),
        "train_size": 2000,
        "test_size": 1000,
    },
    "clinc150": {
        "hf_id": "clinc/clinc_oos",
        "hf_kwargs": {"name": "plus"},
        "query_prefix": (
            "<instruct>Match the user utterance to the exact assistant intent category.\n<query>"
        ),
        "candidate_noun": "intent category",
        "rerank_system": (
            "Given a user utterance, identify the exact intent category from the options."
        ),
        "train_size": 3000,
        "test_size": 1000,
    },
}


def load_closed_bank(name: str, train_size: int, test_size: int, seed: int):
    from datasets import load_dataset

    spec = DATASETS[name]
    ds = load_dataset(spec["hf_id"], **spec["hf_kwargs"])
    label_col = "intent" if "intent" in ds["train"].column_names else "label"
    label_names = ds["train"].features[label_col].names

    # For clinc_oos, exclude out-of-scope ("oos") so every query maps to a valid closed-bank entry.
    valid_ids = [i for i, lbl in enumerate(label_names) if lbl != "oos"]
    id_remap = {old: new for new, old in enumerate(valid_ids)}
    bank = LabelBank(
        ids=list(range(len(valid_ids))),
        texts=[label_names[old].replace("_", " ") for old in valid_ids],
    )

    rng = random.Random(seed)

    def sample(split, n):
        rows = [(ex["text"], id_remap[ex[label_col]]) for ex in split if ex[label_col] in id_remap]
        chosen = rng.sample(rows, min(n, len(rows)))
        return [q for q, _ in chosen], [g for _, g in chosen]

    train_q, train_gold = sample(ds["train"], train_size)
    test_q, test_gold = sample(ds["test"], test_size)
    return bank, train_q, train_gold, test_q, test_gold


def free_gpu(*objs) -> None:
    for o in objs:
        if hasattr(o, "model"):
            del o.model
        del o
    gc.collect()
    torch.cuda.empty_cache()


def eval_retriever(retriever, queries, golds, bank, batch_size):
    res = retriever.evaluate(
        queries, golds, bank, ks=(1, 3, 5, 10, 25), map_k=25, batch_size=batch_size
    )
    ranked = res.pop("ranked")
    return {k: round(float(v), 4) for k, v in res.items()}, ranked


def run_dataset_benchmark(name: str, args) -> dict:
    spec = DATASETS[name]
    train_n = args.train_size or spec["train_size"]
    test_n = args.test_size or spec["test_size"]
    bank, train_q, train_gold, test_q, test_gold = load_closed_bank(
        name, train_n, test_n, args.seed
    )
    print(
        f"\n=== [{name}] bank={len(bank)} | train={len(train_q)} | test={len(test_q)} ===",
        flush=True,
    )

    def fresh_ret(trainable: bool) -> BiEncoderRetriever:
        return BiEncoderRetriever.from_pretrained(
            args.model,
            trainable=trainable,
            lora={"r": 16, "alpha": 32},
            query_prefix=spec["query_prefix"],
            query_max_length=128,
            label_max_length=24,
        )

    out: dict = {
        "bank_size": len(bank),
        "train_size": len(train_q),
        "test_size": len(test_q),
        "pool_size": args.pool_size,
        "rerank_k": args.rerank_k,
        "arms": {},
    }

    # 1. Zero-shot
    t0 = time.perf_counter()
    base = fresh_ret(trainable=False)
    m_zs, _ = eval_retriever(base, test_q, test_gold, bank, args.eval_batch_size)
    m_zs["wall_seconds"] = round(time.perf_counter() - t0, 2)
    out["arms"]["zero_shot"] = m_zs
    print(f"  [1/5] zero_shot: MAP@25={m_zs['map@25']} R@1={m_zs['recall@1']}", flush=True)
    free_gpu(base)

    # 2. Bootstrap (random negatives)
    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    rand_pools = [
        [g] + rng.sample([i for i in bank.ids if i != g], args.pool_size - 1) for g in train_gold
    ]
    ret_boot = fresh_ret(trainable=True)
    train_retriever(
        ret_boot,
        train_q,
        [bank.texts_of(p) for p in rand_pools],
        RetrieverTrainConfig(
            epochs=1,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            lr=1e-4,
            temperature=0.01,
            seed=args.seed,
        ),
    )
    m_boot, _ = eval_retriever(ret_boot, test_q, test_gold, bank, args.eval_batch_size)
    m_boot["wall_seconds"] = round(time.perf_counter() - t0, 2)
    out["arms"]["bootstrap_random"] = m_boot
    print(f"  [2/5] bootstrap: MAP@25={m_boot['map@25']} R@1={m_boot['recall@1']}", flush=True)
    boot_train_rankings = ret_boot.retrieve(train_q, bank, batch_size=args.eval_batch_size)
    free_gpu(ret_boot)

    # 3. Self-mined Round 1
    t0 = time.perf_counter()
    pools_r1 = build_pools(boot_train_rankings, train_gold, top_k=args.pool_size)
    ret_r1 = fresh_ret(trainable=True)
    train_retriever(
        ret_r1,
        train_q,
        [bank.texts_of(p) for p in pools_r1],
        RetrieverTrainConfig(
            epochs=1,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            lr=1e-4,
            temperature=0.01,
            seed=args.seed + 1,
        ),
    )
    m_r1, _ = eval_retriever(ret_r1, test_q, test_gold, bank, args.eval_batch_size)
    m_r1["wall_seconds"] = round(time.perf_counter() - t0, 2)
    out["arms"]["mined_round_1"] = m_r1
    print(f"  [3/5] mined_r1:  MAP@25={m_r1['map@25']} R@1={m_r1['recall@1']}", flush=True)
    r1_train_rankings = ret_r1.retrieve(train_q, bank, batch_size=args.eval_batch_size)
    free_gpu(ret_r1)

    # 4. Self-mined Round 2
    t0 = time.perf_counter()
    pools_r2 = build_pools(r1_train_rankings, train_gold, top_k=args.pool_size)
    out["mining_r1_to_r2_overlap"] = {
        k: round(float(v), 4) for k, v in mining_overlap_stats(pools_r1, pools_r2).items()
    }
    ret_r2 = fresh_ret(trainable=True)
    train_retriever(
        ret_r2,
        train_q,
        [bank.texts_of(p) for p in pools_r2],
        RetrieverTrainConfig(
            epochs=1,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            lr=1e-4,
            temperature=0.01,
            seed=args.seed + 2,
        ),
    )
    m_r2, r2_test_rankings = eval_retriever(ret_r2, test_q, test_gold, bank, args.eval_batch_size)
    m_r2["wall_seconds"] = round(time.perf_counter() - t0, 2)
    out["arms"]["mined_round_2"] = m_r2
    print(
        f"  [4/5] mined_r2:  MAP@25={m_r2['map@25']} R@1={m_r2['recall@1']} "
        f"R@{args.rerank_k}={m_r2[f'recall@{args.rerank_k}']}",
        flush=True,
    )
    r2_train_rankings = ret_r2.retrieve(train_q, bank, batch_size=args.eval_batch_size)
    free_gpu(ret_r2)

    # 5. Stage 2 Generative Listwise Reranker (raw + position-debiased)
    t0 = time.perf_counter()
    rr_rows = build_training_rows(
        train_q,
        [bank.texts_of(r[: args.rerank_k]) for r in r2_train_rankings],
        bank.texts_of(train_gold),
        k=args.rerank_k,
        candidate_noun=spec["candidate_noun"],
        system=spec["rerank_system"],
        seed=args.seed,
    )
    reranker = ListwiseReranker.from_pretrained(
        args.model,
        dtype="bfloat16",
        candidate_noun=spec["candidate_noun"],
        system=spec["rerank_system"],
    )
    reranker.train(
        rr_rows,
        output_dir=os.path.join(args.work_dir, f"{name}_reranker"),
        lora={"r": 16, "alpha": 32},
        max_seq_length=512,
        epochs=1,
        batch_size=args.rerank_batch_size,
        gradient_accumulation_steps=args.rerank_grad_accum,
        lr=1e-4,
        seed=args.seed,
    )
    rr_train_s = time.perf_counter() - t0

    t_eval = time.perf_counter()
    rr_raw = reranker.evaluate(
        test_q,
        r2_test_rankings,
        test_gold,
        bank,
        rerank_k=args.rerank_k,
        ks=(1, 3, 5, 10, 25),
        map_k=25,
        batch_size=args.rerank_eval_batch_size,
        debias=False,
    )
    rr_raw.pop("reranked")
    m_rr = {k: round(float(v), 4) for k, v in rr_raw.items()}
    m_rr["wall_seconds"] = round(rr_train_s + (time.perf_counter() - t_eval), 2)
    out["arms"]["stage2_reranker"] = m_rr

    t_deb = time.perf_counter()
    rr_deb = reranker.evaluate(
        test_q,
        r2_test_rankings,
        test_gold,
        bank,
        rerank_k=args.rerank_k,
        ks=(1, 3, 5, 10, 25),
        map_k=25,
        batch_size=args.rerank_eval_batch_size,
        debias=True,
    )
    rr_deb.pop("reranked")
    m_deb = {k: round(float(v), 4) for k, v in rr_deb.items()}
    m_deb["eval_seconds"] = round(time.perf_counter() - t_deb, 2)
    out["arms"]["stage2_reranker_debiased"] = m_deb
    print(
        f"  [5/5] reranker:  raw MAP@25={m_rr['map@25']} R@1={m_rr['recall@1']} | "
        f"debiased MAP@25={m_deb['map@25']} R@1={m_deb['recall@1']}",
        flush=True,
    )
    free_gpu(reranker)
    return out


def _environment() -> dict:
    pkgs = {}
    for p in ("labelbank", "torch", "transformers", "peft", "trl", "datasets"):
        try:
            pkgs[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pkgs[p] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": pkgs,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--datasets", nargs="+", default=["banking77", "clinc150"])
    ap.add_argument("--train-size", type=int, default=0)
    ap.add_argument("--test-size", type=int, default=0)
    ap.add_argument("--pool-size", type=int, default=10)
    ap.add_argument("--rerank-k", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--rerank-batch-size", type=int, default=8)
    ap.add_argument("--rerank-grad-accum", type=int, default=2)
    ap.add_argument("--rerank-eval-batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--work-dir", default="/content/labelbank_v030_work")
    ap.add_argument("--out", default="results/two-stage-v0.3.0.json")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    os.makedirs(args.work_dir, exist_ok=True)
    git_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
    ).stdout.strip()

    report = {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_sha or None,
        "config": vars(args),
        "environment": _environment(),
        "datasets": {},
    }

    for name in args.datasets:
        report["datasets"][name] = run_dataset_benchmark(name, args)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"LABELBANK_BENCHMARK_COMPLETE: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
