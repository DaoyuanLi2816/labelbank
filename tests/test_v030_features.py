"""Tests for labelbank v0.3.0 upgrades (metrics, margin mining, debiasing, CLI, training fixes)."""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest
import torch

import labelbank as lb
from labelbank.metrics import evaluate_rankings, mrr_at_k, ndcg_at_k
from labelbank.mining import margin_filtered_pool, mining_overlap_stats
from labelbank.reranker import ListwiseReranker
from labelbank.run import RunConfig, main, summarize_data
from labelbank.training import RetrieverTrainConfig, train_retriever


def test_mrr_ndcg_and_evaluate_rankings():
    golds = [10, 20, 30]
    ranked = [
        [10, 1, 2],  # rank 1 -> rr=1.0, ndcg=1.0
        [1, 20, 2],  # rank 2 -> rr=0.5, ndcg=1/log2(3)
        [1, 2, 3],  # miss   -> rr=0.0, ndcg=0.0
    ]
    assert mrr_at_k(golds, ranked, k=3) == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert ndcg_at_k(golds, ranked, k=3) == pytest.approx((1.0 + 1.0 / math.log2(3.0)) / 3)
    assert mrr_at_k([], [], k=10) == 0.0
    assert ndcg_at_k([], [], k=10) == 0.0

    summary = evaluate_rankings(golds, ranked, ks=(1, 2, 3), map_k=3, rank_k=3)
    assert summary["recall@1"] == pytest.approx(1 / 3)
    assert summary["recall@2"] == pytest.approx(2 / 3)
    assert summary["mrr@3"] == pytest.approx(0.5)
    assert "map@3" in summary and "ndcg@3" in summary


def test_margin_filtered_pool_and_overlap_stats():
    # Candidate 2 is too close to gold (0.89 > 0.90 - 0.05 = 0.85), so it is treated
    # as a suspected false negative and skipped in favor of candidates 3, 4, 5.
    predicted = [1, 2, 3, 4, 5, 6]
    scores = [0.90, 0.89, 0.72, 0.65, 0.50, 0.40]
    pool = margin_filtered_pool(predicted, scores, gold=1, top_k=4, margin=0.05)
    assert pool == [1, 3, 4, 5]

    # When not enough non-skipped negatives remain, falls back cleanly to maintain top_k.
    small = margin_filtered_pool([1, 2, 3], [0.9, 0.89, 0.88], gold=1, top_k=3, margin=0.05)
    assert small == [1, 2, 3]

    stats = mining_overlap_stats([[1, 2, 3, 4]], [[1, 3, 4, 5]])
    assert stats["mean_jaccard"] == pytest.approx(2 / 4)
    assert stats["mean_replacement_rate"] == pytest.approx(1 / 3)


def test_labelbank_jsonl_and_contains(tmp_path):
    p = tmp_path / "bank.jsonl"
    p.write_text(
        "\n".join(json.dumps({"id": i, "text": f"label {i}"}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    bank = lb.LabelBank.from_jsonl(str(p), id_col="id", text_col="text")
    assert len(bank) == 4
    assert 2 in bank and 99 not in bank
    assert bank.to_dataframe().shape == (4, 2)


def test_cli_dry_run_and_full_stage(tmp_path, capsys):
    train = pd.DataFrame(
        {"query": [f"q{i}" for i in range(10)], "gold_id": [i % 3 for i in range(10)]}
    )
    bank = pd.DataFrame({"id": [0, 1, 2], "text": ["a", "b", "c"]})
    t_path = tmp_path / "train.csv"
    b_path = tmp_path / "bank.csv"
    train.to_csv(t_path, index=False)
    bank.to_csv(b_path, index=False)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"stage: full\ntrain_path: {t_path}\nbank_path: {b_path}\neval_holdout: 0.2\n",
        encoding="utf-8",
    )
    cfg = RunConfig(stage="full", train_path=str(t_path), bank_path=str(b_path), eval_holdout=0.2)
    summary = summarize_data(cfg)
    assert summary["stage"] == "full"
    assert summary["bank_size"] == 3
    assert summary["train_rows"] == 8
    assert summary["eval_rows"] == 2

    main(["--cfg", str(cfg_path), "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    assert out["stage"] == "full" and out["bank_size"] == 3
    assert lb.__version__ == "0.3.0"


def test_reranker_debias_cancels_slot_bias():
    """Verify reverse-order debiasing cancels a pure slot-A logit prior."""

    class FakeTokenizer:
        pad_token = "<pad>"
        eos_token = "<eos>"
        padding_side = "right"

        def encode(self, s, add_special_tokens=False):
            return [ord(s[0]) - ord("A")]

        def __call__(self, texts, return_tensors="pt", padding=True):
            # Encode whether candidate "GOLD" appears in slot A (first) or slot C (last).
            flags = [1 if "\nA. GOLD\n" in t else 0 for t in texts]
            return {"input_ids": torch.tensor([[f] for f in flags], dtype=torch.long)}

    class BiasedFakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        @property
        def device(self):
            return self.dummy.device

        def forward(self, input_ids):
            # Strong slot-0 bias (+2.0 on letter A) plus small content signal (+0.8 for GOLD).
            bs = input_ids.shape[0]
            logits = torch.zeros(bs, 1, 3)
            for i in range(bs):
                logits[i, 0, 0] = 2.0  # slot A bias
                if input_ids[i, 0].item() == 1:  # GOLD is in slot A
                    logits[i, 0, 0] += 0.8
                else:  # GOLD is in slot C (index 2)
                    logits[i, 0, 2] += 0.8
            return type("Out", (), {"logits": logits})()

    reranker = ListwiseReranker(BiasedFakeModel(), FakeTokenizer(), candidate_noun="intent")
    # Place GOLD at index 2 (slot C). Without debiasing, slot A bias wrongly wins.
    cands = ["d1", "d2", "GOLD"]
    raw_order = reranker.rerank("query", cands, debias=False)
    debiased_order = reranker.rerank("query", cands, debias=True)
    assert raw_order[0] == 0  # fooled by slot-A bias
    assert debiased_order[0] == 2  # debiasing recovers GOLD at index 2!


def test_train_retriever_flushes_trailing_partial_accumulation():
    """Ensure 5 examples with batch_size=2, grad_accum=2 executes 2 optimizer steps (not 1)."""

    class TinyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(32, 8)
            self.frozen = torch.nn.Parameter(torch.ones(8), requires_grad=False)

        @property
        def device(self):
            return self.emb.weight.device

        def forward(self, input_ids, attention_mask):
            return type("Out", (), {"last_hidden_state": self.emb(input_ids)})()

    class TinyTok:
        def __call__(
            self, texts, padding=True, truncation=True, return_tensors="pt", max_length=16
        ):
            rows = [[(hash(t) % 30) + 1, 1] for t in texts]
            return {
                "input_ids": torch.tensor(rows, dtype=torch.long),
                "attention_mask": torch.ones((len(rows), 2), dtype=torch.long),
            }

    ret = lb.BiEncoderRetriever(TinyEncoder(), TinyTok())
    queries = [f"q{i}" for i in range(5)]
    pools = [[f"pos{i}", f"neg{i}a", f"neg{i}b"] for i in range(5)]
    losses = train_retriever(
        ret,
        queries,
        pools,
        RetrieverTrainConfig(epochs=1, batch_size=2, gradient_accumulation_steps=2, lr=1e-2),
    )
    # 5 samples / bs 2 = 3 microbatches; grad_accum 2 -> 2 optimizer steps (flush trailing).
    assert len(losses) == 2
