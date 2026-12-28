"""Generative listwise reranker over the retriever's top-k candidates.

Candidates are inlined into the prompt as lettered options (A, B, ...); the
model is fine-tuned (completion-only) to emit the gold letter, with the gold
position shuffled at training time so no position prior is learned. At
inference, the next-token logits over the option letters re-order the
candidates. Requires the ``[rerank]`` extra.

The library path uses plain ``transformers`` + ``trl``; the original
competition run used Unsloth for speed — preserved verbatim under
``competition/``.
"""

from __future__ import annotations

import random
import string
from collections.abc import Sequence
from typing import Optional

from .data import LabelBank
from .formatting import RERANK_SYSTEM_PROMPT, build_rerank_text, render_chatml
from .metrics import evaluate_rankings
from .mining import ensure_gold_in_top_k

__all__ = ["build_training_rows", "ListwiseReranker"]


def build_training_rows(
    query_texts: Sequence[str],
    ranked_candidate_texts: Sequence[Sequence[str]],
    gold_texts: Sequence[str],
    k: int = 5,
    candidate_noun: str = "misconception",
    system: str = RERANK_SYSTEM_PROMPT,
    seed: int = 42,
) -> list:
    """Build ChatML training strings from retriever rankings.

    For each query: take the top-k candidate texts, force the gold in if the
    retriever missed it, shuffle, and render the ChatML example split at the
    assistant tag, so the SFT loss (``completion_only_loss``) is computed
    only over the gold letter.

    Returns:
        List of dicts with ``prompt`` (everything through
        ``<|im_start|>assistant\n``), ``completion`` (the gold letter +
        closing tag), ``letter`` (gold letter) and ``gold_index``.
    """
    rng = random.Random(seed)
    rows = []
    for query, ranked, gold in zip(query_texts, ranked_candidate_texts, gold_texts):
        candidates, gold_idx = ensure_gold_in_top_k(list(ranked), gold, k=k, rng=rng)
        letter = string.ascii_uppercase[gold_idx]
        user_text = build_rerank_text(query, candidates, candidate_noun=candidate_noun)
        full = render_chatml(user_text, answer_letter=letter, system=system)
        prompt = render_chatml(user_text, answer_letter="", system=system)
        rows.append(
            {
                "prompt": prompt,
                "completion": full[len(prompt) :],
                "letter": letter,
                "gold_index": gold_idx,
            }
        )
    return rows


class ListwiseReranker:
    """Score retriever candidates with a generative model's letter logits."""

    def __init__(
        self,
        model,
        tokenizer,
        candidate_noun: str = "misconception",
        system: str = RERANK_SYSTEM_PROMPT,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.candidate_noun = candidate_noun
        self.system = system

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        load_in_4bit: bool = False,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        **kwargs,
    ) -> ListwiseReranker:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from ._compat import model_dtype_kwargs

        torch_dtype = getattr(torch, dtype)
        quantization_config = None
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
            )

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            trust_remote_code=True,
            quantization_config=quantization_config,
            **model_dtype_kwargs(torch_dtype),
        )
        return cls(model, tokenizer, **kwargs)

    def save_pretrained(self, save_dir: str) -> None:
        """Save the reranker model/adapter and tokenizer."""
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)

    def _letter_token_ids(self, n: int) -> list:
        ids = []
        for letter in string.ascii_uppercase[:n]:
            toks = self.tokenizer.encode(letter, add_special_tokens=False)
            ids.append(toks[0])
        return ids

    def _score_prompts_batch(
        self,
        prompts: Sequence[str],
        n_candidates: int,
        batch_size: int = 8,
    ) -> list[list[float]]:
        """Score a batch of rerank prompts, returning softmax probabilities over A..N."""
        import torch

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        prev_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "left"
        letter_ids = self._letter_token_ids(n_candidates)
        all_probs: list[list[float]] = []

        self.model.eval()
        try:
            with torch.no_grad():
                for start in range(0, len(prompts), batch_size):
                    chunk = list(prompts[start : start + batch_size])
                    encoded = self.tokenizer(chunk, return_tensors="pt", padding=True)
                    inputs = {
                        k: v.to(self.model.device) if hasattr(v, "to") else v
                        for k, v in encoded.items()
                    }
                    logits = self.model(**inputs).logits[:, -1, :]
                    letter_logits = logits[:, letter_ids].float()
                    probs = torch.softmax(letter_logits, dim=-1).cpu().tolist()
                    all_probs.extend(probs)
        finally:
            self.tokenizer.padding_side = prev_side
        return all_probs

    def rerank_scores_batch(
        self,
        query_texts: Sequence[str],
        candidate_texts_list: Sequence[Sequence[str]],
        *,
        batch_size: int = 8,
        debias: bool = False,
    ) -> list[list[float]]:
        """Score each query's candidates; with ``debias=True``, average forward and
        reversed candidate orders to cancel residual LLM slot/position bias."""
        if not query_texts:
            return []
        k = len(candidate_texts_list[0])
        fwd_prompts = [
            render_chatml(
                build_rerank_text(q, cands, candidate_noun=self.candidate_noun),
                answer_letter="",
                system=self.system,
            )
            for q, cands in zip(query_texts, candidate_texts_list)
        ]
        fwd_probs = self._score_prompts_batch(fwd_prompts, k, batch_size=batch_size)
        if not debias or k <= 1:
            return fwd_probs

        rev_prompts = [
            render_chatml(
                build_rerank_text(q, list(reversed(cands)), candidate_noun=self.candidate_noun),
                answer_letter="",
                system=self.system,
            )
            for q, cands in zip(query_texts, candidate_texts_list)
        ]
        rev_probs = self._score_prompts_batch(rev_prompts, k, batch_size=batch_size)
        blended = []
        for fp, rp in zip(fwd_probs, rev_probs):
            rp_aligned = list(reversed(rp))
            blended.append([(a + b) * 0.5 for a, b in zip(fp, rp_aligned)])
        return blended

    def rerank_scores(
        self,
        query_text: str,
        candidate_texts: Sequence[str],
        *,
        debias: bool = False,
    ) -> list[float]:
        """Return candidate probabilities aligned to *candidate_texts*."""
        return self.rerank_scores_batch(
            [query_text], [candidate_texts], batch_size=1, debias=debias
        )[0]

    def rerank_batch(
        self,
        query_texts: Sequence[str],
        candidate_texts_list: Sequence[Sequence[str]],
        *,
        batch_size: int = 8,
        debias: bool = False,
    ) -> list[list[int]]:
        """Return reordered candidate indices for a batch of queries."""
        probs_list = self.rerank_scores_batch(
            query_texts, candidate_texts_list, batch_size=batch_size, debias=debias
        )
        return [
            sorted(range(len(probs)), key=lambda i: probs[i], reverse=True) for probs in probs_list
        ]

    def rerank(
        self,
        query_text: str,
        candidate_texts: Sequence[str],
        *,
        debias: bool = False,
    ) -> list[int]:
        """Return candidate indices reordered by the model's letter logits."""
        return self.rerank_batch([query_text], [candidate_texts], batch_size=1, debias=debias)[0]

    def evaluate(
        self,
        queries: Sequence[str],
        ranked_ids: Sequence[Sequence],
        gold_ids: Sequence,
        bank: LabelBank,
        *,
        rerank_k: int = 5,
        ks: Sequence[int] = (1, 3, 5, 10, 25),
        map_k: int = 25,
        batch_size: int = 8,
        debias: bool = False,
    ) -> dict:
        """Rerank the top-*rerank_k* retriever candidates and evaluate the spliced full rankings."""
        top_id_lists = [list(r)[:rerank_k] for r in ranked_ids]
        cand_texts = [bank.texts_of(ids) for ids in top_id_lists]
        orders = self.rerank_batch(queries, cand_texts, batch_size=batch_size, debias=debias)
        reranked_full = []
        for full_ids, top_ids, order in zip(ranked_ids, top_id_lists, orders):
            reordered_top = [top_ids[i] for i in order]
            reranked_full.append(reordered_top + list(full_ids)[rerank_k:])

        metrics = evaluate_rankings(gold_ids, reranked_full, ks=ks, map_k=map_k)
        metrics["reranked"] = reranked_full
        return metrics

    def train(
        self,
        rows: Sequence[dict],
        output_dir: str,
        lora: Optional[dict] = None,
        max_seq_length: int = 1024,
        epochs: int = 1,
        batch_size: int = 2,
        gradient_accumulation_steps: int = 4,
        lr: float = 1e-4,
        seed: int = 42,
    ):
        """Completion-only SFT on rows from :func:`build_training_rows`.

        Uses a ``prompt``/``completion`` dataset with ``completion_only_loss``
        instead of ``DataCollatorForCompletionOnlyLM`` + a response-template
        string match: current trl releases removed that collator, and the
        dataset-shape-driven path also sidesteps any brittleness from the
        tokenizer re-merging the ``<|im_start|>assistant\\n`` marker.
        """
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from trl import SFTConfig, SFTTrainer

        if lora is not None:
            lora_config = LoraConfig(
                r=lora.get("r", 16),
                lora_alpha=lora.get("alpha", 32),
                lora_dropout=lora.get("dropout", 0.0),
                bias=lora.get("bias", "none"),
                task_type="CAUSAL_LM",
                target_modules=lora.get(
                    "target_modules",
                    ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                ),
            )
            self.model = get_peft_model(self.model, lora_config)

        dataset = Dataset.from_list(
            [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows]
        )

        trainer = SFTTrainer(
            model=self.model,
            processing_class=self.tokenizer,
            train_dataset=dataset,
            args=SFTConfig(
                output_dir=output_dir,
                max_length=max_seq_length,
                completion_only_loss=True,
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                learning_rate=lr,
                lr_scheduler_type="linear",
                weight_decay=0.01,
                logging_steps=5,
                seed=seed,
                report_to="none",
            ),
        )
        trainer.train()
        return trainer
