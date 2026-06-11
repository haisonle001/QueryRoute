#!/usr/bin/env python3
import argparse
import math
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AdamW,
    get_scheduler,
)


class PairwiseRankNetLoss(nn.Module):
    """Standard RankNet loss on logit differences."""
    def __init__(self):
        super().__init__()

    def forward(self, logits_a, logits_b, scores_a, scores_b):
        # label = 1 if a should rank above b, else 0
        labels = (scores_a > scores_b).float()
        pred_diff = logits_a - logits_b
        return F.binary_cross_entropy_with_logits(pred_diff, labels)


class PairwiseMRRDataset(Dataset):
    """
    Build pairwise training examples from MRR-style data:
    columns: query_id, query, document, mrr_score

    Each item is a pair (doc_a, doc_b) for the same query,
    with their MRR scores used to define the target ordering.
    """
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int = 512,
        max_pairs: int = 100000,
        min_diff: float = 0.0,
        seed: int = 42,
        prompt_template: str = "Query: {query}\n\nDocument: {document}\n\nRelevance:",
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.prompt_template = prompt_template
        self.rng = np.random.default_rng(seed)

        # Keep only needed columns
        required = ["query_id", "query", "document", "mrr_score"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in data: {missing}")

        self.rows = df.reset_index(drop=True)

        # Build all raw pairs within each query_id
        groups = self.rows.groupby("query_id").indices
        raw_pairs: List[Tuple[int, int]] = []
        mrr = self.rows["mrr_score"].to_numpy(dtype=float)

        for qid, idxs in groups.items():
            idxs = list(idxs)
            if len(idxs) < 2:
                continue
            # all combinations i<j
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    ia, ib = idxs[i], idxs[j]
                    diff = abs(mrr[ia] - mrr[ib])
                    if diff < min_diff:
                        continue
                    raw_pairs.append((ia, ib))

        if not raw_pairs:
            raise ValueError("No valid pairs generated. Try lowering min_diff.")

        # Optionally subsample
        if max_pairs is not None and len(raw_pairs) > max_pairs:
            selected_idx = self.rng.choice(len(raw_pairs), size=max_pairs, replace=False)
            raw_pairs = [raw_pairs[i] for i in selected_idx]

        self.pairs = raw_pairs
        print(f"✅ Built {len(self.pairs)} training pairs from {len(self.rows)} rows")

    def __len__(self):
        return len(self.pairs)

    def _encode(self, query: str, document: str):
        enc = self.tokenizer(
            text=str(query),
            text_pair=str(document),
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)

    def __getitem__(self, idx):
        i, j = self.pairs[idx]
        row_a = self.rows.iloc[i]
        row_b = self.rows.iloc[j]

        # Randomly flip to balance positive / negative
        if np.random.rand() < 0.5:
            row_a, row_b = row_b, row_a

        input_ids_a, attn_a = self._encode(row_a["query"], row_a["document"])
        input_ids_b, attn_b = self._encode(row_b["query"], row_b["document"])

        score_a = float(row_a["mrr_score"])
        score_b = float(row_b["mrr_score"])

        return {
            "input_ids_a": input_ids_a,
            "attention_mask_a": attn_a,
            "input_ids_b": input_ids_b,
            "attention_mask_b": attn_b,
            "score_a": torch.tensor(score_a, dtype=torch.float),
            "score_b": torch.tensor(score_b, dtype=torch.float),
        }


def collate_fn(batch):
    # Stack fields into tensors
    input_ids_a = torch.stack([b["input_ids_a"] for b in batch])
    attn_a = torch.stack([b["attention_mask_a"] for b in batch])
    input_ids_b = torch.stack([b["input_ids_b"] for b in batch])
    attn_b = torch.stack([b["attention_mask_b"] for b in batch])
    score_a = torch.stack([b["score_a"] for b in batch])
    score_b = torch.stack([b["score_b"] for b in batch])

    return {
        "input_ids_a": input_ids_a,
        "attention_mask_a": attn_a,
        "input_ids_b": input_ids_b,
        "attention_mask_b": attn_b,
        "score_a": score_a,
        "score_b": score_b,
    }


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    if args.data_path.endswith(".json"):
        # Same JSON structure you used before: {query_id: [(query, doc, mrr), ...], ...}
        import json
        rows = []
        with open(args.data_path, "r") as f:
            mrr_dict = json.load(f)
        for qid, items in mrr_dict.items():
            for query, doc, mrr in items:
                rows.append(
                    {
                        "query_id": qid,
                        "query": query,
                        "document": doc,
                        "mrr_score": mrr,
                    }
                )
        df = pd.DataFrame(rows)
    else:
        df = pd.read_csv(args.data_path)

    # Train/val split
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    split_idx = int(len(df) * 0.9)
    df_train = df.iloc[:split_idx].reset_index(drop=True)
    df_val = df.iloc[split_idx:].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=1,
    ).to(device)

    train_ds = PairwiseMRRDataset(
        df_train,
        tokenizer=tokenizer,
        max_length=args.max_length,
        max_pairs=args.max_pairs,
        min_diff=args.min_diff,
        seed=args.seed,
        prompt_template=args.prompt_template,
    )
    val_ds = PairwiseMRRDataset(
        df_val,
        tokenizer=tokenizer,
        max_length=args.max_length,
        max_pairs=min(args.max_pairs, args.val_max_pairs),
        min_diff=0.0,
        seed=args.seed + 1,
        prompt_template=args.prompt_template,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    num_training_steps = args.epochs * len(train_loader)
    lr_scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=int(args.warmup_ratio * num_training_steps),
        num_training_steps=num_training_steps,
    )

    loss_fn = PairwiseRankNetLoss()

    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(train_loader):
            input_ids_a = batch["input_ids_a"].to(device)
            attn_a = batch["attention_mask_a"].to(device)
            input_ids_b = batch["input_ids_b"].to(device)
            attn_b = batch["attention_mask_b"].to(device)
            score_a = batch["score_a"].to(device)
            score_b = batch["score_b"].to(device)

            # Forward both docs through the same cross-encoder
            logits_a = model(input_ids=input_ids_a, attention_mask=attn_a).logits.view(-1)
            logits_b = model(input_ids=input_ids_b, attention_mask=attn_b).logits.view(-1)

            loss = loss_fn(logits_a, logits_b, score_a, score_b)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            lr_scheduler.step()

            running_loss += loss.item()
            global_step += 1

            if (step + 1) % 50 == 0:
                avg_loss = running_loss / (step + 1)
                print(f"Epoch {epoch+1}/{args.epochs} | Step {step+1}/{len(train_loader)} | Loss: {avg_loss:.4f}")

        # Simple validation: pairwise accuracy
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids_a = batch["input_ids_a"].to(device)
                attn_a = batch["attention_mask_a"].to(device)
                input_ids_b = batch["input_ids_b"].to(device)
                attn_b = batch["attention_mask_b"].to(device)
                score_a = batch["score_a"].to(device)
                score_b = batch["score_b"].to(device)

                logits_a = model(input_ids=input_ids_a, attention_mask=attn_a).logits.view(-1)
                logits_b = model(input_ids=input_ids_b, attention_mask=attn_b).logits.view(-1)

                pred_diff = logits_a - logits_b
                true_diff = score_a - score_b

                correct += (torch.sign(pred_diff) == torch.sign(true_diff)).sum().item()
                total += true_diff.numel()

        acc = correct / max(1, total)
        print(f"Epoch {epoch+1}: validation pairwise accuracy = {acc:.4f}")

    # Save model and tokenizer
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"✅ Saved cross-encoder to {args.output_dir}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", type=str, required=True, help="CSV or JSON with query_id, query, document, mrr_score")
    # MiniLM-style cross-encoder by default; override with any HF seq-classification checkpoint
    p.add_argument("--model_name", type=str, default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    p.add_argument("--output_dir", type=str, default="./cross_encoder_runs")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_pairs", type=int, default=50000)
    p.add_argument("--val_max_pairs", type=int, default=20000)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--min_diff", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--prompt_template",
        type=str,
        default="Query: {query}\n\nDocument: {document}\n\nRelevance:",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)