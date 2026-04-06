"""Offline Test-Time Learning engine.

Algorithm (adapted from TLM Algorithm 1 for ASR):
    Phase 1 — Score: Disable LoRA → greedy decode all test data → compute
              per-sample CE with base model → compute sample weights.
    Phase 2 — Train: Enable LoRA → for 1 epoch over all test data, compute
              weighted CE loss on pseudo-labels → update LoRA via Adam.
    Phase 3 — Predict: Enable LoRA → greedy decode final transcriptions.
"""

import os
import json
import math

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.base import ASRModelWrapper
from ..lora.manager import LoRAManager
from ..losses.perplexity import compute_per_sample_ce, compute_ttl_loss
from ..losses.entropy import compute_entropy_loss
from ..losses.consistency import compute_consistency_loss
from ..ttl.sample_selector import SampleSelector
from ..data.noise import augment_audio_batch
from ..config.schema import TTLConfig


class OfflineTTL:
    """Offline TTL: process all test data in three phases."""

    def __init__(
        self,
        model_wrapper: ASRModelWrapper,
        lora_manager: LoRAManager,
        sample_selector: SampleSelector,
        config: TTLConfig,
    ):
        self.model = model_wrapper
        self.lora = lora_manager
        self.selector = sample_selector
        self.config = config

    def run(self, dataset, collate_fn) -> dict:
        """Execute offline TTL and return predictions + metrics.

        Args:
            dataset: torch Dataset yielding dicts with 'audio', 'sample_rate', 'text'
            collate_fn: collation function for DataLoader

        Returns:
            dict with 'predictions', 'references', 'ce_scores', 'selection_stats'
        """
        print("=" * 60)
        print("Phase 1: Scoring all samples with base model")
        print("=" * 60)
        pseudo_labels_all, ce_scores_all = self._score_all(dataset, collate_fn)
        weights_all = self.selector.compute_weights(ce_scores_all)
        stats = self.selector.get_stats(ce_scores_all)
        print(f"  Selected {stats['num_selected']}/{stats['num_total']} samples "
              f"({stats['frac_selected']:.1%}), mean CE: {stats['mean_ce']:.3f}")

        print("=" * 60)
        print("Phase 2: Training LoRA for 1 epoch")
        print("=" * 60)
        self._train(dataset, collate_fn, pseudo_labels_all, weights_all)

        print("=" * 60)
        print("Phase 3: Generating final predictions")
        print("=" * 60)
        predictions = self._predict_all(dataset, collate_fn)

        references = [dataset[i]["text"] for i in range(len(dataset))]

        return {
            "predictions": predictions,
            "references": references,
            "ce_scores": ce_scores_all.cpu().tolist(),
            "selection_stats": stats,
        }

    @torch.no_grad()
    def _score_all(self, dataset, collate_fn):
        """Phase 1: Generate pseudo-labels and compute CE scores with base model."""
        self.lora.disable_lora()

        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
        )

        all_pseudo_labels = []
        all_ce_scores = []

        for batch in tqdm(loader, desc="Scoring"):
            # Greedy decode pseudo-labels
            texts = self.model.transcribe(
                batch,
                max_new_tokens=self.config.max_new_tokens,
                language=self.config.language,
            )
            # Tokenize pseudo-labels
            pseudo_labels = self.model.tokenize_text(texts).to(self.config.device)
            all_pseudo_labels.append(pseudo_labels.cpu())

            # Compute CE with base model
            logits = self.model.compute_decoder_logits(batch, pseudo_labels)
            ce = compute_per_sample_ce(logits, pseudo_labels, self.model.pad_token_id)
            all_ce_scores.append(ce.cpu())

        # Pad pseudo-labels to same length across batches
        max_len = max(pl.shape[1] for pl in all_pseudo_labels)
        padded = []
        for pl in all_pseudo_labels:
            if pl.shape[1] < max_len:
                pad = torch.full(
                    (pl.shape[0], max_len - pl.shape[1]),
                    self.model.pad_token_id,
                    dtype=pl.dtype,
                )
                pl = torch.cat([pl, pad], dim=1)
            padded.append(pl)

        pseudo_labels_all = torch.cat(padded, dim=0)
        ce_scores_all = torch.cat(all_ce_scores, dim=0)

        return pseudo_labels_all, ce_scores_all

    def _train(self, dataset, collate_fn, pseudo_labels_all, weights_all):
        """Phase 2: Train LoRA parameters on pseudo-labels."""
        self.lora.enable_lora()

        trainable_params = self.lora.get_trainable_params()
        optimizer = Adam(trainable_params, lr=self.config.lr)

        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
        )
        total_steps = math.ceil(len(dataset) / self.config.batch_size) * self.config.num_epochs

        if self.config.scheduler == "cosine":
            warmup_steps = int(total_steps * self.config.warmup_ratio)
            def lr_lambda(step):
                if step < warmup_steps:
                    return step / max(warmup_steps, 1)
                progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
                return 0.5 * (1 + math.cos(math.pi * progress))
            scheduler = LambdaLR(optimizer, lr_lambda)
        else:
            scheduler = LambdaLR(optimizer, lambda step: 1.0)

        sample_idx = 0
        for epoch in range(self.config.num_epochs):
            epoch_loss = 0.0
            num_batches = 0
            sample_idx = 0

            for batch in tqdm(loader, desc=f"Training epoch {epoch + 1}"):
                bs = min(self.config.batch_size, len(dataset) - sample_idx)
                pseudo_labels = pseudo_labels_all[sample_idx : sample_idx + bs].to(self.config.device)
                weights = weights_all[sample_idx : sample_idx + bs].to(self.config.device)
                sample_idx += bs

                # Skip batch if no samples selected
                if weights.sum() == 0:
                    scheduler.step()
                    num_batches += 1
                    continue

                logits = self.model.compute_decoder_logits(batch, pseudo_labels)

                if self.config.loss_type == "perplexity":
                    loss = compute_ttl_loss(logits, pseudo_labels, weights, self.model.pad_token_id)
                elif self.config.loss_type == "entropy":
                    loss = compute_entropy_loss(logits, pseudo_labels, self.model.pad_token_id)
                elif self.config.loss_type == "consistency":
                    augmented_batch = augment_audio_batch(batch, noise_type="gaussian", snr=15.0)
                    logits_aug = self.model.compute_decoder_logits(augmented_batch, pseudo_labels)
                    loss = compute_consistency_loss(logits, logits_aug, pseudo_labels, self.model.pad_token_id)
                elif self.config.loss_type == "combined":
                    loss_ppl = compute_ttl_loss(logits, pseudo_labels, weights, self.model.pad_token_id)
                    loss_ent = compute_entropy_loss(logits, pseudo_labels, self.model.pad_token_id)
                    loss = loss_ppl + 0.1 * loss_ent
                else:
                    raise ValueError(f"Unknown loss_type: {self.config.loss_type}")

                loss.backward()

                if self.config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)

                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

                epoch_loss += loss.item()
                num_batches += 1

                if num_batches % self.config.log_interval == 0:
                    avg = epoch_loss / num_batches
                    print(f"  Step {num_batches}, avg loss: {avg:.4f}, lr: {scheduler.get_last_lr()[0]:.2e}")

            print(f"  Epoch {epoch + 1} done, avg loss: {epoch_loss / max(num_batches, 1):.4f}")

    @torch.no_grad()
    def _predict_all(self, dataset, collate_fn) -> list[str]:
        """Phase 3: Generate predictions with adapted model."""
        self.lora.enable_lora()

        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
        )

        all_predictions = []
        for batch in tqdm(loader, desc="Predicting"):
            texts = self.model.transcribe(
                batch,
                max_new_tokens=self.config.max_new_tokens,
                language=self.config.language,
            )
            all_predictions.extend(texts)

        return all_predictions
