"""Online Test-Time Learning engine.

Algorithm (adapted from TLM online for ASR):
    Data arrives in streaming batches of size B.
    For each batch:
        1. Predict: Greedy decode with current model (LoRA enabled).
        2. Score: Disable LoRA → compute CE on predictions using base model.
        3. Train: If any samples selected, enable LoRA → compute weighted CE
                  loss → update LoRA parameters.
    LoRA updates accumulate across batches (no reset).
"""

import math

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.base import ASRModelWrapper
from ..lora.manager import LoRAManager
from ..losses.perplexity import compute_per_sample_ce, compute_ttl_loss
from ..losses.entropy import compute_entropy_loss
from ..ttl.sample_selector import SampleSelector
from ..config.schema import TTLConfig


class OnlineTTL:
    """Online TTL: predict-then-train per streaming batch."""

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

        # Persistent optimizer across batches
        trainable_params = self.lora.get_trainable_params()
        self.optimizer = Adam(trainable_params, lr=self.config.lr)
        # Constant LR for online (no warmup)
        self.scheduler = LambdaLR(self.optimizer, lambda step: 1.0)

    def run(self, dataset, collate_fn) -> dict:
        """Execute online TTL and return predictions.

        Args:
            dataset: torch Dataset yielding dicts with 'audio', 'sample_rate', 'text'
            collate_fn: collation function for DataLoader

        Returns:
            dict with 'predictions', 'references', 'per_batch_stats'
        """
        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
        )

        all_predictions = []
        all_stats = []
        total_trained = 0

        for batch_idx, batch in enumerate(tqdm(loader, desc="Online TTL")):
            predictions, stats = self._process_batch(batch)
            all_predictions.extend(predictions)
            all_stats.append(stats)

            if stats["trained"]:
                total_trained += 1

            if (batch_idx + 1) % self.config.log_interval == 0:
                print(f"  Batch {batch_idx + 1}: loss={stats.get('loss', 0):.4f}, "
                      f"selected={stats['num_selected']}/{stats['num_total']}")

        references = [dataset[i]["text"] for i in range(len(dataset))]
        print(f"Online TTL done. Trained on {total_trained}/{len(loader)} batches.")

        return {
            "predictions": all_predictions,
            "references": references,
            "per_batch_stats": all_stats,
        }

    def _process_batch(self, batch: dict) -> tuple[list[str], dict]:
        """Process a single streaming batch.

        Returns:
            predictions: list of transcribed strings
            stats: dict with batch statistics
        """
        # Step 1: Predict with current adapted model
        self.lora.enable_lora()
        with torch.no_grad():
            predictions = self.model.transcribe(
                batch,
                max_new_tokens=self.config.max_new_tokens,
                language=self.config.language,
            )

        # Tokenize predictions as pseudo-labels
        pseudo_labels = self.model.tokenize_text(predictions).to(self.config.device)

        # Step 2: Score with base model
        self.lora.disable_lora()
        with torch.no_grad():
            base_logits = self.model.compute_decoder_logits(batch, pseudo_labels)
            ce_scores = compute_per_sample_ce(base_logits, pseudo_labels, self.model.pad_token_id)

        weights = self.selector.compute_weights(ce_scores)
        sel_stats = self.selector.get_stats(ce_scores)

        stats = {
            "num_selected": sel_stats["num_selected"],
            "num_total": sel_stats["num_total"],
            "mean_ce": sel_stats["mean_ce"],
            "trained": False,
            "loss": 0.0,
        }

        # Step 3: Train if any samples selected
        if weights.sum() > 0:
            self.lora.enable_lora()
            logits = self.model.compute_decoder_logits(batch, pseudo_labels)

            if self.config.loss_type == "perplexity":
                loss = compute_ttl_loss(logits, pseudo_labels, weights, self.model.pad_token_id)
            elif self.config.loss_type == "entropy":
                loss = compute_entropy_loss(logits, pseudo_labels, self.model.pad_token_id)
            else:
                loss = compute_ttl_loss(logits, pseudo_labels, weights, self.model.pad_token_id)

            loss.backward()

            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.lora.get_trainable_params(), self.config.max_grad_norm
                )

            self.optimizer.step()
            self.optimizer.zero_grad()
            self.scheduler.step()

            stats["trained"] = True
            stats["loss"] = loss.item()

        return predictions, stats
