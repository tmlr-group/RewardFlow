"""StepRewardModelWorker: frozen reward model for step-level reward scoring.

Supports two model types (configured via step_rm.model_type):
    - "generative" (default): causal LM that generates text; score extracted
      via regex cascade from the generated suffix.
    - "scalar": sequence classification / regression model that outputs a
      scalar reward directly (e.g. ArmoRM, LlamaModel+regression head).

Decisions implemented:
    D-01: Standalone module, not part of fsdp_workers.py
    D-02: Extends Worker from verl.single_controller.base
    D-03: Both methods decorated with @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    D-04: Single-GPU inference only, no FSDP, no distributed init
    D-05: AutoModelForCausalLM in bfloat16 with flash_attention_2 (generative)
    D-06: torch.inference_mode() wraps generation / forward pass
    D-07: Left-padding, pad_token = eos_token if absent
    D-08: Model weights frozen
    D-09: Greedy decoding (do_sample=False)
    D-10: Suffix-only decoding (out_ids[:, prompt_len:])
    D-22/D-23/D-24: EMA normalizer persists across score_states() calls
    D-25: assert len(scores) == len(texts) at end of score_states()
"""

import logging
import os

from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register

logger = logging.getLogger(__name__)


# Prometheus-style absolute quality rubric (D-11, D-12, D-14, D-15)
_PROMPT_TEMPLATE = (
    "You are a fair evaluator. Given the following agent interaction context, "
    "rate the quality of the agent's most recent action on a scale of 1-5.\n\n"
    "Criteria:\n"
    "- Task progress: Is the agent closer to completing the goal?\n"
    "- Action appropriateness: Is this a sensible, non-repetitive action?\n\n"
    "Grade anchors:\n"
    "1 = clearly harmful, repetitive, or off-task\n"
    "2 = poor progress, questionable action\n"
    "3 = neutral or unclear impact\n"
    "4 = good progress toward the goal\n"
    "5 = excellent step, clearly advancing the task\n\n"
    "Context:\n{context}\n\n"
    "Output only [RESULT] X where X is an integer 1-5. Do not explain."
)


class StepRewardModelWorker(Worker):
    """Frozen reward model worker for step-level reward scoring.

    Supports generative (causal LM) and scalar (sequence classification)
    reward models via the step_rm.model_type config field.

    Usage:
        worker = StepRewardModelWorker(config)
        worker.init_model()
        scores = worker.score_states(["agent action context..."])
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        # No distributed init -- D-04 (single-GPU inference only, no FSDP)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """Load the frozen reward model and tokenizer onto the assigned GPU.

        Branches on step_rm.model_type:
          - "generative": AutoModelForCausalLM (existing path)
          - "scalar":     AutoModelForSequenceClassification with
                          trust_remote_code=True for custom heads

        Also initializes the EMA normalizer that persists across score_states()
        calls within a training run (D-23).
        """
        import torch
        from transformers import AutoTokenizer

        gpu_id = int(os.environ.get("LOCAL_RANK", "0"))
        local_path = self.config.model.path
        self._model_type = self.config.get("model_type", "generative")

        # Tokenizer with left-padding (D-07, WORK-03)
        self.tokenizer = AutoTokenizer.from_pretrained(
            local_path, trust_remote_code=True
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self._model_type == "scalar":
            self._init_scalar_model(local_path, gpu_id, torch)
        else:
            self._init_generative_model(local_path, gpu_id, torch)

        # EMA normalizer -- state persists across score_states() calls (D-22, D-23, D-24)
        from verl.workers.step_reward_model.normalizer import EMANormalizer
        self._normalizer = EMANormalizer(
            alpha=self.config.get("ema_alpha", 0.1),
        )

        self._batch_size = self.config.get("batch_size", 32)
        self._device = f"cuda:{gpu_id}"

        logger.info(
            "StepRewardModelWorker initialized: model=%s, type=%s, gpu=%s",
            local_path,
            self._model_type,
            gpu_id,
        )

    def _init_generative_model(self, local_path, gpu_id, torch):
        from transformers import AutoModelForCausalLM

        self.model = AutoModelForCausalLM.from_pretrained(
            local_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map={"": gpu_id},
        )
        self.model.eval()
        self._max_new_tokens = self.config.get("max_new_tokens", 20)

    def _init_scalar_model(self, local_path, gpu_id, torch):
        from transformers import AutoModelForSequenceClassification

        self.model = AutoModelForSequenceClassification.from_pretrained(
            local_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map={"": gpu_id},
        )
        self.model.eval()
        # Some scalar reward models (e.g. ArmoRM) require the input to be
        # formatted as a chat conversation via apply_chat_template, because
        # their forward() searches for chat-template special tokens in the
        # input_ids (e.g. the Llama-3 assistant-header token pattern).
        # Set step_rm.use_chat_template=True in config to enable this path.
        self._scalar_use_chat_template = bool(getattr(self.config, "use_chat_template", False))

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def score_states(self, texts: list) -> tuple:
        """Score a batch of state context strings.

        For generative models: applies the Prometheus rubric prompt template,
        runs greedy generation, decodes the suffix, parses 1-5 score via
        three-tier regex cascade, then EMA-normalizes.

        For scalar models: tokenizes the raw context, runs a forward pass,
        extracts the scalar output, then EMA-normalizes.

        Args:
            texts: List of raw context strings (decoded conversation history
                   up to and including the current step's agent action).

        Returns:
            Tuple of (normalized_scores, parse_failure_rate) where:
            - normalized_scores: List of normalized float scores, one per input.
              len(output[0]) == len(texts) guaranteed by shape guard (D-25).
            - parse_failure_rate: Float in [0.0, 1.0]. Always 0.0 for scalar
              models (no text parsing involved).
        """
        if not texts:
            return [], 0.0

        if self._model_type == "scalar":
            normalized, parse_failure_rate = self._score_scalar(texts)
        else:
            normalized, parse_failure_rate = self._score_generative(texts)

        # Shape guard (D-25)
        assert len(normalized) == len(texts), (
            f"Shape mismatch: {len(normalized)} scores for {len(texts)} inputs"
        )

        return normalized, parse_failure_rate

    def _score_generative(self, texts: list) -> tuple:
        import torch
        from verl.workers.step_reward_model.parser import parse_scores_batch

        prompted = [_PROMPT_TEMPLATE.format(context=t) for t in texts]

        all_raw_scores = []
        total_failures = 0
        total_texts = 0

        for i in range(0, len(prompted), self._batch_size):
            batch = prompted[i : i + self._batch_size]

            encoded = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            input_ids = encoded["input_ids"].to(self._device)
            attention_mask = encoded["attention_mask"].to(self._device)
            prompt_len = input_ids.shape[1]

            with torch.inference_mode():
                out = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    max_new_tokens=self._max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            suffixes = out[:, prompt_len:]
            decoded = [
                self.tokenizer.decode(s, skip_special_tokens=True)
                for s in suffixes
            ]

            batch_scores, batch_failure_rate = parse_scores_batch(decoded, logger=logger)
            all_raw_scores.extend(batch_scores)
            total_failures += batch_failure_rate * len(batch)
            total_texts += len(batch)

        normalized = self._normalizer.normalize(all_raw_scores)
        parse_failure_rate = total_failures / total_texts if total_texts > 0 else 0.0
        return normalized, parse_failure_rate

    def _score_scalar(self, texts: list) -> tuple:
        """Forward pass for scalar reward models (sequence classification / regression).

        Extracts a scalar reward from the model output. Handles three common
        output shapes:
          - logits of shape [B, 1] or [B] — direct regression output
          - logits of shape [B, N] with N > 1 — takes the first column (reward)

        When self._scalar_use_chat_template is True (set via step_rm.use_chat_template
        in config), each context string is wrapped as a user message and encoded via
        apply_chat_template with add_generation_prompt=True.  This is required for
        models like ArmoRM-Llama3-8B-v0.1 whose forward() searches for Llama-3
        chat-template special tokens (e.g. the assistant-header token pattern
        <|eot_id|><|start_header_id|>assistant<|end_header_id|>) inside input_ids.
        Without this wrapping, plain decoded strings are missing those tokens and
        the model raises ValueError: "Token pattern not found in the list."
        """
        import torch

        all_raw_scores = []

        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]

            if self._scalar_use_chat_template:
                # ArmoRM-style models require input in [user, assistant] conversation
                # format. The model's forward() searches for the assistant-header token
                # pattern (<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n)
                # to locate the gating embedding. The context goes as the assistant
                # content so the pattern appears before it in the sequence.
                # Use tokenize=False + tokenizer() for proper batch padding.
                formatted = [
                    self.tokenizer.apply_chat_template(
                        [
                            {"role": "user", "content": "Evaluate agent action:"},
                            {"role": "assistant", "content": text},
                        ],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                    for text in batch
                ]
                encoded = self.tokenizer(
                    formatted,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    add_special_tokens=False,
                )
                input_ids = encoded["input_ids"].to(self._device)
                attention_mask = encoded["attention_mask"].to(self._device)
            else:
                encoded = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                input_ids = encoded["input_ids"].to(self._device)
                attention_mask = encoded["attention_mask"].to(self._device)

            with torch.inference_mode():
                output = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

            # Extract scalar from logits (shape: [B, num_labels] or [B])
            logits = output.logits
            if logits.dim() == 1:
                scores = logits
            else:
                scores = logits[:, 0]

            all_raw_scores.extend(scores.float().cpu().tolist())

        normalized = self._normalizer.normalize(all_raw_scores)
        return normalized, 0.0
