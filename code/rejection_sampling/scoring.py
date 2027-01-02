# Stage 2 reward scoring with a swappable reward model.
#
# Rejection sampling only needs one number per (prompt, completion). This module
# hides where that number comes from behind `RewardScorer`, so the same pipeline
# can rank rollouts with:
#
#   * "sequence_classification": any Hub checkpoint that loads with
#     AutoModelForSequenceClassification and one output (the default,
#     nvidia/AceMath-7B-RM, or a general preference RM such as
#     Skywork/Skywork-Reward-V2-Qwen3-0.6B).
#   * "rlhf_book_preference": the Bradley-Terry RM trained in Chapter 5 by
#     `reward_models.train_preference_rm` and saved with `save_model: true`.
#
# The two kinds differ in how they read the reward off the sequence, so they
# also differ in padding: Hugging Face sequence-classification heads find the
# last non-pad token themselves (left padding is fine), while the book's
# PreferenceRewardModel reads position `attention_mask.sum() - 1` and so needs
# right padding.

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import Config
from .utils import ACEMATH_SYSTEM_PROMPT, get_attn_implementation


@dataclass
class RewardScorer:
    """Encodes (question, completion) pairs and returns one reward per row."""

    name: str
    padding_side: Literal["left", "right"]
    pad_token_id: int
    device: torch.device
    encode: Callable[[str, str], list[int]]
    forward: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

    def pad_batch(self, sequences: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(ids) for ids in sequences)
        input_ids = torch.full(
            (len(sequences), max_len), self.pad_token_id, dtype=torch.long, device=self.device
        )
        attention_mask = torch.zeros(
            (len(sequences), max_len), dtype=torch.long, device=self.device
        )
        for row, ids in enumerate(sequences):
            ids_t = torch.tensor(ids, dtype=torch.long, device=self.device)
            if self.padding_side == "left":
                input_ids[row, max_len - len(ids) :] = ids_t
                attention_mask[row, max_len - len(ids) :] = 1
            else:
                input_ids[row, : len(ids)] = ids_t
                attention_mask[row, : len(ids)] = 1
        return input_ids, attention_mask

    @torch.no_grad()
    def score(self, sequences: list[list[int]]) -> list[float]:
        input_ids, attention_mask = self.pad_batch(sequences)
        return self.forward(input_ids, attention_mask).float().cpu().tolist()


def scoring_messages(question: str, completion: str, use_system_prompt: bool) -> list[dict]:
    messages = []
    if use_system_prompt:
        messages.append({"role": "system", "content": ACEMATH_SYSTEM_PROMPT})
    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": completion})
    return messages


def _load_sequence_classification(cfg: Config, device: torch.device) -> RewardScorer:
    tokenizer = AutoTokenizer.from_pretrained(cfg.reward_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.reward_model_name,
        num_labels=1,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation=get_attn_implementation(),
    )
    # LlamaForSequenceClassification reads model.config.pad_token_id inside
    # its forward pass — setting it on the tokenizer alone is not enough and
    # it raises "Cannot handle batch sizes > 1 if no padding token is defined".
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model = model.to(device)
    model.eval()

    def encode(question: str, completion: str) -> list[int]:
        chat = scoring_messages(question, completion, cfg.reward_use_system_prompt)
        chat_str = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)
        # Chat template already inserts special tokens; encoding with
        # add_special_tokens=True would double-prepend them.
        return tokenizer.encode(chat_str, add_special_tokens=False)

    def forward(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return model(input_ids=input_ids, attention_mask=attention_mask).logits[:, 0]

    return RewardScorer(
        name=cfg.reward_model_name,
        padding_side="left",
        pad_token_id=tokenizer.pad_token_id,
        device=device,
        encode=encode,
        forward=forward,
    )


def _load_rlhf_book_preference(cfg: Config, device: torch.device) -> RewardScorer:
    # Imported here so the AceMath path does not depend on reward_models/.
    from reward_models.base import load_tokenizer
    from reward_models.train_preference_rm import PreferenceRewardModel, tokenize_messages

    tokenizer = load_tokenizer(cfg.reward_model_name)
    model = PreferenceRewardModel.load(cfg.reward_model_name, device=device)
    model.eval()

    def encode(question: str, completion: str) -> list[int]:
        # Same tokenization as training and eval_rewardbench.
        messages = scoring_messages(question, completion, cfg.reward_use_system_prompt)
        return list(tokenize_messages(tokenizer, messages)["input_ids"])

    def forward(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return model.get_reward(input_ids, attention_mask)

    return RewardScorer(
        name=cfg.reward_model_name,
        padding_side="right",
        pad_token_id=tokenizer.pad_token_id,
        device=device,
        encode=encode,
        forward=forward,
    )


def load_reward_scorer(cfg: Config, device: torch.device) -> RewardScorer:
    if cfg.reward_model_type == "sequence_classification":
        return _load_sequence_classification(cfg, device)
    if cfg.reward_model_type == "rlhf_book_preference":
        return _load_rlhf_book_preference(cfg, device)
    raise ValueError(f"Unknown reward_model_type: {cfg.reward_model_type}")
