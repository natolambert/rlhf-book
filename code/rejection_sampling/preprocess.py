# Stage 1 (rollouts) + Stage 2 (reward-model scoring) for rejection sampling.
# Can be run standalone or called from train.py on a cache miss.

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import load_dataset
from rich.console import Console
from transformers import GenerationConfig

from .config import Config, load_config
from .scoring import RewardScorer, load_reward_scorer
from .utils import (
    ACEMATH_SYSTEM_PROMPT,
    answers_match,
    cache_key,
    cuda_memory_gb,
    extract_gsm8k_answer,
    format_gsm8k_gold,
    free_memory,
    load_model,
    progress_bar,
    resolve_device,
    rollout_key,
    seed_everything,
)


Prompt = dict  # {"question": str, "gold": str}


def load_gsm8k_prompts(cfg: Config) -> list[Prompt]:
    ds = load_dataset(cfg.data.name, cfg.data.subset, split=cfg.data.train_split)
    if cfg.data.max_train_samples is not None:
        ds = ds.select(range(min(cfg.data.max_train_samples, len(ds))))
    return [{"question": row["question"], "gold": format_gsm8k_gold(row["answer"])} for row in ds]


def _build_generation_chat(question: str, tokenizer) -> str:
    messages = [
        {"role": "system", "content": ACEMATH_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def generate_completions(
    model,
    tokenizer,
    prompts: list[Prompt],
    cfg: Config,
    console: Console,
) -> list[list[str]]:
    """Generate N completions per prompt, returning an (M, N) list-of-lists."""
    model.eval()
    pad_token_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    generation_config = GenerationConfig(
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
        min_p=cfg.min_p,
        do_sample=True,
        max_new_tokens=cfg.max_new_tokens,
        pad_token_id=pad_token_id,
        num_return_sequences=cfg.num_completions_per_prompt,
    )

    all_completions: list[list[str]] = []
    with progress_bar(console) as progress:
        total_batches = (len(prompts) + cfg.rollout_batch_size - 1) // cfg.rollout_batch_size
        task = progress.add_task("Generating rollouts", total=total_batches)

        for start in range(0, len(prompts), cfg.rollout_batch_size):
            batch = prompts[start : start + cfg.rollout_batch_size]
            chat_strings = [_build_generation_chat(p["question"], tokenizer) for p in batch]
            model_inputs = tokenizer(
                chat_strings,
                return_tensors="pt",
                padding=True,
                padding_side="left",
                return_attention_mask=True,
            ).to(model.device)

            with torch.no_grad():
                sequence_ids = model.generate(
                    **model_inputs,
                    generation_config=generation_config,
                )

            prompt_len = model_inputs["input_ids"].shape[1]
            completion_ids = sequence_ids[:, prompt_len:]
            decoded = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)

            # decoded is flat with num_return_sequences per prompt, grouped per prompt.
            n = cfg.num_completions_per_prompt
            for i in range(len(batch)):
                all_completions.append(decoded[i * n : (i + 1) * n])

            progress.update(task, advance=1)

    return all_completions


def score_rollouts(
    scorer: RewardScorer,
    prompts: list[Prompt],
    completions: list[list[str]],
    cfg: Config,
    console: Console,
) -> list[list[float]]:
    """Score every (prompt, completion) pair and return an (M, N) reward matrix."""
    # Pre-tokenize all pairs, then length-sort so each batch has similar
    # sequence lengths and minimal padding waste.
    flat: list[tuple[int, int, list[int]]] = []
    for i, prompt in enumerate(prompts):
        for j, completion in enumerate(completions[i]):
            flat.append((i, j, scorer.encode(prompt["question"], completion)))
    flat.sort(key=lambda item: len(item[2]))

    rewards: list[list[float]] = [[0.0] * len(completions[i]) for i in range(len(prompts))]

    with progress_bar(console) as progress:
        total_batches = (len(flat) + cfg.score_batch_size - 1) // cfg.score_batch_size
        task = progress.add_task("Scoring rollouts", total=total_batches)

        for start in range(0, len(flat), cfg.score_batch_size):
            batch = flat[start : start + cfg.score_batch_size]
            scores = scorer.score([ids for _, _, ids in batch])
            for (prompt_idx, completion_idx, _), score in zip(batch, scores, strict=True):
                rewards[prompt_idx][completion_idx] = score
            progress.update(task, advance=1)

    return rewards


def rollouts_path(cfg: Config) -> Path:
    return Path(cfg.output_dir) / "rollouts" / f"{cache_key(cfg)}.jsonl"


def rollouts_intermediate_path(cfg: Config) -> Path:
    """Pre-scoring cache (rollouts only, no rewards).

    Keyed on the generation settings alone, so scoring the same rollouts with
    a different reward model skips Stage 1.
    """
    return Path(cfg.output_dir) / "rollouts" / f"{rollout_key(cfg)}.rollouts.jsonl"


def _write_rollouts_intermediate(
    path: Path, prompts: list[Prompt], completions: list[list[str]]
) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for prompt, comp_list in zip(prompts, completions, strict=True):
            record = {
                "question": prompt["question"],
                "answer": prompt["gold"],
                "completions": comp_list,
            }
            f.write(json.dumps(record) + "\n")
    os.replace(tmp, path)


def _load_rollouts_intermediate(
    path: Path,
) -> tuple[list[Prompt], list[list[str]]]:
    prompts: list[Prompt] = []
    completions: list[list[str]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            prompts.append({"question": rec["question"], "gold": rec["answer"]})
            completions.append(rec["completions"])
    return prompts, completions


def run(cfg: Config) -> Path:
    """Run Stage 1 + Stage 2 and write the JSONL cache. Skips if cache exists."""
    console = Console()
    seed_everything(cfg.seed)

    cache_path = rollouts_path(cfg)
    if cache_path.exists():
        console.print(f"[dim]Rollout cache hit at {cache_path} — skipping preprocess.[/dim]")
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    intermediate_path = rollouts_intermediate_path(cfg)

    # Stage 1: generation. We persist rollouts to an intermediate file before
    # touching the reward model so a Stage 2 OOM doesn't force regeneration.
    if intermediate_path.exists():
        console.print(f"[dim]Resuming from intermediate cache at {intermediate_path}[/dim]")
        prompts, completions = _load_rollouts_intermediate(intermediate_path)
    else:
        prompts = load_gsm8k_prompts(cfg)
        console.print(f"[dim]Loaded {len(prompts)} GSM8K prompts.[/dim]")

        model_device = resolve_device(cfg.model_device_id, cfg.device)
        console.print(f"[dim]Stage 1: loading policy model ({cfg.model_name})[/dim]")
        policy_model, policy_tokenizer = load_model(
            cfg.model_name, model_device, gradient_checkpointing=False
        )
        console.print(f"[dim]VRAM after policy load: {cuda_memory_gb():.2f} GB[/dim]")

        completions = generate_completions(policy_model, policy_tokenizer, prompts, cfg, console)
        _write_rollouts_intermediate(intermediate_path, prompts, completions)

        # Drop references before free_memory so CUDA buffers actually release.
        del policy_model, policy_tokenizer
        free_memory()
        console.print(f"[dim]VRAM after policy free: {cuda_memory_gb():.2f} GB[/dim]")

    # Stage 2: scoring.
    rm_device = resolve_device(cfg.reward_model_device_id, cfg.device)
    console.print(
        f"[dim]Stage 2: loading reward model ({cfg.reward_model_name}, "
        f"{cfg.reward_model_type})[/dim]"
    )
    scorer = load_reward_scorer(cfg, rm_device)
    console.print(f"[dim]VRAM after reward-model load: {cuda_memory_gb():.2f} GB[/dim]")

    rewards = score_rollouts(scorer, prompts, completions, cfg, console)

    del scorer
    free_memory()

    # Atomic write: .tmp -> rename.
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        for prompt, comp_list, reward_list in zip(prompts, completions, rewards, strict=True):
            record = {
                "question": prompt["question"],
                "answer": prompt["gold"],
                "completions": comp_list,
                "rewards": reward_list,
            }
            f.write(json.dumps(record) + "\n")
    os.replace(tmp_path, cache_path)
    console.print(f"[bold green]Wrote rollout cache:[/bold green] {cache_path}")

    # Log decidable_fraction so the user knows how much signal top_per_prompt
    # actually has on this cache.  A decidable prompt has both correct and
    # incorrect completions; on all-correct or all-wrong rows, selection
    # strategy cannot matter.
    n_decidable = 0
    for prompt, comp_list, reward_list in zip(prompts, completions, rewards, strict=True):
        has_correct = any(answers_match(extract_gsm8k_answer(c), prompt["gold"]) for c in comp_list)
        has_wrong = any(
            not answers_match(extract_gsm8k_answer(c), prompt["gold"]) for c in comp_list
        )
        if has_correct and has_wrong:
            n_decidable += 1
    frac = n_decidable / len(prompts) if prompts else 0.0
    console.print(
        f"[dim]decidable_fraction: {n_decidable}/{len(prompts)} = {frac:.3f} "
        f"(prompts where selection strategy can matter)[/dim]"
    )

    # The rollouts-only file is kept on purpose: it lets another reward model
    # score the same completions without regenerating them.

    return cache_path


def load_cached_records(cfg: Config) -> list[dict]:
    path = rollouts_path(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"Rollout cache not found at {path}; run preprocess.run(cfg) first."
        )
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Generate + score rollouts for rejection sampling."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--device", type=str, choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.device is not None:
        cfg.device = args.device
    run(cfg)


if __name__ == "__main__":
    main_cli()
