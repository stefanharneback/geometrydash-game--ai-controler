import hashlib
import json
from pathlib import Path
from time import monotonic

import torch

from dashbot.agents.experience import epsilon_for_attempt
from dashbot.agents.learning import (
    BATCH_SIZE, CHECKPOINT_FORMAT, DECISION_MS, FRAME_HEIGHT, FRAME_WIDTH, GAMMA,
    HISTORY_LENGTH, MAX_INTERVAL_MS, N_STEP, REPLAY_CAPACITY, TARGET_UPDATE_STEPS,
    TERMINAL_REWARD, LearningPlayer, Trainer, save_checkpoint,
)
from dashbot.evaluation import run_attempt
from dashbot.game import Game


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


async def train(
    game: Game, directory: Path, *, attempts: int, seconds: float, budget_seconds: float,
    seed: int, evidence_dir: Path | None,
) -> tuple[list[dict], dict]:
    trainer = Trainer(seed)
    initial = directory / "initial.pt"
    final = directory / "trained.pt"
    events = directory / "training.jsonl"
    config = {
        "algorithm": "double_dqn",
        "checkpoint_format": CHECKPOINT_FORMAT,
        "seed": seed,
        "attempt_limit": attempts,
        "seconds_per_attempt": seconds,
        "budget_seconds": budget_seconds,
        "decision_ms": DECISION_MS,
        "max_observation_interval_ms": MAX_INTERVAL_MS,
        "input_size": [FRAME_WIDTH, FRAME_HEIGHT],
        "frames_per_observation": HISTORY_LENGTH,
        "discount_per_decision_interval": GAMMA,
        "n_step": N_STEP,
        "replay_capacity": REPLAY_CAPACITY,
        "batch_size": BATCH_SIZE,
        "target_update_steps": TARGET_UPDATE_STEPS,
        "survival_reward_per_second": 1.0,
        "terminal_rewards": TERMINAL_REWARD,
        "epsilon_schedule": {"initial": 1.0, "final": 0.1, "decay_attempt_fraction": 0.85},
        "torch_version": str(torch.__version__),
    }
    with (directory / "config.json").open("x", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    save_checkpoint(initial, trainer.online)
    results = []
    start = monotonic()
    with events.open("x", encoding="utf-8") as stream:
        for index in range(1, attempts + 1):
            remaining = budget_seconds - (monotonic() - start)
            if remaining <= 0:
                break
            epsilon = epsilon_for_attempt(index, attempts)
            player = LearningPlayer(trainer.online, rng=trainer.rng, epsilon=epsilon)
            evidence = (evidence_dir or directory) / f"attempt-{index}.png"
            result = await run_attempt(game, player, min(seconds, remaining), evidence)
            player.finish(result["outcome"])
            loss = trainer.learn(player.transitions)
            episode = {
                "attempt": index,
                "epsilon": epsilon,
                "decisions": player.decision_count,
                "hold_fraction": player.hold_fraction,
                "mean_chosen_q": player.mean_chosen_q,
                "transitions": len(player.transitions),
                "reward": sum(item.reward for item in player.transitions),
                "mean_loss": loss,
                "optimizer_steps": trainer.steps,
                "tracked_seconds": result["tracked_seconds"],
                "outcome": result["outcome"],
                "elapsed_seconds": round(monotonic() - start, 3),
            }
            stream.write(json.dumps(episode) + "\n")
            stream.flush()
            results.append({**result, "learning": episode})
            if index % 20 == 0:
                save_checkpoint(directory / f"attempt-{index}.pt", trainer.online)
    save_checkpoint(final, trainer.online)
    return results, {
        "config": config,
        "initial_checkpoint": str(initial),
        "initial_checkpoint_sha256": _sha256(initial),
        "trained_checkpoint": str(final),
        "trained_checkpoint_sha256": _sha256(final),
        "training_events": str(events),
        "optimizer_steps": trainer.steps,
        "stop_reason": "attempt_limit" if len(results) == attempts else "training_budget",
        "elapsed_seconds": round(monotonic() - start, 3),
    }
