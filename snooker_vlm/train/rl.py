"""GRPO/GSPO training entry point: verl's PPO trainer plus a frozen snooker recipe.

Usage (see scripts/train_rl.sh):
    SNOOKER_RL_CONFIG=configs/rl/expert_motion_count_20261110_04.yaml \
    python -m snooker_vlm.train.rl [extra hydra overrides]

The recipe YAML is merged over verl's ``ppo_trainer`` defaults. Each recipe in
configs/rl was exported from the resolved configuration of the archived run.
Ray is always started as a private local instance and shut down on exit.
"""
import os

import hydra
import ray
from omegaconf import OmegaConf
from verl.trainer.main_ppo import main as canonical_main


def merge_recipe(config):
    recipe = os.environ.get("SNOOKER_RL_CONFIG")
    if not recipe:
        raise ValueError("Set SNOOKER_RL_CONFIG to one of configs/rl/*.yaml")
    OmegaConf.set_struct(config, False)
    return OmegaConf.merge(config, OmegaConf.load(recipe))


@hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config):
    config = merge_recipe(config)
    if config.ray_kwargs.ray_init.get("address") != "local":
        raise ValueError("Snooker entrypoint requires an isolated local Ray instance")
    try:
        canonical_main.__wrapped__(config)
    finally:
        if ray.is_initialized():
            ray.shutdown()


if __name__ == "__main__":
    main()
