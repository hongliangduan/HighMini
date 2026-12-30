
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import time
import random
import numpy as np
import torch
from tqdm import tqdm

from A_maenv import CNpepEnv
from A_mappo import SharedMAPPO

# =========================
# 1. Basic config
# =========================

SEED = 11
DEVICE = "cuda"

# Change these three variables to your real task.
INIT_PEPTIDE = "AAAAAAAA"
PROTEIN_SEQUENCE = "/mnt/lab/css/Dakerpdb/6aya.pdb"
CHAIN_ID = "A"

TOTAL_UPDATES = 1000
ROLLOUT_STEPS = 20

SAVE_INTERVAL = 1000

# Use separate output paths so that CPE checkpoints/logs do not
# overwrite results from the previous model without CPE.
SAVE_DIR = "/home/fuxin/lab/css/Marl_results/shared_mappo_cpe_weights"
LOG_FILE = "/home/fuxin/lab/css/Marl_results/shared_mappo_cpe_training_log.csv"


# =========================
# 2. MAPPO hyperparameters
# =========================

# IMPORTANT:
# OBS_DIM is the raw observation dimension returned by CNpepEnv.
# The environment still returns 320-dimensional PepBERT features.
# A_mappo_with_cyclic_pos_encoding.py appends 3-dimensional CPE
# internally, so the Actor input dimension becomes 320 + 3 = 323.
# The centralized Critic continues to use the raw 320-dimensional
# PepBERT features.
OBS_DIM = 320

ACTION_DIM = 20
HIDDEN_DIM = 256

LR = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
ENTROPY_COEF = 0.1
VALUE_COEF = 0.5
UPDATE_EPOCHS = 4
MAX_GRAD_NORM = 0.5


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_log_header(log_file):
    with open(log_file, "w") as f:
        f.write(
            "update,mean_reward,max_reward,min_reward,actor_loss,critic_loss,"
            "entropy,total_loss,best_reward,best_update,elapsed_sec\n"
        )


def append_log(log_file, row):
    with open(log_file, "a") as f:
        f.write(",".join(map(str, row)) + "\n")


def main():
    set_seed(SEED)

    os.makedirs(SAVE_DIR, exist_ok=True)

    # Initialize a new log file for this CPE training run.
    write_log_header(LOG_FILE)

    env = CNpepEnv(
        pep=INIT_PEPTIDE,
        protein=PROTEIN_SEQUENCE,
        chain_id=CHAIN_ID,
    )

    agent = SharedMAPPO(
        env=env,
        obs_dim=OBS_DIM,
        action_dim=ACTION_DIM,
        hidden_dim=HIDDEN_DIM,
        lr=LR,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_eps=CLIP_EPS,
        entropy_coef=ENTROPY_COEF,
        value_coef=VALUE_COEF,
        update_epochs=UPDATE_EPOCHS,
        max_grad_norm=MAX_GRAD_NORM,
        device=DEVICE,
    )

    # Confirm the expected dimensions before training.
    print("=" * 60)
    print("MAPPO with Circular Positional Encoding (CPE)")
    print("=" * 60)
    print(f"Raw environment observation dimension: {agent.raw_obs_dim}")
    print(f"Cyclic positional encoding dimension: {agent.cyclic_pos_dim}")
    print(f"Actor input dimension: {agent.actor_obs_dim}")
    print(f"Critic input dimension: {agent.raw_obs_dim}")
    print(f"Number of agents: {agent.num_agents}")
    print(f"Device: {agent.device}")
    print(f"Checkpoint directory: {SAVE_DIR}")
    print(f"Training log: {LOG_FILE}")
    print("=" * 60)

    if agent.raw_obs_dim != 320:
        raise ValueError(
            f"Expected raw PepBERT dimension 320, "
            f"but SharedMAPPO received {agent.raw_obs_dim}."
        )

    if agent.actor_obs_dim != 323:
        raise ValueError(
            f"Expected Actor input dimension 323 (320 + 3), "
            f"but got {agent.actor_obs_dim}."
        )

    best_reward = -1e18
    best_update = 0
    start_time = time.time()

    pbar = tqdm(
        range(1, TOTAL_UPDATES + 1),
        desc="MAPPO + CPE Training",
    )

    for update in pbar:
        buffer = agent.collect_rollout(
            rollout_steps=ROLLOUT_STEPS
        )

        info = agent.update(buffer)

        mean_reward = info["mean_reward"]
        max_reward = info["max_reward"]
        min_reward = info["min_reward"]

        # Save the best checkpoint according to maximum rollout reward.
        if max_reward > best_reward:
            best_reward = max_reward
            best_update = update
            agent.save(SAVE_DIR, prefix="best")

        # Periodically save checkpoints.
        if update % SAVE_INTERVAL == 0:
            agent.save(
                SAVE_DIR,
                prefix=f"update_{update}",
            )

        elapsed = time.time() - start_time

        append_log(
            LOG_FILE,
            [
                update,
                f"{mean_reward:.6f}",
                f"{max_reward:.6f}",
                f"{min_reward:.6f}",
                f"{info['actor_loss']:.6f}",
                f"{info['critic_loss']:.6f}",
                f"{info['entropy']:.6f}",
                f"{info['loss']:.6f}",
                f"{best_reward:.6f}",
                best_update,
                f"{elapsed:.2f}",
            ],
        )

        pbar.set_postfix(
            {
                "mean_r": f"{mean_reward:.3f}",
                "max_r": f"{max_reward:.3f}",
                "best": f"{best_reward:.3f}",
                "best_up": best_update,
            }
        )

    # Save the final checkpoint.
    agent.save(SAVE_DIR, prefix="final")

    print("=" * 60)
    print("Training finished.")
    print(f"Best reward: {best_reward:.6f}")
    print(f"Best update: {best_update}")
    print(f"Saved weights: {SAVE_DIR}")
    print(f"Training log: {LOG_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()
