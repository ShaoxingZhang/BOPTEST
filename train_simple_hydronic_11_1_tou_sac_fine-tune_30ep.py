from pathlib import Path
import time
import pandas as pd

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 11-1: SAC fine-tune style from-scratch training, 30 episodes
#
# Purpose:
#   Try a tuned SAC setting against the previous best SAC 9-3D ep010.
#
# Important:
#   This script uses the existing 9-3 core environment:
#       train_simple_hydronic_9_3_tou_ppo_sac.py
#
#   It does NOT import BoptestEnv.
#
# Case:
#   multizone_office_simple_hydronic
#
# Period:
#   Jun 1 - Aug 31, 92 days
#
# Reward:
#   Same structure as 9-3C:
#       reward = - TOU electricity cost
#                - COMFORT_WEIGHT * comfort violation
#
# Main changes:
#   1) From scratch SAC training, 30 episodes
#   2) Comfort weight = 10, same as 9-3C / 9-3D
#   3) Slightly tuned SAC hyperparameters
#   4) Save checkpoints every 10 episodes
# ============================================================


SCRIPT_DIR = Path("/home/asus/rl_project")

CHECKPOINT_DIR = SCRIPT_DIR / "checkpoints_11_1_sac_fine-tune_30ep"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

EVAL_DIR = SCRIPT_DIR / "eval_11_1_sac_fine-tune_30ep"
EVAL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Training settings
# ============================================================
TRAIN_EPISODES = 30
COMFORT_WEIGHT = 10.0

# Tuned SAC hyperparameters
LEARNING_RATE = 1e-4
BUFFER_SIZE = 200000
LEARNING_STARTS = 1000
BATCH_SIZE = 512
GAMMA = 0.995
TAU = 0.005
TRAIN_FREQ = (1, "step")
GRADIENT_STEPS = 1

ENT_COEF = "auto"

MODEL_FINAL = SCRIPT_DIR / "simple_hydronic_11_1_tou_sac_fine-tune_30ep_final_model.zip"
TRAIN_LOG = SCRIPT_DIR / "simple_hydronic_11_1_tou_sac_fine-tune_30ep_train_episodes.csv"
OUT_EVAL_SUMMARY = EVAL_DIR / "simple_hydronic_11_1_tou_sac_fine-tune_30ep_eval_summary.csv"


# ============================================================
# Helpers
# ============================================================
def reset_boptest_if_possible(stage_name):
    print(f"\n[INFO] Reset BOPTEST before {stage_name}")

    try:
        if core.base is not None and hasattr(core.base, "reset_boptest_services"):
            core.base.reset_boptest_services()
            time.sleep(10)
    except Exception as e:
        print("[WARN] reset_boptest_services failed:", e)

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready after reset.")


def set_core_for_training(n_episodes, comfort_weight):
    core.N_TRAIN_EPISODES = int(n_episodes)
    core.TOTAL_TRAIN_TIMESTEPS = core.N_TRAIN_EPISODES * core.N_RL_STEPS_PER_EPISODE
    core.COMFORT_WEIGHT = float(comfort_weight)


class EpisodeCheckpointCallback(BaseCallback):
    def __init__(self, raw_env, save_every_episodes=10, verbose=1):
        super().__init__(verbose=verbose)
        self.raw_env = raw_env
        self.save_every_episodes = save_every_episodes
        self.next_save_episode = save_every_episodes

    def _on_step(self) -> bool:
        current_episodes = len(self.raw_env.completed_episodes)

        if current_episodes >= self.next_save_episode:
            ep = self.next_save_episode

            model_path = CHECKPOINT_DIR / f"simple_hydronic_11_1_sac_fine-tune_checkpoint_ep{ep:03d}.zip"
            log_path = CHECKPOINT_DIR / f"simple_hydronic_11_1_sac_fine-tune_checkpoint_ep{ep:03d}_episodes.csv"

            self.model.save(model_path)

            episode_df = pd.DataFrame(self.raw_env.completed_episodes)
            episode_df.to_csv(log_path, index=False, encoding="utf-8-sig")

            print("\n====================================================")
            print(f"[CHECKPOINT] Saved 11-1 SAC fine-tune at episode {ep}")
            print(model_path)
            print(log_path)
            print("====================================================")

            self.next_save_episode += self.save_every_episodes

        return True


def build_new_sac(env):
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=LEARNING_RATE,
        buffer_size=BUFFER_SIZE,
        learning_starts=LEARNING_STARTS,
        batch_size=BATCH_SIZE,
        tau=TAU,
        gamma=GAMMA,
        train_freq=TRAIN_FREQ,
        gradient_steps=GRADIENT_STEPS,
        ent_coef=ENT_COEF,
        verbose=1,
        seed=core.SEED,
    )

    return model


# ============================================================
# Training
# ============================================================
def train_sac_11_1():
    print("\n====================================================")
    print("11-1 SAC fine-tune style training from scratch")
    print("Episodes:", TRAIN_EPISODES)
    print("Comfort weight:", COMFORT_WEIGHT)
    print("Learning rate:", LEARNING_RATE)
    print("Batch size:", BATCH_SIZE)
    print("Buffer size:", BUFFER_SIZE)
    print("Gamma:", GAMMA)
    print("====================================================")

    set_core_for_training(TRAIN_EPISODES, COMFORT_WEIGHT)

    reset_boptest_if_possible("11-1 SAC fine-tune training")

    env = core.SimpleHydronicTOUEnv(
        algo_name="SAC_11_1_fine_tune_train",
        training=True,
    )

    model = build_new_sac(env)

    callback = EpisodeCheckpointCallback(
        raw_env=env,
        save_every_episodes=10,
        verbose=1,
    )

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=True,
        callback=callback,
    )

    model.save(MODEL_FINAL)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(TRAIN_LOG, index=False, encoding="utf-8-sig")

    print("\nSaved final model:")
    print(MODEL_FINAL)
    print("Saved training log:")
    print(TRAIN_LOG)

    return model, ep


# ============================================================
# Evaluation
# ============================================================
def get_candidate_models():
    return [
        {
            "name": "SAC_11_1_ckpt_ep010_total010",
            "path": CHECKPOINT_DIR / "simple_hydronic_11_1_sac_fine-tune_checkpoint_ep010.zip",
            "episode": 10,
        },
        {
            "name": "SAC_11_1_ckpt_ep020_total020",
            "path": CHECKPOINT_DIR / "simple_hydronic_11_1_sac_fine-tune_checkpoint_ep020.zip",
            "episode": 20,
        },
        {
            "name": "SAC_11_1_ckpt_ep030_total030",
            "path": CHECKPOINT_DIR / "simple_hydronic_11_1_sac_fine-tune_checkpoint_ep030.zip",
            "episode": 30,
        },
        {
            "name": "SAC_11_1_final_total030",
            "path": MODEL_FINAL,
            "episode": 30,
        },
    ]


def evaluate_candidates():
    print("\n====================================================")
    print("Evaluate 11-1 SAC fine-tune candidate models")
    print("====================================================")

    core.COMFORT_WEIGHT = COMFORT_WEIGHT

    summaries = []

    for item in get_candidate_models():
        name = item["name"]
        model_path = item["path"]

        if not model_path.exists():
            print("[SKIP] Missing model:", name)
            print(model_path)
            continue

        print("\n====================================================")
        print("Evaluating:", name)
        print(model_path)
        print("====================================================")

        reset_boptest_if_possible(f"evaluation of {name}")

        model = SAC.load(
            model_path,
            print_system_info=False,
        )

        detail_path = EVAL_DIR / f"{name}_eval_detail.csv"

        detail, summary = core.evaluate_model(
            model,
            name,
            detail_path,
        )

        summary["model_name"] = name
        summary["model_path"] = str(model_path)
        summary["detail_path"] = str(detail_path)
        summary["cumulative_sac_episode"] = item["episode"]
        summary["comfort_weight"] = COMFORT_WEIGHT
        summary["note"] = "11-1 SAC fine-tune from scratch, tuned hyperparameters"

        summaries.append(summary)

        pd.DataFrame(summaries).to_csv(
            OUT_EVAL_SUMMARY,
            index=False,
            encoding="utf-8-sig",
        )

    summary_df = pd.DataFrame(summaries)

    if len(summary_df) == 0:
        raise RuntimeError("No 11-1 SAC models were evaluated.")

    first_cols = [
        "model_name",
        "cumulative_sac_episode",
        "comfort_weight",
        "tou_total_cost",
        "total_energy_kWh",
        "avg_effective_price",
        "off_peak_energy_kWh",
        "peak_energy_kWh",
        "super_peak_energy_kWh",
        "off_peak_cost",
        "peak_cost",
        "super_peak_cost",
        "total_comfort_violation_K2",
        "comfort_violation_hours",
        "occupied_violation_hours",
        "occupied_max_zone_temp_C",
        "unoccupied_violation_hours",
        "unoccupied_max_zone_temp_C",
        "mean_mechanical_cooling_on",
        "mean_fan_ratio",
        "mean_tzmax_c",
        "mean_tprocoo_c",
        "model_path",
        "detail_path",
        "note",
    ]

    existing = [c for c in first_cols if c in summary_df.columns]
    rest = [c for c in summary_df.columns if c not in existing]
    summary_df = summary_df[existing + rest]

    summary_df.to_csv(
        OUT_EVAL_SUMMARY,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nSaved 11-1 SAC evaluation summary:")
    print(OUT_EVAL_SUMMARY)

    return summary_df


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("11-1 SAC fine-tune 30ep")
    print("TESTCASE:", core.TESTCASE_NAME)
    print("N_DAYS:", core.N_DAYS)
    print("N_RL_STEPS_PER_EPISODE:", core.N_RL_STEPS_PER_EPISODE)
    print("TOTAL_TRAIN_TIMESTEPS:", TRAIN_EPISODES * core.N_RL_STEPS_PER_EPISODE)
    print("Reward = -TOU cost - comfort_weight * comfort_violation")
    print("====================================================")

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready.")

    model, train_log = train_sac_11_1()

    summary_df = evaluate_candidates()

    print("\n====================================================")
    print("11-1 SAC fine-tune finished.")
    print("Final model:")
    print(MODEL_FINAL)
    print("Checkpoint directory:")
    print(CHECKPOINT_DIR)
    print("Training log:")
    print(TRAIN_LOG)
    print("Evaluation summary:")
    print(OUT_EVAL_SUMMARY)
    print("Evaluation detail directory:")
    print(EVAL_DIR)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 420)

    show_cols = [
        "model_name",
        "cumulative_sac_episode",
        "tou_total_cost",
        "total_energy_kWh",
        "super_peak_energy_kWh",
        "occupied_violation_hours",
        "occupied_max_zone_temp_C",
        "unoccupied_max_zone_temp_C",
        "mean_mechanical_cooling_on",
        "mean_fan_ratio",
        "mean_tzmax_c",
        "mean_tprocoo_c",
    ]

    show_cols = [c for c in show_cols if c in summary_df.columns]

    print("\n11-1 SAC fine-tune evaluation summary:")
    print(summary_df[show_cols].sort_values("tou_total_cost").to_string(index=False))

    print("\nLast training episodes:")
    if len(train_log) > 0:
        print(train_log.tail(10).to_string(index=False))


if __name__ == "__main__":
    main()