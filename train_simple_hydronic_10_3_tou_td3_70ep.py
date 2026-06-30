from pathlib import Path
import time
import shutil
import pandas as pd

from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 10-3: TD3 staged training, 10 + 10 + 50 episodes
#
# Purpose:
#   Build a TD3 counterpart comparable with the SAC/PPO staged routes:
#
#   SAC route:
#       9-3B: 10 episodes, comfort_weight = 5
#       9-3C: +10 episodes, comfort_weight = 10
#       9-3D: +50 episodes, comfort_weight = 10
#
#   PPO route:
#       10-1A: 10 episodes, comfort_weight = 5
#       10-1B: +10 episodes, comfort_weight = 10
#       10-1C: +50 episodes, comfort_weight = 10
#
#   TD3 route:
#       10-3A: 10 episodes, comfort_weight = 5
#       10-3B: +10 episodes, comfort_weight = 10
#       10-3C: +50 episodes, comfort_weight = 10
#
# Reward:
#   reward = - TOU electricity cost
#            - COMFORT_WEIGHT * comfort_violation
#
# Reward still has only TWO terms:
#   1) strong TOU electricity cost
#   2) comfort violation penalty
#
# Case:
#   multizone_office_simple_hydronic
#
# Period:
#   Jun 1 - Aug 31, 92 days
#
# Action:
#   Same 4 high-level supervisory actions as 9-3:
#       mechanical_cooling_on
#       fan_ratio
#       tzmax_c
#       tprocoo_c
#
# Outputs:
#   - stage model files
#   - stage training logs
#   - checkpoint models every 10 episodes in stage C
#   - deterministic evaluation details for all candidate TD3 models
#   - evaluation summary CSV
# ============================================================


SCRIPT_DIR = Path("/home/asus/rl_project")

CHECKPOINT_DIR = SCRIPT_DIR / "checkpoints_10_3_td3_70ep"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

EVAL_DIR = SCRIPT_DIR / "eval_10_3_td3_70ep"
EVAL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Training settings
# ============================================================
STAGE_A_EPISODES = 10
STAGE_A_COMFORT_WEIGHT = 5.0

STAGE_B_EPISODES = 10
STAGE_B_COMFORT_WEIGHT = 10.0

STAGE_C_EPISODES = 50
STAGE_C_COMFORT_WEIGHT = 10.0

LR_STAGE_A = 3e-4
LR_CONTINUE = 1e-4

# TD3 action noise.
# Action space is normalized [-1, 1].
# 0.10 is moderate exploration; if unstable, try 0.05.
ACTION_NOISE_SIGMA_STAGE_A = 0.10
ACTION_NOISE_SIGMA_CONTINUE = 0.05

# TD3 replay buffer and batch settings.
BUFFER_SIZE = 150000
LEARNING_STARTS = 1000
BATCH_SIZE = 256

# TD3 update settings.
TRAIN_FREQ = (1, "step")
GRADIENT_STEPS = 1
GAMMA = 0.995
TAU = 0.005

# TD3 policy delay and target smoothing.
POLICY_DELAY = 2
TARGET_POLICY_NOISE = 0.2
TARGET_NOISE_CLIP = 0.5


# ============================================================
# Output model paths
# ============================================================
MODEL_10_3A = SCRIPT_DIR / "simple_hydronic_10_3A_tou_td3_cw5_10ep_model.zip"
MODEL_10_3B = SCRIPT_DIR / "simple_hydronic_10_3B_tou_td3_cw10_20ep_model.zip"
MODEL_10_3_FINAL = SCRIPT_DIR / "simple_hydronic_10_3C_tou_td3_cw10_70ep_final_model.zip"

TRAIN_LOG_10_3A = SCRIPT_DIR / "simple_hydronic_10_3A_tou_td3_cw5_10ep_train_episodes.csv"
TRAIN_LOG_10_3B = SCRIPT_DIR / "simple_hydronic_10_3B_tou_td3_cw10_20ep_train_episodes.csv"
TRAIN_LOG_10_3C = SCRIPT_DIR / "simple_hydronic_10_3C_tou_td3_cw10_70ep_train_episodes.csv"
TRAIN_LOG_ALL = SCRIPT_DIR / "simple_hydronic_10_3_tou_td3_70ep_all_train_episodes.csv"

OUT_EVAL_SUMMARY = EVAL_DIR / "simple_hydronic_10_3_td3_70ep_eval_summary.csv"


# ============================================================
# BOPTEST reset helper
# ============================================================
def reset_boptest_if_possible(stage_name):
    print(f"\n[INFO] Reset BOPTEST before {stage_name} if helper is available.")

    try:
        if core.base is not None and hasattr(core.base, "reset_boptest_services"):
            core.base.reset_boptest_services()
            time.sleep(10)
    except Exception as e:
        print("[WARN] reset_boptest_services failed:", e)

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready after reset.")


# ============================================================
# Core setting helpers
# ============================================================
def set_core_for_training(n_episodes, comfort_weight):
    core.N_TRAIN_EPISODES = int(n_episodes)
    core.TOTAL_TRAIN_TIMESTEPS = core.N_TRAIN_EPISODES * core.N_RL_STEPS_PER_EPISODE
    core.COMFORT_WEIGHT = float(comfort_weight)


def set_td3_learning_rate(model, lr):
    model.learning_rate = lr
    model.lr_schedule = lambda _: lr


def make_action_noise(sigma):
    n_actions = 4
    return NormalActionNoise(
        mean=[0.0] * n_actions,
        sigma=[float(sigma)] * n_actions,
    )


def build_new_td3(env, learning_rate, action_noise_sigma):
    action_noise = make_action_noise(action_noise_sigma)

    model = TD3(
        "MlpPolicy",
        env,

        learning_rate=learning_rate,
        buffer_size=BUFFER_SIZE,
        learning_starts=LEARNING_STARTS,
        batch_size=BATCH_SIZE,
        tau=TAU,
        gamma=GAMMA,

        train_freq=TRAIN_FREQ,
        gradient_steps=GRADIENT_STEPS,

        action_noise=action_noise,

        policy_delay=POLICY_DELAY,
        target_policy_noise=TARGET_POLICY_NOISE,
        target_noise_clip=TARGET_NOISE_CLIP,

        verbose=1,
        seed=core.SEED,
    )

    return model


# ============================================================
# Checkpoint callback
# ============================================================
class EpisodeCheckpointCallback(BaseCallback):
    """
    Save TD3 model and stage-C episode log every N episodes.
    """

    def __init__(self, raw_env, save_every_episodes=10, stage_name="10_3C", verbose=1):
        super().__init__(verbose=verbose)
        self.raw_env = raw_env
        self.save_every_episodes = save_every_episodes
        self.stage_name = stage_name
        self.next_save_episode = save_every_episodes

    def _on_step(self) -> bool:
        current_episodes = len(self.raw_env.completed_episodes)

        if current_episodes >= self.next_save_episode:
            ep = self.next_save_episode

            model_path = CHECKPOINT_DIR / f"simple_hydronic_{self.stage_name}_td3_checkpoint_ep{ep:03d}.zip"
            log_path = CHECKPOINT_DIR / f"simple_hydronic_{self.stage_name}_td3_checkpoint_ep{ep:03d}_episodes.csv"

            self.model.save(model_path)

            episode_df = pd.DataFrame(self.raw_env.completed_episodes)
            episode_df.to_csv(log_path, index=False, encoding="utf-8-sig")

            print("\n====================================================")
            print(f"[CHECKPOINT] Saved {self.stage_name} at stage episode {ep}")
            print(model_path)
            print(log_path)
            print("====================================================")

            self.next_save_episode += self.save_every_episodes

        return True


def add_stage_metadata(ep_df, stage_name, cumulative_episode_offset, comfort_weight):
    if ep_df is None or len(ep_df) == 0:
        return pd.DataFrame()

    out = ep_df.copy()
    out["stage"] = stage_name
    out["stage_episode"] = out["episode"]
    out["comfort_weight"] = comfort_weight
    out["cumulative_td3_episode"] = out["stage_episode"] + cumulative_episode_offset
    out["note"] = (
        "TD3 staged training: reward = -TOU cost - comfort_weight * comfort_violation"
    )

    return out


# ============================================================
# Stage training
# ============================================================
def train_stage_a():
    """
    10-3A:
        TD3 from scratch,
        10 episodes,
        comfort_weight = 5.
    """
    print("\n====================================================")
    print("10-3A: TD3 stage A, comfort_weight=5, 10 episodes")
    print("====================================================")

    set_core_for_training(STAGE_A_EPISODES, STAGE_A_COMFORT_WEIGHT)

    reset_boptest_if_possible("10-3A TD3 training")

    env = core.SimpleHydronicTOUEnv(
        algo_name="TD3_10_3A_train",
        training=True,
    )

    model = build_new_td3(
        env=env,
        learning_rate=LR_STAGE_A,
        action_noise_sigma=ACTION_NOISE_SIGMA_STAGE_A,
    )

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=True,
    )

    model.save(MODEL_10_3A)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(TRAIN_LOG_10_3A, index=False, encoding="utf-8-sig")

    print("Saved 10-3A model:", MODEL_10_3A)
    print("Saved 10-3A train log:", TRAIN_LOG_10_3A)

    return MODEL_10_3A, ep


def train_stage_b(stage_a_model_path):
    """
    10-3B:
        Continue from 10-3A,
        10 more episodes,
        comfort_weight = 10.
    """
    print("\n====================================================")
    print("10-3B: TD3 stage B, continue 10 episodes, comfort_weight=10")
    print("====================================================")

    set_core_for_training(STAGE_B_EPISODES, STAGE_B_COMFORT_WEIGHT)

    reset_boptest_if_possible("10-3B TD3 training")

    env = core.SimpleHydronicTOUEnv(
        algo_name="TD3_10_3B_train",
        training=True,
    )

    model = TD3.load(
        stage_a_model_path,
        env=env,
        print_system_info=False,
    )

    set_td3_learning_rate(model, LR_CONTINUE)

    # Use lower exploration noise during fine-tuning.
    model.action_noise = make_action_noise(ACTION_NOISE_SIGMA_CONTINUE)

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=False,
    )

    model.save(MODEL_10_3B)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(TRAIN_LOG_10_3B, index=False, encoding="utf-8-sig")

    print("Saved 10-3B model:", MODEL_10_3B)
    print("Saved 10-3B train log:", TRAIN_LOG_10_3B)

    return MODEL_10_3B, ep


def train_stage_c(stage_b_model_path):
    """
    10-3C:
        Continue from 10-3B,
        50 more episodes,
        comfort_weight = 10,
        checkpoint every 10 episodes.
    """
    print("\n====================================================")
    print("10-3C: TD3 stage C, continue 50 episodes, comfort_weight=10")
    print("====================================================")

    set_core_for_training(STAGE_C_EPISODES, STAGE_C_COMFORT_WEIGHT)

    reset_boptest_if_possible("10-3C TD3 training")

    env = core.SimpleHydronicTOUEnv(
        algo_name="TD3_10_3C_train",
        training=True,
    )

    model = TD3.load(
        stage_b_model_path,
        env=env,
        print_system_info=False,
    )

    set_td3_learning_rate(model, LR_CONTINUE)
    model.action_noise = make_action_noise(ACTION_NOISE_SIGMA_CONTINUE)

    callback = EpisodeCheckpointCallback(
        raw_env=env,
        save_every_episodes=10,
        stage_name="10_3C",
        verbose=1,
    )

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=False,
        callback=callback,
    )

    model.save(MODEL_10_3_FINAL)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(TRAIN_LOG_10_3C, index=False, encoding="utf-8-sig")

    print("Saved 10-3C final model:", MODEL_10_3_FINAL)
    print("Saved 10-3C train log:", TRAIN_LOG_10_3C)

    return MODEL_10_3_FINAL, ep


# ============================================================
# Candidate evaluation
# ============================================================
def get_candidate_models():
    candidates = [
        {
            "name": "TD3_10_3A_cw5_ep010_total010",
            "path": MODEL_10_3A,
            "cumulative_td3_episode": 10,
            "comfort_weight_stage": 5.0,
        },
        {
            "name": "TD3_10_3B_cw10_ep010_total020",
            "path": MODEL_10_3B,
            "cumulative_td3_episode": 20,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "TD3_10_3C_ckpt_ep010_total030",
            "path": CHECKPOINT_DIR / "simple_hydronic_10_3C_td3_checkpoint_ep010.zip",
            "cumulative_td3_episode": 30,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "TD3_10_3C_ckpt_ep020_total040",
            "path": CHECKPOINT_DIR / "simple_hydronic_10_3C_td3_checkpoint_ep020.zip",
            "cumulative_td3_episode": 40,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "TD3_10_3C_ckpt_ep030_total050",
            "path": CHECKPOINT_DIR / "simple_hydronic_10_3C_td3_checkpoint_ep030.zip",
            "cumulative_td3_episode": 50,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "TD3_10_3C_ckpt_ep040_total060",
            "path": CHECKPOINT_DIR / "simple_hydronic_10_3C_td3_checkpoint_ep040.zip",
            "cumulative_td3_episode": 60,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "TD3_10_3C_ckpt_ep050_total070",
            "path": CHECKPOINT_DIR / "simple_hydronic_10_3C_td3_checkpoint_ep050.zip",
            "cumulative_td3_episode": 70,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "TD3_10_3_final_total070",
            "path": MODEL_10_3_FINAL,
            "cumulative_td3_episode": 70,
            "comfort_weight_stage": 10.0,
        },
    ]

    return candidates


def evaluate_candidates():
    print("\n====================================================")
    print("Evaluate TD3 10-3 candidate models")
    print("====================================================")

    core.COMFORT_WEIGHT = 10.0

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

        model = TD3.load(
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
        summary["cumulative_td3_episode"] = item["cumulative_td3_episode"]
        summary["comfort_weight_stage"] = item["comfort_weight_stage"]

        summaries.append(summary)

        pd.DataFrame(summaries).to_csv(
            OUT_EVAL_SUMMARY,
            index=False,
            encoding="utf-8-sig",
        )

    if not summaries:
        raise RuntimeError("No TD3 candidate models were evaluated.")

    summary_df = pd.DataFrame(summaries)

    first_cols = [
        "model_name",
        "cumulative_td3_episode",
        "comfort_weight_stage",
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
    ]

    existing = [c for c in first_cols if c in summary_df.columns]
    rest = [c for c in summary_df.columns if c not in existing]
    summary_df = summary_df[existing + rest]

    summary_df.to_csv(OUT_EVAL_SUMMARY, index=False, encoding="utf-8-sig")

    print("\nSaved TD3 10-3 evaluation summary:")
    print(OUT_EVAL_SUMMARY)

    return summary_df


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("10-3 TD3 staged training: 10 + 10 + 50 episodes")
    print("TESTCASE:", core.TESTCASE_NAME)
    print("N_DAYS:", core.N_DAYS)
    print("N_RL_STEPS_PER_EPISODE:", core.N_RL_STEPS_PER_EPISODE)
    print("Reward = -TOU cost - comfort_weight * comfort_violation")
    print("TD3 noise stage A:", ACTION_NOISE_SIGMA_STAGE_A)
    print("TD3 noise continue:", ACTION_NOISE_SIGMA_CONTINUE)
    print("====================================================")

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready.")

    # Stage A
    stage_a_model, ep_a = train_stage_a()
    ep_a_meta = add_stage_metadata(
        ep_a,
        stage_name="10-3A_cw5_10ep",
        cumulative_episode_offset=0,
        comfort_weight=STAGE_A_COMFORT_WEIGHT,
    )

    # Stage B
    stage_b_model, ep_b = train_stage_b(stage_a_model)
    ep_b_meta = add_stage_metadata(
        ep_b,
        stage_name="10-3B_cw10_10ep",
        cumulative_episode_offset=STAGE_A_EPISODES,
        comfort_weight=STAGE_B_COMFORT_WEIGHT,
    )

    # Stage C
    stage_c_model, ep_c = train_stage_c(stage_b_model)
    ep_c_meta = add_stage_metadata(
        ep_c,
        stage_name="10-3C_cw10_50ep",
        cumulative_episode_offset=STAGE_A_EPISODES + STAGE_B_EPISODES,
        comfort_weight=STAGE_C_COMFORT_WEIGHT,
    )

    all_ep = pd.concat([ep_a_meta, ep_b_meta, ep_c_meta], ignore_index=True)
    all_ep.to_csv(TRAIN_LOG_ALL, index=False, encoding="utf-8-sig")

    print("\nSaved all TD3 training episode log:")
    print(TRAIN_LOG_ALL)

    # Evaluate all stages and checkpoints.
    summary_df = evaluate_candidates()

    print("\n====================================================")
    print("10-3 TD3 staged training finished.")
    print("Saved models:")
    print(MODEL_10_3A)
    print(MODEL_10_3B)
    print(MODEL_10_3_FINAL)
    print("Checkpoint directory:")
    print(CHECKPOINT_DIR)
    print("Evaluation summary:")
    print(OUT_EVAL_SUMMARY)
    print("Evaluation detail directory:")
    print(EVAL_DIR)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 420)

    show_cols = [
        "model_name",
        "cumulative_td3_episode",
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

    print("\nTD3 10-3 evaluation summary:")
    print(summary_df[show_cols].sort_values("tou_total_cost").to_string(index=False))

    print("\nLast 10 training episodes:")
    if len(all_ep) > 0:
        print(all_ep.tail(10).to_string(index=False))


if __name__ == "__main__":
    main()