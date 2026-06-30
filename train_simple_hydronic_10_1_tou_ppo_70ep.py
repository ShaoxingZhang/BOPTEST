from pathlib import Path
import time
import shutil
import pandas as pd

from stable_baselines3.common.callbacks import BaseCallback

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 10-1: PPO staged training, 10 + 10 + 50 episodes
#
# Purpose:
#   Build a PPO counterpart comparable with the SAC staged route:
#       9-3B SAC: 10 episodes, comfort_weight = 5
#       9-3C SAC: +10 episodes, comfort_weight = 10
#       9-3D SAC: +50 episodes, comfort_weight = 10
#
# This PPO experiment follows the same reward setting:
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
# TOU price:
#   Super Peak: 14:00-19:00, 0.12727 $/kWh
#   Peak:       06:00-14:00 and 19:00-22:00, 0.02868 $/kWh
#   Off Peak:   22:00-06:00, 0.01584 $/kWh
#
# PPO action:
#   Same as 9-3:
#       mechanical_cooling_on
#       fan_ratio
#       tzmax_c
#       tprocoo_c
#
# Outputs:
#   - stage model files
#   - checkpoint model files every 10 episodes in stage C
#   - training episode logs
#   - deterministic evaluation details for all candidate PPO models
#   - summary comparison CSV
# ============================================================


SCRIPT_DIR = Path("/home/asus/rl_project")

CHECKPOINT_DIR = SCRIPT_DIR / "checkpoints_10_1_ppo_70ep"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

EVAL_DIR = SCRIPT_DIR / "eval_10_1_ppo_70ep"
EVAL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Settings
# ============================================================
REUSE_EXISTING_9_3A_IF_AVAILABLE = True

EXISTING_9_3A_MODEL = SCRIPT_DIR / "simple_hydronic_9_3A_tou_ppo_only_model.zip"

# PPO rollout settings.
# 1 episode = 2208 RL steps.
# n_steps=552 means 4 PPO rollouts per full 92-day episode.
PPO_N_STEPS = 552
PPO_BATCH_SIZE = 184

# Stage A: from scratch or reuse existing 9-3A
STAGE_A_EPISODES = 10
STAGE_A_COMFORT_WEIGHT = 5.0

# Stage B: continue from Stage A
STAGE_B_EPISODES = 10
STAGE_B_COMFORT_WEIGHT = 10.0

# Stage C: continue from Stage B
STAGE_C_EPISODES = 50
STAGE_C_COMFORT_WEIGHT = 10.0

# Learning rates
LR_STAGE_A = 3e-4
LR_CONTINUE = 1e-4


# ============================================================
# Output model paths
# ============================================================
MODEL_10_1A = SCRIPT_DIR / "simple_hydronic_10_1A_tou_ppo_cw5_10ep_model.zip"
MODEL_10_1B = SCRIPT_DIR / "simple_hydronic_10_1B_tou_ppo_cw10_20ep_model.zip"
MODEL_10_1_FINAL = SCRIPT_DIR / "simple_hydronic_10_1C_tou_ppo_cw10_70ep_final_model.zip"

TRAIN_LOG_10_1A = SCRIPT_DIR / "simple_hydronic_10_1A_tou_ppo_cw5_10ep_train_episodes.csv"
TRAIN_LOG_10_1B = SCRIPT_DIR / "simple_hydronic_10_1B_tou_ppo_cw10_20ep_train_episodes.csv"
TRAIN_LOG_10_1C = SCRIPT_DIR / "simple_hydronic_10_1C_tou_ppo_cw10_70ep_train_episodes.csv"
TRAIN_LOG_ALL = SCRIPT_DIR / "simple_hydronic_10_1_tou_ppo_70ep_all_train_episodes.csv"

OUT_EVAL_SUMMARY = EVAL_DIR / "simple_hydronic_10_1_ppo_70ep_eval_summary.csv"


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
# PPO helpers
# ============================================================
def set_core_for_training(n_episodes, comfort_weight):
    core.N_TRAIN_EPISODES = int(n_episodes)
    core.TOTAL_TRAIN_TIMESTEPS = core.N_TRAIN_EPISODES * core.N_RL_STEPS_PER_EPISODE
    core.COMFORT_WEIGHT = float(comfort_weight)


def set_ppo_learning_rate(model, lr):
    model.learning_rate = lr
    model.lr_schedule = lambda _: lr


def build_new_ppo(env, learning_rate):
    model = core.PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=PPO_N_STEPS,
        batch_size=PPO_BATCH_SIZE,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=core.SEED,
    )
    return model


class EpisodeCheckpointCallback(BaseCallback):
    """
    Save PPO model and stage-C episode log every N episodes.
    """

    def __init__(self, raw_env, save_every_episodes=10, stage_name="10_1C", verbose=1):
        super().__init__(verbose=verbose)
        self.raw_env = raw_env
        self.save_every_episodes = save_every_episodes
        self.stage_name = stage_name
        self.next_save_episode = save_every_episodes

    def _on_step(self) -> bool:
        current_episodes = len(self.raw_env.completed_episodes)

        if current_episodes >= self.next_save_episode:
            ep = self.next_save_episode

            model_path = CHECKPOINT_DIR / f"simple_hydronic_{self.stage_name}_ppo_checkpoint_ep{ep:03d}.zip"
            log_path = CHECKPOINT_DIR / f"simple_hydronic_{self.stage_name}_ppo_checkpoint_ep{ep:03d}_episodes.csv"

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


def add_stage_metadata(ep_df, stage_name, stage_episode_offset, cumulative_episode_offset, comfort_weight):
    if ep_df is None or len(ep_df) == 0:
        return pd.DataFrame()

    out = ep_df.copy()
    out["stage"] = stage_name
    out["stage_episode"] = out["episode"]
    out["comfort_weight"] = comfort_weight

    # Cumulative PPO training episode from the beginning of 10-1.
    out["cumulative_ppo_episode"] = out["stage_episode"] + cumulative_episode_offset

    # SAC-comparable interpretation:
    # 10-1A final = cumulative 10
    # 10-1B final = cumulative 20
    # 10-1C ep010 = cumulative 30
    # 10-1C ep050/final = cumulative 70
    out["note"] = (
        "PPO staged training: reward = -TOU cost - comfort_weight * comfort_violation"
    )

    return out


# ============================================================
# Stage training
# ============================================================
def train_stage_a():
    """
    Stage A:
        PPO, 10 episodes, comfort_weight = 5.
    If existing 9-3A model is available and reuse is enabled,
    copy it as 10-1A model and reuse its episode log if available.
    """
    print("\n====================================================")
    print("10-1A: PPO stage A, comfort_weight=5, 10 episodes")
    print("====================================================")

    set_core_for_training(STAGE_A_EPISODES, STAGE_A_COMFORT_WEIGHT)

    if REUSE_EXISTING_9_3A_IF_AVAILABLE and EXISTING_9_3A_MODEL.exists():
        print("[INFO] Reusing existing 9-3A PPO model as 10-1A:")
        print(EXISTING_9_3A_MODEL)

        shutil.copy(EXISTING_9_3A_MODEL, MODEL_10_1A)

        existing_log = SCRIPT_DIR / "simple_hydronic_9_3A_tou_ppo_only_train_episodes.csv"
        if existing_log.exists():
            ep = pd.read_csv(existing_log)
            ep.to_csv(TRAIN_LOG_10_1A, index=False, encoding="utf-8-sig")
        else:
            ep = pd.DataFrame()

        print("Saved 10-1A model:", MODEL_10_1A)
        print("Saved 10-1A train log:", TRAIN_LOG_10_1A)

        return MODEL_10_1A, ep

    reset_boptest_if_possible("10-1A PPO training")

    env = core.SimpleHydronicTOUEnv(
        algo_name="PPO_10_1A_train",
        training=True,
    )

    model = build_new_ppo(env, learning_rate=LR_STAGE_A)

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=True,
    )

    model.save(MODEL_10_1A)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(TRAIN_LOG_10_1A, index=False, encoding="utf-8-sig")

    print("Saved 10-1A model:", MODEL_10_1A)
    print("Saved 10-1A train log:", TRAIN_LOG_10_1A)

    return MODEL_10_1A, ep


def train_stage_b(stage_a_model_path):
    """
    Stage B:
        continue from stage A,
        10 more episodes,
        comfort_weight = 10.
    """
    print("\n====================================================")
    print("10-1B: PPO stage B, continue 10 episodes, comfort_weight=10")
    print("====================================================")

    set_core_for_training(STAGE_B_EPISODES, STAGE_B_COMFORT_WEIGHT)

    reset_boptest_if_possible("10-1B PPO training")

    env = core.SimpleHydronicTOUEnv(
        algo_name="PPO_10_1B_train",
        training=True,
    )

    model = core.PPO.load(
        stage_a_model_path,
        env=env,
        print_system_info=False,
    )

    set_ppo_learning_rate(model, LR_CONTINUE)

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=False,
    )

    model.save(MODEL_10_1B)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(TRAIN_LOG_10_1B, index=False, encoding="utf-8-sig")

    print("Saved 10-1B model:", MODEL_10_1B)
    print("Saved 10-1B train log:", TRAIN_LOG_10_1B)

    return MODEL_10_1B, ep


def train_stage_c(stage_b_model_path):
    """
    Stage C:
        continue from stage B,
        50 more episodes,
        comfort_weight = 10,
        checkpoint every 10 episodes.
    """
    print("\n====================================================")
    print("10-1C: PPO stage C, continue 50 episodes, comfort_weight=10")
    print("====================================================")

    set_core_for_training(STAGE_C_EPISODES, STAGE_C_COMFORT_WEIGHT)

    reset_boptest_if_possible("10-1C PPO training")

    env = core.SimpleHydronicTOUEnv(
        algo_name="PPO_10_1C_train",
        training=True,
    )

    model = core.PPO.load(
        stage_b_model_path,
        env=env,
        print_system_info=False,
    )

    set_ppo_learning_rate(model, LR_CONTINUE)

    callback = EpisodeCheckpointCallback(
        raw_env=env,
        save_every_episodes=10,
        stage_name="10_1C",
        verbose=1,
    )

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=False,
        callback=callback,
    )

    model.save(MODEL_10_1_FINAL)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(TRAIN_LOG_10_1C, index=False, encoding="utf-8-sig")

    print("Saved 10-1C final model:", MODEL_10_1_FINAL)
    print("Saved 10-1C train log:", TRAIN_LOG_10_1C)

    return MODEL_10_1_FINAL, ep


# ============================================================
# Candidate evaluation
# ============================================================
def get_candidate_models():
    candidates = [
        {
            "name": "PPO_10_1A_cw5_ep010_total010",
            "path": MODEL_10_1A,
            "cumulative_ppo_episode": 10,
            "comfort_weight_stage": 5.0,
        },
        {
            "name": "PPO_10_1B_cw10_ep010_total020",
            "path": MODEL_10_1B,
            "cumulative_ppo_episode": 20,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "PPO_10_1C_ckpt_ep010_total030",
            "path": CHECKPOINT_DIR / "simple_hydronic_10_1C_ppo_checkpoint_ep010.zip",
            "cumulative_ppo_episode": 30,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "PPO_10_1C_ckpt_ep020_total040",
            "path": CHECKPOINT_DIR / "simple_hydronic_10_1C_ppo_checkpoint_ep020.zip",
            "cumulative_ppo_episode": 40,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "PPO_10_1C_ckpt_ep030_total050",
            "path": CHECKPOINT_DIR / "simple_hydronic_10_1C_ppo_checkpoint_ep030.zip",
            "cumulative_ppo_episode": 50,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "PPO_10_1C_ckpt_ep040_total060",
            "path": CHECKPOINT_DIR / "simple_hydronic_10_1C_ppo_checkpoint_ep040.zip",
            "cumulative_ppo_episode": 60,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "PPO_10_1C_ckpt_ep050_total070",
            "path": CHECKPOINT_DIR / "simple_hydronic_10_1C_ppo_checkpoint_ep050.zip",
            "cumulative_ppo_episode": 70,
            "comfort_weight_stage": 10.0,
        },
        {
            "name": "PPO_10_1_final_total070",
            "path": MODEL_10_1_FINAL,
            "cumulative_ppo_episode": 70,
            "comfort_weight_stage": 10.0,
        },
    ]

    return candidates


def evaluate_candidates():
    print("\n====================================================")
    print("Evaluate PPO 10-1 candidate models")
    print("====================================================")

    # Evaluation uses the same comfort boundary and TOU as 9-3.
    # The reward weight is irrelevant for deterministic evaluation,
    # but keep it consistent.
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

        model = core.PPO.load(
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
        summary["cumulative_ppo_episode"] = item["cumulative_ppo_episode"]
        summary["comfort_weight_stage"] = item["comfort_weight_stage"]

        summaries.append(summary)

        pd.DataFrame(summaries).to_csv(
            OUT_EVAL_SUMMARY,
            index=False,
            encoding="utf-8-sig",
        )

    if not summaries:
        raise RuntimeError("No PPO candidate models were evaluated.")

    summary_df = pd.DataFrame(summaries)

    # Put important columns first.
    first_cols = [
        "model_name",
        "cumulative_ppo_episode",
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

    print("\nSaved PPO 10-1 evaluation summary:")
    print(OUT_EVAL_SUMMARY)

    return summary_df


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("10-1 PPO staged training: 10 + 10 + 50 episodes")
    print("TESTCASE:", core.TESTCASE_NAME)
    print("N_DAYS:", core.N_DAYS)
    print("N_RL_STEPS_PER_EPISODE:", core.N_RL_STEPS_PER_EPISODE)
    print("PPO_N_STEPS:", PPO_N_STEPS)
    print("PPO_BATCH_SIZE:", PPO_BATCH_SIZE)
    print("Reward = -TOU cost - comfort_weight * comfort_violation")
    print("====================================================")

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready.")

    # Stage A
    stage_a_model, ep_a = train_stage_a()
    ep_a_meta = add_stage_metadata(
        ep_a,
        stage_name="10-1A_cw5_10ep",
        stage_episode_offset=0,
        cumulative_episode_offset=0,
        comfort_weight=STAGE_A_COMFORT_WEIGHT,
    )

    # Stage B
    stage_b_model, ep_b = train_stage_b(stage_a_model)
    ep_b_meta = add_stage_metadata(
        ep_b,
        stage_name="10-1B_cw10_10ep",
        stage_episode_offset=0,
        cumulative_episode_offset=STAGE_A_EPISODES,
        comfort_weight=STAGE_B_COMFORT_WEIGHT,
    )

    # Stage C
    stage_c_model, ep_c = train_stage_c(stage_b_model)
    ep_c_meta = add_stage_metadata(
        ep_c,
        stage_name="10-1C_cw10_50ep",
        stage_episode_offset=0,
        cumulative_episode_offset=STAGE_A_EPISODES + STAGE_B_EPISODES,
        comfort_weight=STAGE_C_COMFORT_WEIGHT,
    )

    all_ep = pd.concat([ep_a_meta, ep_b_meta, ep_c_meta], ignore_index=True)
    all_ep.to_csv(TRAIN_LOG_ALL, index=False, encoding="utf-8-sig")

    print("\nSaved all training episode log:")
    print(TRAIN_LOG_ALL)

    # Evaluate all stages and checkpoints.
    summary_df = evaluate_candidates()

    print("\n====================================================")
    print("10-1 PPO staged training finished.")
    print("Saved models:")
    print(MODEL_10_1A)
    print(MODEL_10_1B)
    print(MODEL_10_1_FINAL)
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
        "cumulative_ppo_episode",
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

    print("\nPPO 10-1 evaluation summary:")
    print(summary_df[show_cols].sort_values("tou_total_cost").to_string(index=False))

    print("\nLast 10 training episodes:")
    if len(all_ep) > 0:
        print(all_ep.tail(10).to_string(index=False))


if __name__ == "__main__":
    main()