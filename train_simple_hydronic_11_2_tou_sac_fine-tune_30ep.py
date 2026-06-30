from pathlib import Path
import time
import pandas as pd

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 11-2: SAC staged fine-tune, total 30 episodes
#
# Stage A:
#   episode 1-10
#   follow 9-3B idea:
#       comfort_weight = 5
#       learning_rate = 3e-4
#       batch_size = 256
#
# Stage B:
#   episode 11-30
#   follow 11-1 fine-tune idea:
#       comfort_weight = 10
#       learning_rate = 1e-4
#       batch_size = 512
#
# Reward:
#   reward = - TOU electricity cost
#            - COMFORT_WEIGHT * comfort violation
#
# Case:
#   multizone_office_simple_hydronic
# ============================================================


SCRIPT_DIR = Path("/home/asus/rl_project")

CHECKPOINT_DIR = SCRIPT_DIR / "checkpoints_11_2_sac_fine-tune_30ep"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

EVAL_DIR = SCRIPT_DIR / "eval_11_2_sac_fine-tune_30ep"
EVAL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Episode settings
# ============================================================
STAGE_A_EPISODES = 10
STAGE_B_EPISODES = 20
TOTAL_EPISODES = STAGE_A_EPISODES + STAGE_B_EPISODES

STAGE_A_COMFORT_WEIGHT = 5.0
STAGE_B_COMFORT_WEIGHT = 10.0


# ============================================================
# SAC hyperparameters
# ============================================================
BUFFER_SIZE = 200000
LEARNING_STARTS = 1000

# Stage A, similar to 9-3B
LR_STAGE_A = 3e-4
BATCH_SIZE_STAGE_A = 256

# Stage B, similar to 11-1 fine-tune
LR_STAGE_B = 1e-4
BATCH_SIZE_STAGE_B = 512

GAMMA = 0.995
TAU = 0.005
TRAIN_FREQ = (1, "step")
GRADIENT_STEPS = 1
ENT_COEF = "auto"


# ============================================================
# Output paths
# ============================================================
MODEL_STAGE_A = SCRIPT_DIR / "simple_hydronic_11_2_tou_sac_fine-tune_stageA_ep010_model.zip"
MODEL_FINAL = SCRIPT_DIR / "simple_hydronic_11_2_tou_sac_fine-tune_30ep_final_model.zip"

TRAIN_LOG_STAGE_A = SCRIPT_DIR / "simple_hydronic_11_2_tou_sac_fine-tune_stageA_ep010_train_episodes.csv"
TRAIN_LOG_STAGE_B = SCRIPT_DIR / "simple_hydronic_11_2_tou_sac_fine-tune_stageB_ep020_train_episodes.csv"
TRAIN_LOG_ALL = SCRIPT_DIR / "simple_hydronic_11_2_tou_sac_fine-tune_30ep_all_train_episodes.csv"

OUT_EVAL_SUMMARY = EVAL_DIR / "simple_hydronic_11_2_tou_sac_fine-tune_30ep_eval_summary.csv"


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


def set_sac_learning_rate(model, lr):
    model.learning_rate = lr
    model.lr_schedule = lambda _: lr


def set_sac_batch_size(model, batch_size):
    model.batch_size = int(batch_size)


def build_new_sac(env):
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=LR_STAGE_A,
        buffer_size=BUFFER_SIZE,
        learning_starts=LEARNING_STARTS,
        batch_size=BATCH_SIZE_STAGE_A,
        tau=TAU,
        gamma=GAMMA,
        train_freq=TRAIN_FREQ,
        gradient_steps=GRADIENT_STEPS,
        ent_coef=ENT_COEF,
        verbose=1,
        seed=core.SEED,
    )
    return model


class StageBCheckpointCallback(BaseCallback):
    """
    Save checkpoints during Stage B.
    Stage B has 20 episodes:
      stageB ep010 = cumulative ep020
      stageB ep020 = cumulative ep030
    """

    def __init__(self, raw_env, save_every_episodes=10, verbose=1):
        super().__init__(verbose=verbose)
        self.raw_env = raw_env
        self.save_every_episodes = save_every_episodes
        self.next_save_episode = save_every_episodes

    def _on_step(self) -> bool:
        current_stage_b_episodes = len(self.raw_env.completed_episodes)

        if current_stage_b_episodes >= self.next_save_episode:
            stage_b_ep = self.next_save_episode
            cumulative_ep = STAGE_A_EPISODES + stage_b_ep

            model_path = CHECKPOINT_DIR / f"simple_hydronic_11_2_sac_fine-tune_checkpoint_ep{cumulative_ep:03d}.zip"
            log_path = CHECKPOINT_DIR / f"simple_hydronic_11_2_sac_fine-tune_checkpoint_ep{cumulative_ep:03d}_episodes.csv"

            self.model.save(model_path)

            episode_df = pd.DataFrame(self.raw_env.completed_episodes)
            episode_df.to_csv(log_path, index=False, encoding="utf-8-sig")

            print("\n====================================================")
            print(f"[CHECKPOINT] Saved 11-2 SAC at cumulative episode {cumulative_ep}")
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
    out["cumulative_sac_episode"] = out["stage_episode"] + cumulative_episode_offset
    out["note"] = "11-2 SAC: 1-10 uses 9-3B setting; 11-30 uses 11-1 fine-tune setting"
    return out


# ============================================================
# Stage A: 1-10, 9-3B style
# ============================================================
def train_stage_a():
    print("\n====================================================")
    print("11-2 Stage A: episode 1-10, 9-3B style")
    print("comfort_weight =", STAGE_A_COMFORT_WEIGHT)
    print("learning_rate =", LR_STAGE_A)
    print("batch_size =", BATCH_SIZE_STAGE_A)
    print("====================================================")

    set_core_for_training(STAGE_A_EPISODES, STAGE_A_COMFORT_WEIGHT)

    reset_boptest_if_possible("11-2 Stage A SAC training")

    env = core.SimpleHydronicTOUEnv(
        algo_name="SAC_11_2_stageA_train",
        training=True,
    )

    model = build_new_sac(env)

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=True,
    )

    model.save(MODEL_STAGE_A)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(TRAIN_LOG_STAGE_A, index=False, encoding="utf-8-sig")

    print("Saved Stage A model:", MODEL_STAGE_A)
    print("Saved Stage A log:", TRAIN_LOG_STAGE_A)

    return model, ep


# ============================================================
# Stage B: 11-30, 11-1 fine-tune style
# ============================================================
def train_stage_b(model):
    print("\n====================================================")
    print("11-2 Stage B: episode 11-30, 11-1 fine-tune style")
    print("comfort_weight =", STAGE_B_COMFORT_WEIGHT)
    print("learning_rate =", LR_STAGE_B)
    print("batch_size =", BATCH_SIZE_STAGE_B)
    print("====================================================")

    set_core_for_training(STAGE_B_EPISODES, STAGE_B_COMFORT_WEIGHT)

    reset_boptest_if_possible("11-2 Stage B SAC fine-tune training")

    env = core.SimpleHydronicTOUEnv(
        algo_name="SAC_11_2_stageB_fine_tune_train",
        training=True,
    )

    model.set_env(env)

    set_sac_learning_rate(model, LR_STAGE_B)
    set_sac_batch_size(model, BATCH_SIZE_STAGE_B)

    callback = StageBCheckpointCallback(
        raw_env=env,
        save_every_episodes=10,
        verbose=1,
    )

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=False,
        callback=callback,
    )

    model.save(MODEL_FINAL)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(TRAIN_LOG_STAGE_B, index=False, encoding="utf-8-sig")

    print("Saved final model:", MODEL_FINAL)
    print("Saved Stage B log:", TRAIN_LOG_STAGE_B)

    return model, ep


# ============================================================
# Evaluation
# ============================================================
def get_candidate_models():
    return [
        {
            "name": "SAC_11_2_stageA_ep010_total010",
            "path": MODEL_STAGE_A,
            "episode": 10,
            "comfort_weight": STAGE_A_COMFORT_WEIGHT,
        },
        {
            "name": "SAC_11_2_ckpt_ep020_total020",
            "path": CHECKPOINT_DIR / "simple_hydronic_11_2_sac_fine-tune_checkpoint_ep020.zip",
            "episode": 20,
            "comfort_weight": STAGE_B_COMFORT_WEIGHT,
        },
        {
            "name": "SAC_11_2_ckpt_ep030_total030",
            "path": CHECKPOINT_DIR / "simple_hydronic_11_2_sac_fine-tune_checkpoint_ep030.zip",
            "episode": 30,
            "comfort_weight": STAGE_B_COMFORT_WEIGHT,
        },
        {
            "name": "SAC_11_2_final_total030",
            "path": MODEL_FINAL,
            "episode": 30,
            "comfort_weight": STAGE_B_COMFORT_WEIGHT,
        },
    ]


def evaluate_candidates():
    print("\n====================================================")
    print("Evaluate 11-2 SAC candidates")
    print("====================================================")

    core.COMFORT_WEIGHT = STAGE_B_COMFORT_WEIGHT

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
        summary["comfort_weight"] = item["comfort_weight"]
        summary["note"] = "11-2 staged SAC: first 10 episodes use 9-3B style, next 20 use 11-1 fine-tune style"

        summaries.append(summary)

        pd.DataFrame(summaries).to_csv(
            OUT_EVAL_SUMMARY,
            index=False,
            encoding="utf-8-sig",
        )

    if not summaries:
        raise RuntimeError("No 11-2 SAC candidate models were evaluated.")

    summary_df = pd.DataFrame(summaries)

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

    print("\nSaved 11-2 evaluation summary:")
    print(OUT_EVAL_SUMMARY)

    return summary_df


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("11-2 SAC fine-tune 30ep")
    print("TESTCASE:", core.TESTCASE_NAME)
    print("N_DAYS:", core.N_DAYS)
    print("N_RL_STEPS_PER_EPISODE:", core.N_RL_STEPS_PER_EPISODE)
    print("Stage A: 1-10 episodes, 9-3B style")
    print("Stage B: 11-30 episodes, 11-1 fine-tune style")
    print("Reward = -TOU cost - comfort_weight * comfort_violation")
    print("====================================================")

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready.")

    model, ep_a = train_stage_a()
    ep_a_meta = add_stage_metadata(
        ep_a,
        stage_name="11-2A_9-3B_style_ep010",
        cumulative_episode_offset=0,
        comfort_weight=STAGE_A_COMFORT_WEIGHT,
    )

    model, ep_b = train_stage_b(model)
    ep_b_meta = add_stage_metadata(
        ep_b,
        stage_name="11-2B_11-1_fine_tune_style_ep020",
        cumulative_episode_offset=STAGE_A_EPISODES,
        comfort_weight=STAGE_B_COMFORT_WEIGHT,
    )

    all_ep = pd.concat([ep_a_meta, ep_b_meta], ignore_index=True)
    all_ep.to_csv(TRAIN_LOG_ALL, index=False, encoding="utf-8-sig")

    print("\nSaved all training episodes:")
    print(TRAIN_LOG_ALL)

    summary_df = evaluate_candidates()

    print("\n====================================================")
    print("11-2 SAC fine-tune finished.")
    print("Stage A model:")
    print(MODEL_STAGE_A)
    print("Final model:")
    print(MODEL_FINAL)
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

    print("\n11-2 SAC evaluation summary:")
    print(summary_df[show_cols].sort_values("tou_total_cost").to_string(index=False))

    print("\nLast training episodes:")
    if len(all_ep) > 0:
        print(all_ep.tail(10).to_string(index=False))


if __name__ == "__main__":
    main()