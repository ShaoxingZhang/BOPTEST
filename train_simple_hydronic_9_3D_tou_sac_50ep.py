from pathlib import Path
import time
import pandas as pd

from stable_baselines3.common.callbacks import BaseCallback

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 9-3D: SAC continuation training, 50 episodes
#
# Based on:
#   9-3C SAC stronger comfort model
#
# Case:
#   multizone_office_simple_hydronic
#
# Period:
#   Jun 1 - Aug 31, 92 days
#
# Electricity price:
#   Strong TOU price:
#       Super Peak: 14:00-19:00, 0.12727 $/kWh
#       Peak:       06:00-14:00 and 19:00-22:00, 0.02868 $/kWh
#       Off Peak:   22:00-06:00, 0.01584 $/kWh
#
# Reward still has only TWO terms:
#   reward = - TOU electricity cost
#            - COMFORT_WEIGHT * comfort_violation
#
# Main purpose:
#   Continue from 9-3C and use about 50 more full Jun-Aug episodes
#   to improve and stabilize the SAC policy.
#
# Checkpoints:
#   Save model and episode log every 10 episodes.
# ============================================================


SCRIPT_DIR = Path("/home/asus/rl_project")

# Continue from 9-3C by default.
CONTINUE_FROM_9_3C = True

PRETRAINED_9_3C_MODEL = SCRIPT_DIR / "simple_hydronic_9_3C_tou_sac_stronger_comfort_model.zip"
PRETRAINED_9_3B_MODEL = SCRIPT_DIR / "simple_hydronic_9_3B_tou_sac_only_model.zip"

CHECKPOINT_DIR = SCRIPT_DIR / "checkpoints_9_3D_sac_50ep"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Override core settings for 9-3D
# ============================================================
core.N_TRAIN_EPISODES = 50
core.TOTAL_TRAIN_TIMESTEPS = core.N_TRAIN_EPISODES * core.N_RL_STEPS_PER_EPISODE

# Keep the 9-3C comfort weight.
# Reward still has only two terms: cost + comfort.
core.COMFORT_WEIGHT = 10.0

core.OUT_SAC_EPISODES = SCRIPT_DIR / "simple_hydronic_9_3D_tou_sac_50ep_train_episodes.csv"
core.OUT_SAC_EVAL_DETAIL = SCRIPT_DIR / "simple_hydronic_9_3D_tou_sac_50ep_eval_detail.csv"
core.OUT_COMPARISON = SCRIPT_DIR / "simple_hydronic_9_3D_tou_sac_50ep_comparison.csv"
core.MODEL_SAC = SCRIPT_DIR / "simple_hydronic_9_3D_tou_sac_50ep_model.zip"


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
# Checkpoint callback
# ============================================================
class EpisodeCheckpointCallback(BaseCallback):
    """
    Save SAC model and episode log every N episodes.
    """

    def __init__(self, raw_env, save_every_episodes=10, verbose=1):
        super().__init__(verbose=verbose)
        self.raw_env = raw_env
        self.save_every_episodes = save_every_episodes
        self.next_save_episode = save_every_episodes

    def _on_step(self) -> bool:
        current_episodes = len(self.raw_env.completed_episodes)

        if current_episodes >= self.next_save_episode:
            ep = self.next_save_episode

            model_path = CHECKPOINT_DIR / f"simple_hydronic_9_3D_sac_checkpoint_ep{ep:03d}.zip"
            log_path = CHECKPOINT_DIR / f"simple_hydronic_9_3D_sac_checkpoint_ep{ep:03d}_episodes.csv"

            self.model.save(model_path)

            episode_df = pd.DataFrame(self.raw_env.completed_episodes)
            episode_df.to_csv(log_path, index=False, encoding="utf-8-sig")

            print("\n====================================================")
            print(f"[CHECKPOINT] Saved at episode {ep}")
            print(model_path)
            print(log_path)
            print("====================================================")

            self.next_save_episode += self.save_every_episodes

        return True


# ============================================================
# Load or create SAC model
# ============================================================
def choose_pretrained_model():
    if CONTINUE_FROM_9_3C and PRETRAINED_9_3C_MODEL.exists():
        return PRETRAINED_9_3C_MODEL, "9-3C"

    if PRETRAINED_9_3B_MODEL.exists():
        return PRETRAINED_9_3B_MODEL, "9-3B"

    return None, "scratch"


def train_sac_9_3d():
    print("\n====================================================")
    print("9-3D Training SAC, 50 episodes")
    print("====================================================")
    print("TESTCASE:", core.TESTCASE_NAME)
    print("START_TIME_S:", core.START_TIME_S)
    print("N_DAYS:", core.N_DAYS)
    print("BOPTEST_STEP:", core.BOPTEST_STEP)
    print("ACTION_REPEAT:", core.ACTION_REPEAT)
    print("N_RL_STEPS_PER_EPISODE:", core.N_RL_STEPS_PER_EPISODE)
    print("N_TRAIN_EPISODES:", core.N_TRAIN_EPISODES)
    print("TOTAL_TRAIN_TIMESTEPS:", core.TOTAL_TRAIN_TIMESTEPS)
    print("Reward = -TOU cost - COMFORT_WEIGHT * comfort_violation")
    print("COMFORT_WEIGHT:", core.COMFORT_WEIGHT)
    print("====================================================")

    env = core.SimpleHydronicTOUEnv(
        algo_name="SAC_9_3D_train",
        training=True,
    )

    pretrained_path, source_name = choose_pretrained_model()

    if pretrained_path is not None:
        print("\n[INFO] Loading pretrained SAC model from:", source_name)
        print(pretrained_path)

        model = core.SAC.load(
            pretrained_path,
            env=env,
            print_system_info=False,
        )

        # Fine-tuning setting.
        # Keep it conservative to reduce the risk of policy drift.
        model.learning_rate = 1e-4
        model.lr_schedule = lambda _: 1e-4

        reset_num_timesteps = False

    else:
        print("\n[INFO] No pretrained model found. Training SAC from scratch.")

        model = core.SAC(
            "MlpPolicy",
            env,

            learning_rate=3e-4,
            buffer_size=150000,
            learning_starts=1000,
            batch_size=256,
            tau=0.005,
            gamma=0.995,

            train_freq=(1, "step"),
            gradient_steps=1,

            ent_coef="auto",
            use_sde=False,

            verbose=1,
            seed=core.SEED,
        )

        reset_num_timesteps = True

    callback = EpisodeCheckpointCallback(
        raw_env=env,
        save_every_episodes=10,
        verbose=1,
    )

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=reset_num_timesteps,
        callback=callback,
    )

    model.save(core.MODEL_SAC)

    episode_df = pd.DataFrame(env.completed_episodes)
    episode_df.to_csv(core.OUT_SAC_EPISODES, index=False, encoding="utf-8-sig")

    print("\nSaved final 9-3D SAC model:", core.MODEL_SAC)
    print("Saved final 9-3D episode log:", core.OUT_SAC_EPISODES)

    return model, episode_df


# ============================================================
# Main
# ============================================================
def main():
    reset_boptest_if_possible("9-3D SAC training")

    model, episode_df = train_sac_9_3d()

    # Restart before deterministic evaluation.
    reset_boptest_if_possible("9-3D SAC evaluation")

    detail, summary = core.evaluate_model(
        model,
        "SAC_9_3D",
        core.OUT_SAC_EVAL_DETAIL,
    )

    comparison = pd.DataFrame([summary])
    comparison.to_csv(core.OUT_COMPARISON, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("9-3D SAC 50-episode continuation finished.")
    print("Saved files:")
    print(core.OUT_SAC_EPISODES)
    print(core.OUT_SAC_EVAL_DETAIL)
    print(core.OUT_COMPARISON)
    print(core.MODEL_SAC)
    print("Checkpoint directory:")
    print(CHECKPOINT_DIR)
    print("====================================================")

    show_cols = [
        "algo",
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
    ]

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 360)

    print("\nFinal 9-3D SAC comparison:")
    print(comparison[show_cols].to_string(index=False))

    print("\nLast 10 training episodes:")
    if len(episode_df) > 0:
        print(episode_df.tail(10).to_string(index=False))


if __name__ == "__main__":
    main()