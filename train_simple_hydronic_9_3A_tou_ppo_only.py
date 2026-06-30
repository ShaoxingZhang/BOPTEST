from pathlib import Path
import time
import pandas as pd

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 9-3A: PPO only
#
# Reuse the environment and helper functions from:
#   train_simple_hydronic_9_3_tou_ppo_sac.py
#
# Changes:
#   1. Train PPO only.
#   2. Do not start SAC in the same run.
#   3. Keep 10 full Jun-Aug episodes.
#   4. Set PPO n_steps=552 to reduce SB3 rollout iterations.
# ============================================================

SCRIPT_DIR = Path("/home/asus/rl_project")

core.N_TRAIN_EPISODES = 10
core.TOTAL_TRAIN_TIMESTEPS = core.N_TRAIN_EPISODES * core.N_RL_STEPS_PER_EPISODE

core.OUT_PPO_EPISODES = SCRIPT_DIR / "simple_hydronic_9_3A_tou_ppo_only_train_episodes.csv"
core.OUT_PPO_EVAL_DETAIL = SCRIPT_DIR / "simple_hydronic_9_3A_tou_ppo_only_eval_detail.csv"
core.OUT_COMPARISON = SCRIPT_DIR / "simple_hydronic_9_3A_tou_ppo_only_comparison.csv"
core.MODEL_PPO = SCRIPT_DIR / "simple_hydronic_9_3A_tou_ppo_only_model.zip"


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


def train_ppo_only():
    print("\n====================================================")
    print("9-3A Training PPO only")
    print("====================================================")
    print("N_DAYS:", core.N_DAYS)
    print("N_RL_STEPS_PER_EPISODE:", core.N_RL_STEPS_PER_EPISODE)
    print("N_TRAIN_EPISODES:", core.N_TRAIN_EPISODES)
    print("TOTAL_TRAIN_TIMESTEPS:", core.TOTAL_TRAIN_TIMESTEPS)
    print("Reward = -TOU cost - comfort_weight * comfort_violation")
    print("COMFORT_WEIGHT:", core.COMFORT_WEIGHT)
    print("====================================================")

    env = core.SimpleHydronicTOUEnv(algo_name="PPO_9_3A_train", training=True)

    model = core.PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,

        # 552 × 4 = 2208 RL steps = 1 full 92-day episode.
        # So 10 episodes ≈ 40 PPO rollout iterations, not 173.
        n_steps=552,
        batch_size=184,

        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=core.SEED,
    )

    model.learn(total_timesteps=core.TOTAL_TRAIN_TIMESTEPS)
    model.save(core.MODEL_PPO)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(core.OUT_PPO_EPISODES, index=False, encoding="utf-8-sig")

    print("\nSaved PPO model:", core.MODEL_PPO)
    print("Saved PPO episode log:", core.OUT_PPO_EPISODES)

    return model, ep


def main():
    reset_boptest_if_possible("PPO training")

    model, ep = train_ppo_only()

    # Restart before evaluation to avoid old test instance blocking select.
    reset_boptest_if_possible("PPO evaluation")

    detail, summary = core.evaluate_model(
        model,
        "PPO_9_3A",
        core.OUT_PPO_EVAL_DETAIL,
    )

    comparison = pd.DataFrame([summary])
    comparison.to_csv(core.OUT_COMPARISON, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("9-3A PPO-only finished.")
    print("Saved files:")
    print(core.OUT_PPO_EPISODES)
    print(core.OUT_PPO_EVAL_DETAIL)
    print(core.OUT_COMPARISON)
    print(core.MODEL_PPO)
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

    print("\nFinal PPO comparison:")
    print(comparison[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()