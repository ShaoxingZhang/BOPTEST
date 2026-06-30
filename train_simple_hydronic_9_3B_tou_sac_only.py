from pathlib import Path
import time
import pandas as pd

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 9-3B: SAC only
#
# Reuse the environment and helper functions from:
#   train_simple_hydronic_9_3_tou_ppo_sac.py
#
# Purpose:
#   Run SAC alone to avoid BOPTEST testcase selection timeout
#   after PPO training.
#
# Case:
#   multizone_office_simple_hydronic
#
# Period:
#   Jun 1 - Aug 31, 92 days
#
# Reward:
#   reward = - TOU electricity cost
#            - COMFORT_WEIGHT * comfort_violation
#
# Reward has only TWO terms:
#   1) electricity cost under strong TOU tariff
#   2) comfort violation penalty
#
# Training:
#   10 full episodes
# ============================================================


SCRIPT_DIR = Path("/home/asus/rl_project")


# ============================================================
# Override core settings for 9-3B
# ============================================================
core.N_TRAIN_EPISODES = 10
core.TOTAL_TRAIN_TIMESTEPS = core.N_TRAIN_EPISODES * core.N_RL_STEPS_PER_EPISODE

# Keep same comfort weight as 9-3A PPO for fair comparison.
core.COMFORT_WEIGHT = 5.0

core.OUT_SAC_EPISODES = SCRIPT_DIR / "simple_hydronic_9_3B_tou_sac_only_train_episodes.csv"
core.OUT_SAC_EVAL_DETAIL = SCRIPT_DIR / "simple_hydronic_9_3B_tou_sac_only_eval_detail.csv"
core.OUT_COMPARISON = SCRIPT_DIR / "simple_hydronic_9_3B_tou_sac_only_comparison.csv"
core.MODEL_SAC = SCRIPT_DIR / "simple_hydronic_9_3B_tou_sac_only_model.zip"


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
# SAC training
# ============================================================
def train_sac_only():
    print("\n====================================================")
    print("9-3B Training SAC only")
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
        algo_name="SAC_9_3B_train",
        training=True,
    )

    model = core.SAC(
        "MlpPolicy",
        env,

        # SAC core parameters
        learning_rate=3e-4,
        buffer_size=100000,
        learning_starts=1000,
        batch_size=256,
        tau=0.005,
        gamma=0.995,

        # One gradient update after every environment step.
        train_freq=(1, "step"),
        gradient_steps=1,

        # Automatic entropy tuning.
        ent_coef="auto",

        # SAC generally benefits from some stochastic exploration.
        use_sde=False,

        verbose=1,
        seed=core.SEED,
    )

    model.learn(total_timesteps=core.TOTAL_TRAIN_TIMESTEPS)
    model.save(core.MODEL_SAC)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(core.OUT_SAC_EPISODES, index=False, encoding="utf-8-sig")

    print("\nSaved SAC model:", core.MODEL_SAC)
    print("Saved SAC episode log:", core.OUT_SAC_EPISODES)

    return model, ep


# ============================================================
# Main
# ============================================================
def main():
    reset_boptest_if_possible("SAC training")

    model, ep = train_sac_only()

    # Restart before deterministic evaluation.
    reset_boptest_if_possible("SAC evaluation")

    detail, summary = core.evaluate_model(
        model,
        "SAC_9_3B",
        core.OUT_SAC_EVAL_DETAIL,
    )

    comparison = pd.DataFrame([summary])
    comparison.to_csv(core.OUT_COMPARISON, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("9-3B SAC-only finished.")
    print("Saved files:")
    print(core.OUT_SAC_EPISODES)
    print(core.OUT_SAC_EVAL_DETAIL)
    print(core.OUT_COMPARISON)
    print(core.MODEL_SAC)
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

    print("\nFinal SAC comparison:")
    print(comparison[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()