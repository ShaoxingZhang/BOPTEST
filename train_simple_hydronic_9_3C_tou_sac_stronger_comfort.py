from pathlib import Path
import time
import pandas as pd

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 9-3C: SAC stronger comfort version
#
# Based on 9-3B SAC.
#
# Purpose:
#   Keep SAC's TOU price-shifting ability,
#   but reduce occupied comfort violations.
#
# Reward still has only TWO terms:
#   reward = - TOU electricity cost
#            - COMFORT_WEIGHT * comfort_violation
#
# Main change from 9-3B:
#   COMFORT_WEIGHT: 5.0 -> 10.0
#
# Default:
#   Continue training from 9-3B SAC model if it exists.
#   If not found, train from scratch.
#
# Case:
#   multizone_office_simple_hydronic
#
# Period:
#   Jun 1 - Aug 31, 92 days
#
# Training:
#   10 full episodes
# ============================================================


SCRIPT_DIR = Path("/home/asus/rl_project")

# Whether to load the 9-3B model as initialization.
CONTINUE_FROM_9_3B = True

PRETRAINED_9_3B_MODEL = SCRIPT_DIR / "simple_hydronic_9_3B_tou_sac_only_model.zip"


# ============================================================
# Override core settings for 9-3C
# ============================================================
core.N_TRAIN_EPISODES = 10
core.TOTAL_TRAIN_TIMESTEPS = core.N_TRAIN_EPISODES * core.N_RL_STEPS_PER_EPISODE

# Main 9-3C change:
# Stronger comfort penalty, but still only the comfort term.
core.COMFORT_WEIGHT = 10.0

core.OUT_SAC_EPISODES = SCRIPT_DIR / "simple_hydronic_9_3C_tou_sac_stronger_comfort_train_episodes.csv"
core.OUT_SAC_EVAL_DETAIL = SCRIPT_DIR / "simple_hydronic_9_3C_tou_sac_stronger_comfort_eval_detail.csv"
core.OUT_COMPARISON = SCRIPT_DIR / "simple_hydronic_9_3C_tou_sac_stronger_comfort_comparison.csv"
core.MODEL_SAC = SCRIPT_DIR / "simple_hydronic_9_3C_tou_sac_stronger_comfort_model.zip"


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
def train_sac_9_3c():
    print("\n====================================================")
    print("9-3C Training SAC stronger comfort")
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
    print("CONTINUE_FROM_9_3B:", CONTINUE_FROM_9_3B)
    print("PRETRAINED_9_3B_MODEL:", PRETRAINED_9_3B_MODEL)
    print("====================================================")

    env = core.SimpleHydronicTOUEnv(
        algo_name="SAC_9_3C_train",
        training=True,
    )

    if CONTINUE_FROM_9_3B and PRETRAINED_9_3B_MODEL.exists():
        print("\n[INFO] Loading pretrained 9-3B SAC model:")
        print(PRETRAINED_9_3B_MODEL)

        model = core.SAC.load(
            PRETRAINED_9_3B_MODEL,
            env=env,
            print_system_info=False,
        )

        # Fine-tuning with slightly lower learning rate.
        model.learning_rate = 1e-4

    else:
        print("\n[INFO] 9-3B model not found or continuation disabled. Training SAC from scratch.")

        model = core.SAC(
            "MlpPolicy",
            env,

            learning_rate=3e-4,
            buffer_size=100000,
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

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=not (CONTINUE_FROM_9_3B and PRETRAINED_9_3B_MODEL.exists()),
    )

    model.save(core.MODEL_SAC)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(core.OUT_SAC_EPISODES, index=False, encoding="utf-8-sig")

    print("\nSaved 9-3C SAC model:", core.MODEL_SAC)
    print("Saved 9-3C episode log:", core.OUT_SAC_EPISODES)

    return model, ep


# ============================================================
# Main
# ============================================================
def main():
    reset_boptest_if_possible("9-3C SAC training")

    model, ep = train_sac_9_3c()

    # Restart before deterministic evaluation.
    reset_boptest_if_possible("9-3C SAC evaluation")

    detail, summary = core.evaluate_model(
        model,
        "SAC_9_3C",
        core.OUT_SAC_EVAL_DETAIL,
    )

    comparison = pd.DataFrame([summary])
    comparison.to_csv(core.OUT_COMPARISON, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("9-3C SAC stronger comfort finished.")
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

    print("\nFinal 9-3C SAC comparison:")
    print(comparison[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()