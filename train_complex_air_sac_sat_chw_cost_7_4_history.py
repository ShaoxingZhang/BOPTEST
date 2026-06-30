from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import train_complex_air_ppo_sat_chw as base
import train_complex_air_ppo_sat_chw_cost_v3 as v3
import train_complex_air_ppo_sat_chw_cost_7_2_history as hist


# ============================================================
# 7-4: SAC + historical features
# Based on:
#   - 7-3: SAC algorithm
#   - 7-2: historical observation features
#
# Keep same as 6-6 / 7-2:
#   - reward weights
#   - strong shield
#   - action range
#   - 10 episodes
#
# Main change:
#   - PPO -> SAC
#   - observation = 36 dims with 1h history features
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent

TRAIN_EPISODES = 10
TOTAL_TIMESTEPS = TRAIN_EPISODES * base.MAX_STEPS

MODEL_NAME = SCRIPT_DIR / "sac_complex_air_sat_chw_cost_7_4_history"
EVAL_CSV = SCRIPT_DIR / "sac_complex_air_sat_chw_cost_7_4_history_eval.csv"
EVAL_SUMMARY_CSV = SCRIPT_DIR / "sac_complex_air_sat_chw_cost_7_4_history_eval_summary.csv"
MONITOR_FILE = SCRIPT_DIR / "sac_complex_air_sat_chw_cost_7_4_history.monitor.csv"
LEARNING_CURVE_CSV = SCRIPT_DIR / "sac_complex_air_sat_chw_cost_7_4_history_learning_curve.csv"


# ============================================================
# Reset 6-6 reward weights explicitly
# Avoid being affected by previous reward-tuning scripts.
# ============================================================
v3.W_ELECTRICITY_COST = 1.0
v3.W_HIGH_PRICE_COST = 1.0

v3.W_OCC_HOT = 80.0
v3.W_OCC_COLD = 100.0
v3.W_UNOCC_HOT = 2.0
v3.W_UNOCC_COLD = 2.0

v3.PEAK_POWER_LIMIT_KW = 1200.0
v3.W_PEAK_POWER = 0.02

v3.W_ACTION_CHANGE = 0.10

v3.W_HIGH_PRICE_SETPOINT_SHAPING = 3.0
v3.W_LOW_PRICE_PRECOOL_SHAPING = 1.0

v3.W_OCC_ZONE_MAX_GT_26 = 30.0
v3.W_OCC_ZONE_MIN_LT_20 = 40.0


print("\n====================================================")
print("7-4: SAC + historical features")
print("Based on 7-3 SAC and 7-2 historical observation.")
print("Reward, shield, action range are kept same as 6-6 / 7-2.")
print("Observation dimension = 36")
print("History window = 1 hour")
print("TRAIN_EPISODES =", TRAIN_EPISODES)
print("TOTAL_TIMESTEPS =", TOTAL_TIMESTEPS)
print("====================================================")


# ============================================================
# Environment factory
# ============================================================
def make_env():
    def _init():
        # Reuse 7-2 environment:
        #   - original 29-dim observation
        #   - plus 7 historical features
        #   - same 6-6 reward and strong shield
        env = hist.ComplexAirCostPPOEnvHistory()
        env = Monitor(env, filename=str(MONITOR_FILE))
        return env

    return _init


# ============================================================
# Train SAC
# ============================================================
def train_sac_7_4():
    print("\n====================================================")
    print("Training 7-4 SAC + historical features")
    print("====================================================")

    vec_env = DummyVecEnv([make_env()])

    policy_kwargs = dict(
        activation_fn=nn.Tanh,
        net_arch=dict(
            pi=[128, 128, 64],
            qf=[128, 128, 64],
        ),
    )

    model = SAC(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        buffer_size=50000,

        # Collect one full 3-day episode before gradient learning.
        learning_starts=base.MAX_STEPS,

        batch_size=256,
        tau=0.005,
        gamma=0.99,

        train_freq=1,
        gradient_steps=1,

        ent_coef="auto",

        policy_kwargs=policy_kwargs,
        verbose=1,
        seed=42,
        device="cpu",
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model.save(str(MODEL_NAME))
    print(f"\nSaved SAC model to {MODEL_NAME}.zip")

    return model, vec_env


# ============================================================
# Learning curve from Monitor
# ============================================================
def save_learning_curve():
    if not MONITOR_FILE.exists():
        print(f"Monitor file not found: {MONITOR_FILE}")
        return

    try:
        df = pd.read_csv(MONITOR_FILE, comment="#")

        if not {"r", "l", "t"}.issubset(set(df.columns)):
            print("Monitor file does not contain expected columns: r, l, t")
            print(df.head())
            return

        df = df.copy()
        df["episode"] = np.arange(1, len(df) + 1)
        df["total_timesteps"] = df["l"].cumsum()
        df["episode_return"] = df["r"]
        df["episode_length"] = df["l"]
        df["rolling_return_3"] = df["episode_return"].rolling(window=3, min_periods=1).mean()
        df["rolling_return_5"] = df["episode_return"].rolling(window=5, min_periods=1).mean()
        df["rolling_return_10"] = df["episode_return"].rolling(window=10, min_periods=1).mean()

        df.to_csv(LEARNING_CURVE_CSV, index=False, encoding="utf-8-sig")

        print("\nSaved learning curve:")
        print(LEARNING_CURVE_CSV)

        print("\nLearning curve summary:")
        print(df[[
            "episode",
            "total_timesteps",
            "episode_return",
            "rolling_return_3",
            "rolling_return_5",
        ]].tail(10))

    except Exception as e:
        print(f"Failed to save learning curve: {e}")


# ============================================================
# Summary
# ============================================================
def summarize_eval_7_4(df):
    summary = v3.summarize_eval_cost_v3(df)
    summary["case"] = "sac_complex_air_sat_chw_cost_7_4_history"

    total_steps = len(df)
    shield_steps = int(df["shield_applied"].sum())
    occupied_steps = int((df["occupied"] == 1).sum())
    occupied_shield_steps = int(((df["occupied"] == 1) & (df["shield_applied"] == 1)).sum())

    summary["algorithm"] = "SAC"
    summary["baseline"] = "7-2 historical environment"
    summary["train_episodes"] = TRAIN_EPISODES
    summary["train_total_timesteps"] = TOTAL_TIMESTEPS

    summary["observation_dim"] = 36
    summary["action_dim"] = 2
    summary["history_steps"] = hist.HIST_STEPS
    summary["history_window_hours"] = hist.HIST_STEPS * base.STEP / 3600.0

    summary["sac_learning_starts"] = base.MAX_STEPS
    summary["sac_buffer_size"] = 50000
    summary["sac_batch_size"] = 256
    summary["sac_ent_coef"] = "auto"

    summary["total_steps"] = total_steps
    summary["shield_applied_count"] = shield_steps
    summary["shield_applied_ratio"] = shield_steps / total_steps if total_steps else np.nan

    summary["occupied_steps"] = occupied_steps
    summary["occupied_shield_applied_count"] = occupied_shield_steps
    summary["occupied_shield_applied_ratio"] = (
        occupied_shield_steps / occupied_steps if occupied_steps else np.nan
    )

    # Historical feature diagnostics
    hist_cols = [
        "zone_avg_delta_1h_C",
        "zone_max_delta_1h_C",
        "zone_min_delta_1h_C",
        "power_delta_1h_kW",
        "power_mean_1h_kW",
        "sat_delta_last_C",
        "chw_delta_last_C",
    ]

    for col in hist_cols:
        if col in df.columns:
            summary[f"mean_{col}"] = df[col].mean()
            summary[f"max_{col}"] = df[col].max()
            summary[f"min_{col}"] = df[col].min()

    return summary


# ============================================================
# Evaluate SAC
# ============================================================
def evaluate_model_7_4(model, vec_env):
    print("\n====================================================")
    print("Evaluating 7-4 SAC + historical features")
    print("====================================================")

    eval_env = vec_env.envs[0]

    obs, info = eval_env.reset()
    rows = []

    for i in range(base.MAX_STEPS):
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = eval_env.step(action)

        row = {
            "step": i,
            "reward": reward,
            "action_sat": float(np.asarray(action)[0]),
            "action_chw": float(np.asarray(action)[1]),
            **info,
        }

        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"dow={info['day_of_week']}, "
                f"hour={info['hour_of_day']:.1f}, "
                f"occ={info['occupied']}, "
                f"price={info['electricity_price']:.4f}, "
                f"high={info['high_price_flag']}, "
                f"SAT={info['sat_setpoint_C']:.2f}°C, "
                f"CHW={info['chw_supply_setpoint_C']:.2f}°C, "
                f"shield={info['shield_applied']}, "
                f"Tz_max={info['zone_temp_max_C']:.2f}°C, "
                f"Tz_min={info['zone_temp_min_C']:.2f}°C, "
                f"dTmax_1h={info.get('zone_max_delta_1h_C', np.nan):.2f}°C, "
                f"Pmean_1h={info.get('power_mean_1h_kW', np.nan):.1f}kW, "
                f"Ptot={info['total_hvac_power_W']:.1f}W, "
                f"cost={info['electricity_cost']:.2f}, "
                f"reward={reward:.2f}"
            )

        if i > 0 and i % 96 == 0:
            pd.DataFrame(rows).to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")

        if terminated or truncated:
            print("Evaluation finished.")
            break

    df = pd.DataFrame(rows)
    summary = summarize_eval_7_4(df)

    df.to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(EVAL_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("7-4 SAC + historical features evaluation finished.")
    print("Saved files:")
    print(EVAL_CSV)
    print(EVAL_SUMMARY_CSV)
    print(MODEL_NAME.with_suffix(".zip"))
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 320)
    print(summary.T)


# ============================================================
# Main
# ============================================================
def main():
    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    model, vec_env = train_sac_7_4()

    save_learning_curve()

    evaluate_model_7_4(model, vec_env)


if __name__ == "__main__":
    main()