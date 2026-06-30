from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import train_complex_air_ppo_sat_chw as base
import train_complex_air_ppo_sat_chw_cost_v3 as v3


# ============================================================
# 6-8 Cost-oriented PPO with original strong shield and 100 episodes
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent

TRAIN_EPISODES = 100
TOTAL_TIMESTEPS = TRAIN_EPISODES * base.MAX_STEPS

MODEL_NAME = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v5_100ep"
EVAL_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v5_100ep_eval.csv"
EVAL_SUMMARY_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v5_100ep_eval_summary.csv"

MONITOR_FILE = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v5_100ep.monitor.csv"
LEARNING_CURVE_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v5_100ep_learning_curve.csv"
LEARNING_CURVE_PNG = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v5_100ep_learning_curve.png"

TB_DIR = SCRIPT_DIR / "tb_complex_air_6_8"


# ============================================================
# Environment
# ============================================================
def make_env():
    def _init():
        # This is the 6-6 environment:
        # - cost-oriented reward
        # - original strong shield
        # - SAT range 16-20℃
        # - CHW range 12-15℃
        env = v3.ComplexAirCostPPOEnv()
        env = Monitor(env, filename=str(MONITOR_FILE))
        return env

    return _init


# ============================================================
# Training
# ============================================================
def train_ppo_cost_v5_100ep():
    print("\n====================================================")
    print("Training 6-8 Cost-oriented PPO with original strong shield")
    print("TRAIN_EPISODES =", TRAIN_EPISODES)
    print("TOTAL_TIMESTEPS =", TOTAL_TIMESTEPS)
    print("====================================================")

    vec_env = DummyVecEnv([make_env()])

    policy_kwargs = dict(
        activation_fn=nn.Tanh,
        net_arch=dict(
            pi=[128, 128, 64],
            vf=[128, 128, 64],
        ),
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=2e-4,
        n_steps=base.MAX_STEPS,
        batch_size=96,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.15,
        ent_coef=0.01,
        policy_kwargs=policy_kwargs,
        verbose=1,
        seed=42,
        device="cpu",
        tensorboard_log=str(TB_DIR),
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        tb_log_name="ppo_complex_air_6_8_cost_strongshield_100ep",
    )

    model.save(str(MODEL_NAME))
    print(f"\nSaved model to {MODEL_NAME}.zip")

    return model, vec_env


# ============================================================
# Learning curve from Monitor
# ============================================================
def save_learning_curve():
    if not MONITOR_FILE.exists():
        print(f"\nMonitor file not found: {MONITOR_FILE}")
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
        df["rolling_return_5"] = df["episode_return"].rolling(window=5, min_periods=1).mean()
        df["rolling_return_10"] = df["episode_return"].rolling(window=10, min_periods=1).mean()

        df.to_csv(LEARNING_CURVE_CSV, index=False, encoding="utf-8-sig")

        plt.figure(figsize=(9, 4.8))
        plt.plot(df["episode"], df["episode_return"], linewidth=1.0, alpha=0.45, label="Episode return")
        plt.plot(df["episode"], df["rolling_return_5"], linewidth=1.8, label="Rolling mean, 5 episodes")
        plt.plot(df["episode"], df["rolling_return_10"], linewidth=2.2, label="Rolling mean, 10 episodes")
        plt.xlabel("Episode")
        plt.ylabel("Episode return")
        plt.title("6-8 PPO Training Learning Curve")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(LEARNING_CURVE_PNG, dpi=200)
        plt.close()

        print("\nSaved learning curve files:")
        print(LEARNING_CURVE_CSV)
        print(LEARNING_CURVE_PNG)

        print("\nLearning curve summary:")
        print(df[["episode", "total_timesteps", "episode_return", "rolling_return_10"]].tail(10))

    except Exception as e:
        print(f"Failed to save learning curve: {e}")


# ============================================================
# Evaluation summary
# ============================================================
def summarize_eval_cost_v5(df):
    summary = v3.summarize_eval_cost_v3(df)
    summary["case"] = "ppo_complex_air_sat_chw_cost_v5_100ep"

    total_steps = len(df)
    shield_steps = int(df["shield_applied"].sum())
    occupied_steps = int((df["occupied"] == 1).sum())
    occupied_shield_steps = int(((df["occupied"] == 1) & (df["shield_applied"] == 1)).sum())

    summary["train_episodes"] = TRAIN_EPISODES
    summary["train_total_timesteps"] = TOTAL_TIMESTEPS

    summary["total_steps"] = total_steps
    summary["shield_applied_count"] = shield_steps
    summary["shield_applied_ratio"] = shield_steps / total_steps if total_steps else np.nan

    summary["occupied_steps"] = occupied_steps
    summary["occupied_shield_applied_count"] = occupied_shield_steps
    summary["occupied_shield_applied_ratio"] = (
        occupied_shield_steps / occupied_steps if occupied_steps else np.nan
    )

    return summary


# ============================================================
# Evaluation
# ============================================================
def evaluate_model_cost_v5(model, vec_env):
    print("\n====================================================")
    print("Evaluating 6-8 Cost-oriented PPO, 100 episodes")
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
                f"Ptot={info['total_hvac_power_W']:.1f} W, "
                f"cost={info['electricity_cost']:.2f}, "
                f"reward={reward:.2f}"
            )

        if i > 0 and i % 96 == 0:
            pd.DataFrame(rows).to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")

        if terminated or truncated:
            print("Evaluation finished.")
            break

    df = pd.DataFrame(rows)
    summary = summarize_eval_cost_v5(df)

    df.to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(EVAL_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("6-8 Cost-oriented PPO 100-episode evaluation finished.")
    print("Saved files:")
    print(EVAL_CSV)
    print(EVAL_SUMMARY_CSV)
    print(MODEL_NAME.with_suffix('.zip'))
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 320)
    print(summary.T)


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("6-8: strong shield + cost-oriented PPO + 100 episodes")
    print("====================================================")

    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    model, vec_env = train_ppo_cost_v5_100ep()

    save_learning_curve()

    evaluate_model_cost_v5(model, vec_env)


if __name__ == "__main__":
    main()