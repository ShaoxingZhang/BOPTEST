from collections import deque
from pathlib import Path
import math

import numpy as np
import pandas as pd
import torch.nn as nn
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import train_complex_air_ppo_sat_chw as base
import train_complex_air_ppo_sat_chw_cost_v3 as v3


# ============================================================
# 7-2: Cost-PPO + historical features
# Based on 6-6:
#   - same reward weights
#   - same strong shield
#   - same action range
#   - same network structure
#   - same 10 episodes
# Only change:
#   - observation: 29 dims -> 36 dims
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent

TRAIN_EPISODES = 10
TOTAL_TIMESTEPS = TRAIN_EPISODES * base.MAX_STEPS

MODEL_NAME = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_7_2_history"
EVAL_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_7_2_history_eval.csv"
EVAL_SUMMARY_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_7_2_history_eval_summary.csv"
MONITOR_FILE = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_7_2_history.monitor.csv"
LEARNING_CURVE_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_7_2_history_learning_curve.csv"

# Historical window:
# 4 steps × 15 min = 1 hour
HIST_STEPS = 4

# ============================================================
# Reset 6-6 reward weights explicitly
# Do not use 7-1 modified weights here.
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
print("7-2: Cost-PPO + historical features")
print("Based on 6-6, only observation is changed:")
print("  original observation dimension = 29")
print("  added historical features       = 7")
print("  new observation dimension       = 36")
print("Reward, shield, action range, network are kept same as 6-6.")
print("TRAIN_EPISODES =", TRAIN_EPISODES)
print("TOTAL_TIMESTEPS =", TOTAL_TIMESTEPS)
print("====================================================")


# ============================================================
# 7-2 Environment
# ============================================================
class ComplexAirCostPPOEnvHistory(v3.ComplexAirCostPPOEnv):
    """
    7-2 environment.

    It inherits the 6-6 Cost-PPO environment:
        - cost-oriented reward
        - original strong shield
        - SAT range 16-20 C
        - CHW range 12-15 C

    Only changes:
        - Add 7 historical features to observation.
    """

    def __init__(self):
        # Define history before parent initialization, in case _get_obs is called later.
        self.history = deque(maxlen=HIST_STEPS + 1)

        super().__init__()

        # Original 29 features + 7 history features = 36
        low = np.array(
            [15.0] * 15
            + [
                -20.0,          # outdoor dry-bulb
                0.0,            # solar
                v3.SAT_MIN_C,   # current SAT
                v3.CHW_MIN_C,   # current CHW
                0.0,            # total power kW
                0.0,            # occupied flag
                0.0,            # current price norm
                0.0,            # mean price 24h norm
                0.0,            # max price 24h norm
                0.0,            # price weight
                0.0,            # time to next high price norm
                0.0,            # high price flag
                -1.0,           # sin hour
                -1.0,           # cos hour
            ]
            + [
                -2.0,           # zone_avg_delta_1h_norm
                -2.0,           # zone_max_delta_1h_norm
                -2.0,           # zone_min_delta_1h_norm
                -5.0,           # power_delta_1h_norm
                0.0,            # power_mean_1h_norm
                -3.0,           # sat_delta_last_norm
                -3.0,           # chw_delta_last_norm
            ],
            dtype=np.float32,
        )

        high = np.array(
            [35.0] * 15
            + [
                45.0,           # outdoor dry-bulb
                1200.0,         # solar
                v3.SAT_MAX_C,   # current SAT
                v3.CHW_MAX_C,   # current CHW
                10000.0,        # total power kW
                1.0,            # occupied flag
                1.0,            # current price norm
                1.0,            # mean price 24h norm
                1.0,            # max price 24h norm
                3.0,            # price weight
                1.0,            # time to next high price norm
                1.0,            # high price flag
                1.0,            # sin hour
                1.0,            # cos hour
            ]
            + [
                2.0,            # zone_avg_delta_1h_norm
                2.0,            # zone_max_delta_1h_norm
                2.0,            # zone_min_delta_1h_norm
                5.0,            # power_delta_1h_norm
                10.0,           # power_mean_1h_norm
                3.0,            # sat_delta_last_norm
                3.0,            # chw_delta_last_norm
            ],
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def reset(self, seed=None, options=None):
        # Important: clear historical buffer at the beginning of every episode.
        self.history.clear()
        return super().reset(seed=seed, options=options)

    # ------------------------------------------------------------
    # Historical features
    # ------------------------------------------------------------
    def _make_history_snapshot(self, payload):
        zone_temps = self._extract_zone_temps(payload)

        if len(zone_temps) == 0:
            zone_temps = [22.0] * 15

        total_power_kw = self._extract_total_power_w(payload) / 1000.0

        snapshot = {
            "time_s": float(payload["time"]),
            "zone_avg_C": float(np.mean(zone_temps)),
            "zone_max_C": float(np.max(zone_temps)),
            "zone_min_C": float(np.min(zone_temps)),
            "power_kW": float(total_power_kw),
            "sat_C": float(self.current_sat_c),
            "chw_C": float(self.current_chw_c),
        }

        return snapshot

    def _update_history(self, payload):
        snap = self._make_history_snapshot(payload)

        # At reset, fill the buffer with the initial snapshot.
        # This makes 1h deltas equal to zero at the beginning.
        if len(self.history) == 0:
            for _ in range(HIST_STEPS + 1):
                self.history.append(snap)
            return

        # Avoid appending duplicate entries if _get_obs is called twice for the same time.
        if snap["time_s"] != self.history[-1]["time_s"]:
            self.history.append(snap)

    def _get_history_features_raw(self):
        if len(self.history) == 0:
            return {
                "zone_avg_delta_1h_C": 0.0,
                "zone_max_delta_1h_C": 0.0,
                "zone_min_delta_1h_C": 0.0,
                "power_delta_1h_kW": 0.0,
                "power_mean_1h_kW": 0.0,
                "sat_delta_last_C": 0.0,
                "chw_delta_last_C": 0.0,
            }

        now = self.history[-1]
        past = self.history[0]

        if len(self.history) >= 2:
            prev = self.history[-2]
        else:
            prev = now

        power_values = [h["power_kW"] for h in self.history]

        return {
            "zone_avg_delta_1h_C": now["zone_avg_C"] - past["zone_avg_C"],
            "zone_max_delta_1h_C": now["zone_max_C"] - past["zone_max_C"],
            "zone_min_delta_1h_C": now["zone_min_C"] - past["zone_min_C"],
            "power_delta_1h_kW": now["power_kW"] - past["power_kW"],
            "power_mean_1h_kW": float(np.mean(power_values)),
            "sat_delta_last_C": now["sat_C"] - prev["sat_C"],
            "chw_delta_last_C": now["chw_C"] - prev["chw_C"],
        }

    def _get_history_features_norm(self):
        raw = self._get_history_features_raw()

        # Simple normalization.
        # The purpose is to keep history features in a moderate numerical range.
        features = [
            raw["zone_avg_delta_1h_C"] / 5.0,
            raw["zone_max_delta_1h_C"] / 5.0,
            raw["zone_min_delta_1h_C"] / 5.0,
            raw["power_delta_1h_kW"] / 2000.0,
            raw["power_mean_1h_kW"] / 2000.0,
            raw["sat_delta_last_C"] / 0.5,
            raw["chw_delta_last_C"] / 0.5,
        ]

        # Clip to the range defined in observation_space.
        features = np.array(features, dtype=np.float32)
        features = np.clip(
            features,
            np.array([-2.0, -2.0, -2.0, -5.0, 0.0, -3.0, -3.0], dtype=np.float32),
            np.array([2.0, 2.0, 2.0, 5.0, 10.0, 3.0, 3.0], dtype=np.float32),
        )

        return features.tolist()

    # ------------------------------------------------------------
    # Observation: original 29 dims + 7 history features
    # ------------------------------------------------------------
    def _get_obs(self, payload):
        zone_temps = self._extract_zone_temps(payload)

        if len(zone_temps) == 0:
            zone_temps = [22.0] * 15

        if len(zone_temps) < 15:
            zone_temps = zone_temps + [float(np.mean(zone_temps))] * (15 - len(zone_temps))

        zone_temps = zone_temps[:15]

        outdoor_temp_c = base.k_to_c(base.safe_get(payload, "weaSta_reaWeaTDryBul_y", 293.15))
        solar = base.safe_get(payload, "weaSta_reaWeaHGloHor_y", 0.0)

        total_power_kw = self._extract_total_power_w(payload) / 1000.0

        time_s = payload["time"]
        hour = base.get_hour_of_day(time_s)
        hour_angle = 2 * math.pi * hour / 24.0

        occupied = 1.0 if base.is_occupied_complex_air(time_s) else 0.0

        price_features = base.get_price_features(
            time_s,
            self.price_times,
            self.price_values,
        )

        # Update history after reading current payload and current setpoints.
        self._update_history(payload)
        hist_features = self._get_history_features_norm()

        obs = np.array(
            zone_temps
            + [
                outdoor_temp_c,
                solar,
                self.current_sat_c,
                self.current_chw_c,
                total_power_kw,
                occupied,
                price_features["current_price_norm"],
                price_features["mean_price_24h_norm"],
                price_features["max_price_24h_norm"],
                price_features["price_weight"],
                price_features["time_to_next_high_price_norm"],
                price_features["high_price_flag"],
                math.sin(hour_angle),
                math.cos(hour_angle),
            ]
            + hist_features,
            dtype=np.float32,
        )

        return obs

    def _get_info(self, payload, reward_terms=None):
        info = super()._get_info(payload, reward_terms)

        raw = self._get_history_features_raw()

        info.update(raw)
        info["obs_dim"] = 36
        info["history_steps"] = HIST_STEPS

        return info


# ============================================================
# Environment factory
# ============================================================
def make_env():
    def _init():
        env = ComplexAirCostPPOEnvHistory()
        env = Monitor(env, filename=str(MONITOR_FILE))
        return env

    return _init


# ============================================================
# Training
# ============================================================
def train_ppo_7_2():
    print("\n====================================================")
    print("Training 7-2 Cost-PPO with historical features")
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
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model.save(str(MODEL_NAME))
    print(f"\nSaved model to {MODEL_NAME}.zip")

    return model, vec_env


# ============================================================
# Learning curve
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
        df["rolling_return_5"] = df["episode_return"].rolling(window=5, min_periods=1).mean()
        df["rolling_return_10"] = df["episode_return"].rolling(window=10, min_periods=1).mean()

        df.to_csv(LEARNING_CURVE_CSV, index=False, encoding="utf-8-sig")

        print("\nSaved learning curve:")
        print(LEARNING_CURVE_CSV)

        print("\nLearning curve summary:")
        print(df[["episode", "total_timesteps", "episode_return", "rolling_return_5"]].tail(10))

    except Exception as e:
        print(f"Failed to save learning curve: {e}")


# ============================================================
# Summary
# ============================================================
def summarize_eval_7_2(df):
    summary = v3.summarize_eval_cost_v3(df)
    summary["case"] = "ppo_complex_air_sat_chw_cost_7_2_history"

    total_steps = len(df)
    shield_steps = int(df["shield_applied"].sum())
    occupied_steps = int((df["occupied"] == 1).sum())
    occupied_shield_steps = int(((df["occupied"] == 1) & (df["shield_applied"] == 1)).sum())

    summary["train_episodes"] = TRAIN_EPISODES
    summary["train_total_timesteps"] = TOTAL_TIMESTEPS

    summary["obs_dim"] = 36
    summary["history_steps"] = HIST_STEPS
    summary["history_window_hours"] = HIST_STEPS * base.STEP / 3600.0

    summary["total_steps"] = total_steps
    summary["shield_applied_count"] = shield_steps
    summary["shield_applied_ratio"] = shield_steps / total_steps if total_steps else np.nan

    summary["occupied_steps"] = occupied_steps
    summary["occupied_shield_applied_count"] = occupied_shield_steps
    summary["occupied_shield_applied_ratio"] = (
        occupied_shield_steps / occupied_steps if occupied_steps else np.nan
    )

    # Additional diagnostics for historical features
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
# Evaluation
# ============================================================
def evaluate_model_7_2(model, vec_env):
    print("\n====================================================")
    print("Evaluating 7-2 Cost-PPO with historical features")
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
                f"dTmax_1h={info['zone_max_delta_1h_C']:.2f}°C, "
                f"Pmean_1h={info['power_mean_1h_kW']:.1f}kW, "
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
    summary = summarize_eval_7_2(df)

    df.to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(EVAL_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("7-2 Cost-PPO with historical features finished.")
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

    model, vec_env = train_ppo_7_2()

    save_learning_curve()

    evaluate_model_7_2(model, vec_env)


if __name__ == "__main__":
    main()