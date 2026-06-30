from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import train_complex_air_ppo_sat_chw as base
import train_complex_air_ppo_sat_chw_cost_v3 as v3
import train_complex_air_ppo_sat_chw_cost_7_2_history as hist


# ============================================================
# 7-5: PPO + historical features + comfort boundary buffer
# Based on 7-2:
#   - same PPO
#   - same 36-dim observation with 1h history features
#   - same strong shield
#   - same action range
#   - same 10 episodes
#
# Main change:
#   - add comfort margin penalty before official comfort violation
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent

TRAIN_EPISODES = 200
TOTAL_TIMESTEPS = TRAIN_EPISODES * base.MAX_STEPS

MODEL_NAME = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_7_5_history_buffer_200ep"
EVAL_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_7_5_history_buffer_200ep_eval.csv"
EVAL_SUMMARY_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_7_5_history_buffer_200ep_eval_summary.csv"
MONITOR_FILE = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_7_5_history_buffer_200ep.monitor.csv"
LEARNING_CURVE_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_7_5_history_buffer_200ep_learning_curve.csv"


# ============================================================
# Reset 6-6 / 7-2 reward weights explicitly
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


# ============================================================
# New comfort buffer settings for 7-5
# ============================================================
HOT_BUFFER_START_C = 25.6
COLD_BUFFER_START_C = 20.4

W_OCC_HOT_BUFFER = 15.0
W_OCC_COLD_BUFFER = 15.0

# 高价避峰只在舒适裕量较充足时生效，避免高价时段继续放松制冷导致越界
HIGH_PRICE_SAFE_ZONE_MAX_C = 25.5
HIGH_PRICE_SAFE_ZONE_MIN_C = 20.5


print("\n====================================================")
print("7-5: PPO + historical features + comfort boundary buffer")
print("Based on 7-2:")
print("  PPO")
print("  36-dim observation with 1h history features")
print("  original strong shield")
print("  original action range")
print("New in 7-5:")
print(f"  hot buffer starts at zone_max > {HOT_BUFFER_START_C} C")
print(f"  cold buffer starts at zone_min < {COLD_BUFFER_START_C} C")
print(f"  W_OCC_HOT_BUFFER = {W_OCC_HOT_BUFFER}")
print(f"  W_OCC_COLD_BUFFER = {W_OCC_COLD_BUFFER}")
print("TRAIN_EPISODES =", TRAIN_EPISODES)
print("TOTAL_TIMESTEPS =", TOTAL_TIMESTEPS)
print("====================================================")


# ============================================================
# 7-5 Environment
# ============================================================
class ComplexAirCostPPOEnvHistoryBuffer(hist.ComplexAirCostPPOEnvHistory):
    """
    7-5 environment.

    It inherits 7-2:
        - 36-dim observation
        - 1h historical features
        - original strong shield
        - original action range

    It modifies reward:
        - adds comfort boundary buffer penalty;
        - makes high-price setpoint shaping active only when comfort margin is enough.
    """

    def _calculate_reward(self, payload, sat_prev, sat_next, chw_prev, chw_next):
        time_s = payload["time"]
        occupied = base.is_occupied_complex_air(time_s)
        lower_c, upper_c = base.get_comfort_bounds(time_s)

        zone_temps = self._extract_zone_temps(payload)
        zone_max = max(zone_temps)
        zone_min = min(zone_temps)
        zone_avg = float(np.mean(zone_temps))

        hot_discomfort = sum(max(0.0, t - upper_c) ** 2 for t in zone_temps)
        cold_discomfort = sum(max(0.0, lower_c - t) ** 2 for t in zone_temps)
        total_discomfort = hot_discomfort + cold_discomfort

        total_power_w = self._extract_total_power_w(payload)
        total_power_kw = total_power_w / 1000.0

        cold_source_power_w = self._extract_power(payload, self.cold_source_power_keys)
        fan_power_w = self._extract_power(payload, self.fan_power_keys)
        pump_power_w = self._extract_power(payload, self.pump_power_keys)

        energy_kwh = total_power_w * base.STEP / 3600.0 / 1000.0
        cold_source_energy_kwh = cold_source_power_w * base.STEP / 3600.0 / 1000.0
        fan_energy_kwh = fan_power_w * base.STEP / 3600.0 / 1000.0
        pump_energy_kwh = pump_power_w * base.STEP / 3600.0 / 1000.0

        price_features = base.get_price_features(
            time_s,
            self.price_times,
            self.price_values,
        )

        electricity_price = price_features["electricity_price"]
        electricity_cost = energy_kwh * electricity_price

        high_price_flag = price_features["high_price_flag"]
        time_to_peak_h = price_features["time_to_next_high_price_h"]

        high_price_cost_penalty = high_price_flag * electricity_cost

        # ----------------------------------------------------
        # Official comfort violation penalty
        # ----------------------------------------------------
        if occupied:
            comfort_penalty = (
                v3.W_OCC_HOT * hot_discomfort
                + v3.W_OCC_COLD * cold_discomfort
            )
        else:
            comfort_penalty = (
                v3.W_UNOCC_HOT * hot_discomfort
                + v3.W_UNOCC_COLD * cold_discomfort
            )

        # ----------------------------------------------------
        # Local strict penalties at official comfort boundary
        # ----------------------------------------------------
        zone_max_gt_26_penalty = 0.0
        zone_min_lt_20_penalty = 0.0

        if occupied:
            zone_max_gt_26_penalty = max(0.0, zone_max - 26.0) ** 2
            zone_min_lt_20_penalty = max(0.0, 20.0 - zone_min) ** 2

        # ----------------------------------------------------
        # New in 7-5: comfort buffer penalty
        # Yellow-light zone before formal violation.
        # It does not change evaluation boundary 20-26 C.
        # ----------------------------------------------------
        hot_buffer_penalty = 0.0
        cold_buffer_penalty = 0.0

        if occupied:
            hot_buffer_penalty = max(0.0, zone_max - HOT_BUFFER_START_C) ** 2
            cold_buffer_penalty = max(0.0, COLD_BUFFER_START_C - zone_min) ** 2

        # ----------------------------------------------------
        # Soft peak power constraint
        # ----------------------------------------------------
        peak_power_penalty = max(0.0, total_power_kw - v3.PEAK_POWER_LIMIT_KW) ** 2 / 1000.0

        # ----------------------------------------------------
        # Smoothness penalty
        # ----------------------------------------------------
        action_change = (sat_next - sat_prev) ** 2 + (chw_next - chw_prev) ** 2

        # ----------------------------------------------------
        # High-price setpoint shaping
        # Compared with 7-2, this is activated only when comfort margin is enough.
        # ----------------------------------------------------
        high_price_setpoint_penalty = 0.0

        if (
            high_price_flag == 1
            and zone_max < HIGH_PRICE_SAFE_ZONE_MAX_C
            and zone_min > HIGH_PRICE_SAFE_ZONE_MIN_C
        ):
            high_price_setpoint_penalty = (
                ((v3.SAT_MAX_C - sat_next) / (v3.SAT_MAX_C - v3.SAT_MIN_C)) ** 2
                + ((v3.CHW_MAX_C - chw_next) / (v3.CHW_MAX_C - v3.CHW_MIN_C)) ** 2
            )

        # ----------------------------------------------------
        # Low-price pre-cooling shaping
        # Keep same as 6-6 / 7-2.
        # ----------------------------------------------------
        low_price_precool_penalty = 0.0

        if high_price_flag == 0 and time_to_peak_h <= 4.0 and zone_avg > 22.5 and zone_min > 20.3:
            low_price_precool_penalty = (
                max(0.0, sat_next - 18.0) ** 2 / 4.0
                + max(0.0, chw_next - 14.0) ** 2 / 4.0
            )

        reward = -(
            v3.W_ELECTRICITY_COST * electricity_cost
            + v3.W_HIGH_PRICE_COST * high_price_cost_penalty
            + comfort_penalty
            + v3.W_OCC_ZONE_MAX_GT_26 * zone_max_gt_26_penalty
            + v3.W_OCC_ZONE_MIN_LT_20 * zone_min_lt_20_penalty
            + W_OCC_HOT_BUFFER * hot_buffer_penalty
            + W_OCC_COLD_BUFFER * cold_buffer_penalty
            + v3.W_PEAK_POWER * peak_power_penalty
            + v3.W_ACTION_CHANGE * action_change
            + v3.W_HIGH_PRICE_SETPOINT_SHAPING * high_price_setpoint_penalty
            + v3.W_LOW_PRICE_PRECOOL_SHAPING * low_price_precool_penalty
        )

        reward_terms = {
            "reward": reward,

            "energy_kWh": energy_kwh,
            "cold_source_energy_kWh": cold_source_energy_kwh,
            "fan_energy_kWh": fan_energy_kwh,
            "pump_energy_kWh": pump_energy_kwh,

            "total_hvac_power_W": total_power_w,
            "cold_source_power_W_sum": cold_source_power_w,
            "fan_power_W_sum": fan_power_w,
            "pump_power_W_sum": pump_power_w,

            "electricity_price": electricity_price,
            "electricity_cost": electricity_cost,
            "high_price_cost_penalty": high_price_cost_penalty,
            "high_price_flag": high_price_flag,
            "high_price_threshold": price_features["high_price_threshold"],
            "time_to_next_high_price_h": time_to_peak_h,
            "mean_price_24h": price_features["mean_price_24h"],
            "max_price_24h": price_features["max_price_24h"],

            "temp_discomfort_K2": total_discomfort,
            "hot_discomfort_K2": hot_discomfort,
            "cold_discomfort_K2": cold_discomfort,
            "comfort_violation": int(total_discomfort > 0),

            "zone_max_gt_26_penalty": zone_max_gt_26_penalty,
            "zone_min_lt_20_penalty": zone_min_lt_20_penalty,
            "hot_buffer_penalty": hot_buffer_penalty,
            "cold_buffer_penalty": cold_buffer_penalty,

            "peak_power_penalty": peak_power_penalty,
            "action_change": action_change,
            "high_price_setpoint_penalty": high_price_setpoint_penalty,
            "low_price_precool_penalty": low_price_precool_penalty,

            "occupied": int(occupied),
            "comfort_lower_C": lower_c,
            "comfort_upper_C": upper_c,
        }

        for idx, t in enumerate(zone_temps):
            d_hot = max(0.0, t - upper_c) ** 2
            d_cold = max(0.0, lower_c - t) ** 2
            reward_terms[f"zone_{idx+1}_discomfort"] = d_hot + d_cold
            reward_terms[f"zone_{idx+1}_violation"] = int((d_hot + d_cold) > 0)

        return reward, reward_terms


# ============================================================
# Environment factory
# ============================================================
def make_env():
    def _init():
        env = ComplexAirCostPPOEnvHistoryBuffer()
        env = Monitor(env, filename=str(MONITOR_FILE))
        return env

    return _init


# ============================================================
# Training
# ============================================================
def train_ppo_7_5():
    print("\n====================================================")
    print("Training 7-5 PPO + history + comfort buffer")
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
def summarize_eval_7_5(df):
    summary = v3.summarize_eval_cost_v3(df)
    summary["case"] = "ppo_complex_air_sat_chw_cost_7_5_history_buffer_200ep"

    total_steps = len(df)
    shield_steps = int(df["shield_applied"].sum())
    occupied_steps = int((df["occupied"] == 1).sum())
    occupied_shield_steps = int(((df["occupied"] == 1) & (df["shield_applied"] == 1)).sum())

    summary["algorithm"] = "PPO"
    summary["baseline"] = "7-2 history"
    summary["train_episodes"] = TRAIN_EPISODES
    summary["train_total_timesteps"] = TOTAL_TIMESTEPS

    summary["observation_dim"] = 36
    summary["action_dim"] = 2
    summary["history_steps"] = hist.HIST_STEPS
    summary["history_window_hours"] = hist.HIST_STEPS * base.STEP / 3600.0

    summary["hot_buffer_start_C"] = HOT_BUFFER_START_C
    summary["cold_buffer_start_C"] = COLD_BUFFER_START_C
    summary["W_OCC_HOT_BUFFER"] = W_OCC_HOT_BUFFER
    summary["W_OCC_COLD_BUFFER"] = W_OCC_COLD_BUFFER

    summary["total_steps"] = total_steps
    summary["shield_applied_count"] = shield_steps
    summary["shield_applied_ratio"] = shield_steps / total_steps if total_steps else np.nan

    summary["occupied_steps"] = occupied_steps
    summary["occupied_shield_applied_count"] = occupied_shield_steps
    summary["occupied_shield_applied_ratio"] = (
        occupied_shield_steps / occupied_steps if occupied_steps else np.nan
    )

    extra_cols = [
        "hot_buffer_penalty",
        "cold_buffer_penalty",
        "zone_avg_delta_1h_C",
        "zone_max_delta_1h_C",
        "zone_min_delta_1h_C",
        "power_delta_1h_kW",
        "power_mean_1h_kW",
        "sat_delta_last_C",
        "chw_delta_last_C",
    ]

    for col in extra_cols:
        if col in df.columns:
            summary[f"sum_{col}"] = df[col].sum()
            summary[f"mean_{col}"] = df[col].mean()
            summary[f"max_{col}"] = df[col].max()
            summary[f"min_{col}"] = df[col].min()

    return summary


# ============================================================
# Evaluation
# ============================================================
def evaluate_model_7_5(model, vec_env):
    print("\n====================================================")
    print("Evaluating 7-5 PPO + history + comfort buffer")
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
                f"hot_buf={info.get('hot_buffer_penalty', np.nan):.3f}, "
                f"cold_buf={info.get('cold_buffer_penalty', np.nan):.3f}, "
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
    summary = summarize_eval_7_5(df)

    df.to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(EVAL_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("7-5 PPO + history + comfort buffer evaluation finished.")
    print("Saved files:")
    print(EVAL_CSV)
    print(EVAL_SUMMARY_CSV)
    print(MODEL_NAME.with_suffix(".zip"))
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 340)
    print(summary.T)


# ============================================================
# Main
# ============================================================
def main():
    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    model, vec_env = train_ppo_7_5()

    save_learning_curve()

    evaluate_model_7_5(model, vec_env)


if __name__ == "__main__":
    main()