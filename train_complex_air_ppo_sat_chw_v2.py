import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import train_complex_air_ppo_sat_chw as base


# ============================================================
# 6-4 settings
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent

TRAIN_EPISODES = 10
TOTAL_TIMESTEPS = TRAIN_EPISODES * base.MAX_STEPS

MODEL_NAME = SCRIPT_DIR / "ppo_complex_air_sat_chw_v2"
EVAL_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_v2_eval.csv"
EVAL_SUMMARY_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_v2_eval_summary.csv"

# Reward weights for improved PPO
W_PRICE_ENERGY = 1.0
W_HIGH_PRICE_ENERGY = 1.5

# Split comfort penalty into hot / cold penalties
W_OCC_HOT = 40.0
W_OCC_COLD = 80.0
W_UNOCC_HOT = 1.0
W_UNOCC_COLD = 2.0

# Encourage efficient setpoints when comfort is safe
W_SAFE_LOW_SAT_PENALTY = 0.8
W_SAFE_LOW_CHW_PENALTY = 0.8

# Smooth control
W_ACTION_CHANGE = 0.08

# Strong local penalties
W_OCC_ZONE_MIN_LT_20 = 30.0
W_OCC_ZONE_MAX_GT_26 = 20.0


# ============================================================
# Improved environment
# ============================================================
class ComplexAirSatChwEnvV2(base.ComplexAirSatChwEnv):
    """
    6-4 improved PPO environment.

    Compared with 6-3:
        - stronger overcooling protection
        - separated hot/cold discomfort penalty
        - slight bias toward high SAT + high CHW when comfort is safe
        - corrected 29-dimensional observation space
    """

    def __init__(self):
        super().__init__()

        # Force correct 29-dimensional observation space:
        # 15 zone temperatures + 14 other features = 29
        low = np.array(
            [15.0] * 15
            + [
                -20.0,                 # outdoor dry-bulb
                0.0,                   # solar
                base.SAT_MIN_C,        # current SAT
                base.CHW_MIN_C,        # current CHW
                0.0,                   # total power kW
                0.0,                   # occupied flag
                0.0,                   # current price norm
                0.0,                   # mean price 24h norm
                0.0,                   # max price 24h norm
                0.0,                   # price weight
                0.0,                   # time to next high price norm
                0.0,                   # high price flag
                -1.0,                  # sin hour
                -1.0,                  # cos hour
            ],
            dtype=np.float32,
        )

        high = np.array(
            [35.0] * 15
            + [
                45.0,                  # outdoor dry-bulb
                1200.0,                # solar
                base.SAT_MAX_C,        # current SAT
                base.CHW_MAX_C,        # current CHW
                10000.0,               # total power kW
                1.0,                   # occupied flag
                1.0,                   # current price norm
                1.0,                   # mean price 24h norm
                1.0,                   # max price 24h norm
                3.0,                   # price weight
                1.0,                   # time to next high price norm
                1.0,                   # high price flag
                1.0,                   # sin hour
                1.0,                   # cos hour
            ],
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def _apply_shield(self, proposed_sat, proposed_chw):
        """
        Stronger shield:
        - If occupied and too hot: force colder SAT/CHW.
        - If occupied and too cold: force warmer SAT/CHW.
        - This is stronger than 6-3 because 6-3 often triggered overcooling protection.
        """
        shield_applied = 0
        shield_reason = "none"

        sat_before = proposed_sat
        chw_before = proposed_chw

        sat_after = base.clip(proposed_sat, base.SAT_MIN_C, base.SAT_MAX_C)
        chw_after = base.clip(proposed_chw, base.CHW_MIN_C, base.CHW_MAX_C)

        if self.last_payload is None:
            return sat_after, chw_after, shield_applied, shield_reason, sat_before, chw_before

        time_s = self.last_payload["time"]
        occupied = base.is_occupied_complex_air(time_s)

        if not occupied:
            return sat_after, chw_after, shield_applied, shield_reason, sat_before, chw_before

        zone_temps = self._extract_zone_temps(self.last_payload)
        zone_max = max(zone_temps)
        zone_min = min(zone_temps)

        # Hot protection
        if zone_max > 26.7:
            sat_after = min(sat_after, self.current_sat_c - 1.0)
            chw_after = min(chw_after, self.current_chw_c - 1.0)
            shield_applied = 1
            shield_reason = "strong_hot_protection"

        elif zone_max > 26.3:
            sat_after = min(sat_after, self.current_sat_c - 0.5)
            chw_after = min(chw_after, self.current_chw_c - 0.5)
            shield_applied = 1
            shield_reason = "moderate_hot_protection"

        elif zone_max > 26.0:
            sat_after = min(sat_after, self.current_sat_c)
            chw_after = min(chw_after, self.current_chw_c)
            shield_applied = 1
            shield_reason = "block_warmer_action"

        # Stronger cold protection
        if zone_min < 19.8:
            sat_after = max(sat_after, self.current_sat_c + 1.0)
            chw_after = max(chw_after, self.current_chw_c + 1.0)
            shield_applied = 1
            shield_reason = "strong_cold_protection"

        elif zone_min < 20.2:
            sat_after = max(sat_after, self.current_sat_c)
            chw_after = max(chw_after, self.current_chw_c)
            shield_applied = 1
            shield_reason = "block_colder_action"

        sat_after = base.clip(sat_after, base.SAT_MIN_C, base.SAT_MAX_C)
        chw_after = base.clip(chw_after, base.CHW_MIN_C, base.CHW_MAX_C)

        return sat_after, chw_after, shield_applied, shield_reason, sat_before, chw_before

    def _calculate_reward(self, payload, sat_prev, sat_next, chw_prev, chw_next):
        time_s = payload["time"]
        occupied = base.is_occupied_complex_air(time_s)
        lower_c, upper_c = base.get_comfort_bounds(time_s)

        zone_temps = self._extract_zone_temps(payload)
        zone_max = max(zone_temps)
        zone_min = min(zone_temps)

        hot_discomfort = sum(max(0.0, t - upper_c) ** 2 for t in zone_temps)
        cold_discomfort = sum(max(0.0, lower_c - t) ** 2 for t in zone_temps)
        total_discomfort = hot_discomfort + cold_discomfort

        total_power_w = self._extract_total_power_w(payload)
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

        price_weight = price_features["price_weight"]
        high_price_flag = price_features["high_price_flag"]

        price_weighted_energy_penalty = energy_kwh * price_weight
        high_price_energy_penalty = high_price_flag * energy_kwh * price_weight

        if occupied:
            comfort_penalty = (
                W_OCC_HOT * hot_discomfort
                + W_OCC_COLD * cold_discomfort
            )
        else:
            comfort_penalty = (
                W_UNOCC_HOT * hot_discomfort
                + W_UNOCC_COLD * cold_discomfort
            )

        # Extra local occupied comfort penalties
        zone_min_lt_20_penalty = 0.0
        zone_max_gt_26_penalty = 0.0

        if occupied:
            zone_min_lt_20_penalty = max(0.0, 20.0 - zone_min) ** 2
            zone_max_gt_26_penalty = max(0.0, zone_max - 26.0) ** 2

        # Encourage high SAT + high CHW only when comfort is safe.
        # This prevents PPO from staying too cold for too long.
        safe_low_setpoint_penalty = 0.0

        if zone_max < 25.8 and zone_min > 20.2:
            safe_low_setpoint_penalty = (
                W_SAFE_LOW_SAT_PENALTY * ((base.SAT_MAX_C - sat_next) / (base.SAT_MAX_C - base.SAT_MIN_C)) ** 2
                + W_SAFE_LOW_CHW_PENALTY * ((base.CHW_MAX_C - chw_next) / (base.CHW_MAX_C - base.CHW_MIN_C)) ** 2
            )

        action_change = (sat_next - sat_prev) ** 2 + (chw_next - chw_prev) ** 2

        reward = -(
            W_PRICE_ENERGY * price_weighted_energy_penalty
            + W_HIGH_PRICE_ENERGY * high_price_energy_penalty
            + comfort_penalty
            + W_OCC_ZONE_MIN_LT_20 * zone_min_lt_20_penalty
            + W_OCC_ZONE_MAX_GT_26 * zone_max_gt_26_penalty
            + safe_low_setpoint_penalty
            + W_ACTION_CHANGE * action_change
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
            "price_weight": price_weight,
            "high_price_flag": high_price_flag,
            "high_price_threshold": price_features["high_price_threshold"],
            "time_to_next_high_price_h": price_features["time_to_next_high_price_h"],
            "mean_price_24h": price_features["mean_price_24h"],
            "max_price_24h": price_features["max_price_24h"],

            "temp_discomfort_K2": total_discomfort,
            "hot_discomfort_K2": hot_discomfort,
            "cold_discomfort_K2": cold_discomfort,
            "comfort_violation": int(total_discomfort > 0),

            "zone_min_lt_20_penalty": zone_min_lt_20_penalty,
            "zone_max_gt_26_penalty": zone_max_gt_26_penalty,
            "safe_low_setpoint_penalty": safe_low_setpoint_penalty,

            "action_change": action_change,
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
# Training and evaluation
# ============================================================
def make_env():
    def _init():
        env = ComplexAirSatChwEnvV2()
        return Monitor(env)

    return _init


def train_ppo_v2():
    print("\n====================================================")
    print("Training 6-4 PPO V2: Complex Air SAT + CHW")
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
    print(f"Saved model to {MODEL_NAME}.zip")

    return model, vec_env


def summarize_eval_v2(df):
    summary = base.summarize_eval(df)
    summary["case"] = "ppo_complex_air_sat_chw_v2"

    # Add hot/cold discomfort split
    if "hot_discomfort_K2" in df.columns:
        summary["occupied_hot_discomfort"] = df.loc[df["occupied"] == 1, "hot_discomfort_K2"].sum()
        summary["occupied_cold_discomfort"] = df.loc[df["occupied"] == 1, "cold_discomfort_K2"].sum()
        summary["unoccupied_hot_discomfort"] = df.loc[df["occupied"] == 0, "hot_discomfort_K2"].sum()
        summary["unoccupied_cold_discomfort"] = df.loc[df["occupied"] == 0, "cold_discomfort_K2"].sum()

    return summary


def evaluate_model_v2(model, vec_env):
    print("\n====================================================")
    print("Evaluating 6-4 PPO V2")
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
                f"reward={reward:.2f}"
            )

        if i > 0 and i % 96 == 0:
            pd.DataFrame(rows).to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")

        if terminated or truncated:
            print("Evaluation finished.")
            break

    df = pd.DataFrame(rows)
    summary = summarize_eval_v2(df)

    df.to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(EVAL_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("6-4 PPO V2 evaluation finished.")
    print("Saved files:")
    print(EVAL_CSV)
    print(EVAL_SUMMARY_CSV)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 280)
    print(summary.T)


def main():
    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    model, vec_env = train_ppo_v2()
    evaluate_model_v2(model, vec_env)


if __name__ == "__main__":
    main()