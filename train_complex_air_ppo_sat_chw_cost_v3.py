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
# 6-6 Cost-oriented PPO settings
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent

TRAIN_EPISODES = 10
TOTAL_TIMESTEPS = TRAIN_EPISODES * base.MAX_STEPS

MODEL_NAME = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v3"
EVAL_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v3_eval.csv"
EVAL_SUMMARY_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v3_eval_summary.csv"

# 6-5 found the useful region near SAT≈18, CHW≈12–14.
# 6-6 narrows the action space around this region.
SAT_MIN_C = 16.0
SAT_MAX_C = 20.0
SAT_INITIAL_C = 18.0

CHW_MIN_C = 12.0
CHW_MAX_C = 15.0
CHW_INITIAL_C = 14.0

MAX_SAT_DELTA_C = 0.5
MAX_CHW_DELTA_C = 0.5

# Reward weights: cost-oriented
W_ELECTRICITY_COST = 1.0
W_HIGH_PRICE_COST = 1.0

# Comfort penalties
W_OCC_HOT = 80.0
W_OCC_COLD = 100.0
W_UNOCC_HOT = 2.0
W_UNOCC_COLD = 2.0

# Peak power is not the main objective, only a soft constraint
PEAK_POWER_LIMIT_KW = 1200.0
W_PEAK_POWER = 0.02

# Control smoothness
W_ACTION_CHANGE = 0.10

# Price response shaping
W_HIGH_PRICE_SETPOINT_SHAPING = 3.0
W_LOW_PRICE_PRECOOL_SHAPING = 1.0

# Extra local comfort penalties
W_OCC_ZONE_MAX_GT_26 = 30.0
W_OCC_ZONE_MIN_LT_20 = 40.0


# ============================================================
# 6-6 Environment
# ============================================================
class ComplexAirCostPPOEnv(base.ComplexAirSatChwEnv):
    """
    6-6 Cost-oriented PPO.

    Main difference from 6-4:
        - objective changes from energy-oriented to bill/cost-oriented;
        - action range is narrowed around the 6-5 best region;
        - high-price periods encourage higher SAT/CHW;
        - low-price pre-peak periods allow mild pre-cooling;
        - power peak is tracked as a soft constraint, not the primary objective.
    """

    def __init__(self):
        super().__init__()

        self.current_sat_c = SAT_INITIAL_C
        self.current_chw_c = CHW_INITIAL_C

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Observation dimension = 15 zone temps + 14 other features = 29
        low = np.array(
            [15.0] * 15
            + [
                -20.0,        # outdoor dry-bulb
                0.0,          # solar
                SAT_MIN_C,    # current SAT
                CHW_MIN_C,    # current CHW
                0.0,          # total power kW
                0.0,          # occupied flag
                0.0,          # current price norm
                0.0,          # mean price 24h norm
                0.0,          # max price 24h norm
                0.0,          # price weight
                0.0,          # time to next high price norm
                0.0,          # high price flag
                -1.0,         # sin hour
                -1.0,         # cos hour
            ],
            dtype=np.float32,
        )

        high = np.array(
            [35.0] * 15
            + [
                45.0,         # outdoor dry-bulb
                1200.0,       # solar
                SAT_MAX_C,    # current SAT
                CHW_MAX_C,    # current CHW
                10000.0,      # total power kW
                1.0,          # occupied flag
                1.0,          # current price norm
                1.0,          # mean price 24h norm
                1.0,          # max price 24h norm
                3.0,          # price weight
                1.0,          # time to next high price norm
                1.0,          # high price flag
                1.0,          # sin hour
                1.0,          # cos hour
            ],
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_sat_c = SAT_INITIAL_C
        self.current_chw_c = CHW_INITIAL_C
        self.current_step = 0

        payload = base.initialize_case(self.testid)
        self.last_payload = payload

        obs = self._get_obs(payload)
        info = self._get_info(payload, reward_terms=None)

        return obs, info

    def step(self, action):
        action_arr = np.asarray(action).astype(float)

        action_sat = float(action_arr[0])
        action_chw = float(action_arr[1])

        sat_prev = self.current_sat_c
        chw_prev = self.current_chw_c

        proposed_sat = sat_prev + action_sat * MAX_SAT_DELTA_C
        proposed_chw = chw_prev + action_chw * MAX_CHW_DELTA_C

        proposed_sat = base.clip(proposed_sat, SAT_MIN_C, SAT_MAX_C)
        proposed_chw = base.clip(proposed_chw, CHW_MIN_C, CHW_MAX_C)

        (
            next_sat,
            next_chw,
            shield_applied,
            shield_reason,
            sat_before_shield,
            chw_before_shield,
        ) = self._apply_shield(proposed_sat, proposed_chw)

        control_payload = self._build_control_payload(next_sat, next_chw)
        payload = base.advance_case(self.testid, control_payload)

        reward, reward_terms = self._calculate_reward(
            payload=payload,
            sat_prev=sat_prev,
            sat_next=next_sat,
            chw_prev=chw_prev,
            chw_next=next_chw,
        )

        self.current_sat_c = next_sat
        self.current_chw_c = next_chw
        self.current_step += 1
        self.last_payload = payload

        obs = self._get_obs(payload)

        terminated = False
        truncated = self.current_step >= base.MAX_STEPS

        info = self._get_info(payload, reward_terms)
        info["action_sat_raw"] = action_sat
        info["action_chw_raw"] = action_chw
        info["sat_before_shield_C"] = sat_before_shield
        info["chw_before_shield_C"] = chw_before_shield
        info["sat_setpoint_C"] = next_sat
        info["chw_supply_setpoint_C"] = next_chw
        info["shield_applied"] = shield_applied
        info["shield_reason"] = shield_reason

        return obs, reward, terminated, truncated, info

    def _build_control_payload(self, sat_c, chw_c):
        payload = {}

        for floor in base.FLOORS:
            act_key, u_key = base.AHU_SAT_KEYS[floor]
            payload[act_key] = 1
            payload[u_key] = base.c_to_k(sat_c)

        payload[base.CHW_SET_ACTIVATE] = 1
        payload[base.CHW_SET_U] = base.c_to_k(chw_c)

        return payload

    def _get_obs(self, payload):
        zone_temps = self._extract_zone_temps(payload)

        if len(zone_temps) < 15:
            zone_temps = zone_temps + [np.mean(zone_temps)] * (15 - len(zone_temps))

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
            ],
            dtype=np.float32,
        )

        return obs

    def _apply_shield(self, proposed_sat, proposed_chw):
        """
        Safety shield:
        - prevents overheating during occupied periods;
        - prevents overcooling during occupied periods;
        - keeps actions within the 6-6 operating range.
        """
        shield_applied = 0
        shield_reason = "none"

        sat_before = proposed_sat
        chw_before = proposed_chw

        sat_after = base.clip(proposed_sat, SAT_MIN_C, SAT_MAX_C)
        chw_after = base.clip(proposed_chw, CHW_MIN_C, CHW_MAX_C)

        if self.last_payload is None:
            return sat_after, chw_after, shield_applied, shield_reason, sat_before, chw_before

        time_s = self.last_payload["time"]

        if not base.is_occupied_complex_air(time_s):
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

        # Cold protection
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

        sat_after = base.clip(sat_after, SAT_MIN_C, SAT_MAX_C)
        chw_after = base.clip(chw_after, CHW_MIN_C, CHW_MAX_C)

        return sat_after, chw_after, shield_applied, shield_reason, sat_before, chw_before

    def _calculate_reward(self, payload, sat_prev, sat_next, chw_prev, chw_next):
        """
        6-6 reward is rewritten as bill/cost-oriented reward.

        reward = -(
            electricity cost
            + high-price cost penalty
            + comfort violation penalty
            + soft peak-power penalty
            + action smoothness penalty
            + price-response shaping
        )
        """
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

        # Extra local comfort penalty
        zone_max_gt_26_penalty = 0.0
        zone_min_lt_20_penalty = 0.0

        if occupied:
            zone_max_gt_26_penalty = max(0.0, zone_max - 26.0) ** 2
            zone_min_lt_20_penalty = max(0.0, 20.0 - zone_min) ** 2

        # Soft peak power constraint
        peak_power_penalty = max(0.0, total_power_kw - PEAK_POWER_LIMIT_KW) ** 2 / 1000.0

        # Smoothness
        action_change = (sat_next - sat_prev) ** 2 + (chw_next - chw_prev) ** 2

        # Price response shaping
        # 1) High-price and comfort-safe: prefer high SAT/CHW to reduce expensive cooling.
        high_price_setpoint_penalty = 0.0
        if high_price_flag == 1 and zone_max < 25.9 and zone_min > 20.1:
            high_price_setpoint_penalty = (
                ((SAT_MAX_C - sat_next) / (SAT_MAX_C - SAT_MIN_C)) ** 2
                + ((CHW_MAX_C - chw_next) / (CHW_MAX_C - CHW_MIN_C)) ** 2
            )

        # 2) Low/normal price before high-price period: allow mild pre-cooling.
        # It does not force aggressive pre-cooling; it only discourages staying too high
        # when future high-price period is coming and there is enough comfort margin.
        low_price_precool_penalty = 0.0
        if high_price_flag == 0 and time_to_peak_h <= 4.0 and zone_avg > 22.5 and zone_min > 20.3:
            low_price_precool_penalty = (
                max(0.0, sat_next - 18.0) ** 2 / 4.0
                + max(0.0, chw_next - 14.0) ** 2 / 4.0
            )

        reward = -(
            W_ELECTRICITY_COST * electricity_cost
            + W_HIGH_PRICE_COST * high_price_cost_penalty
            + comfort_penalty
            + W_OCC_ZONE_MAX_GT_26 * zone_max_gt_26_penalty
            + W_OCC_ZONE_MIN_LT_20 * zone_min_lt_20_penalty
            + W_PEAK_POWER * peak_power_penalty
            + W_ACTION_CHANGE * action_change
            + W_HIGH_PRICE_SETPOINT_SHAPING * high_price_setpoint_penalty
            + W_LOW_PRICE_PRECOOL_SHAPING * low_price_precool_penalty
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
# Training and evaluation
# ============================================================
def make_env():
    def _init():
        env = ComplexAirCostPPOEnv()
        return Monitor(env)

    return _init


def train_ppo_cost_v3():
    print("\n====================================================")
    print("Training 6-6 Cost-oriented PPO: Complex Air SAT + CHW")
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


def summarize_eval_cost_v3(df):
    high = df[df["high_price_flag"] == 1]
    low = df[df["high_price_flag"] == 0]
    occ = df[df["occupied"] == 1]
    unocc = df[df["occupied"] == 0]

    summary = {
        "case": "ppo_complex_air_sat_chw_cost_v3",

        "total_reward": df["reward"].sum(),
        "mean_reward": df["reward"].mean(),

        "total_energy_kWh": df["energy_kWh"].sum(),
        "occupied_energy_kWh": occ["energy_kWh"].sum(),
        "unoccupied_energy_kWh": unocc["energy_kWh"].sum(),
        "high_price_energy_kWh": high["energy_kWh"].sum(),
        "non_high_price_energy_kWh": low["energy_kWh"].sum(),

        "total_electricity_cost": df["electricity_cost"].sum(),
        "occupied_electricity_cost": occ["electricity_cost"].sum(),
        "unoccupied_electricity_cost": unocc["electricity_cost"].sum(),
        "high_price_electricity_cost": high["electricity_cost"].sum(),
        "non_high_price_electricity_cost": low["electricity_cost"].sum(),

        "total_cold_source_energy_kWh": df["cold_source_energy_kWh"].sum(),
        "total_fan_energy_kWh": df["fan_energy_kWh"].sum(),
        "total_pump_energy_kWh": df["pump_energy_kWh"].sum(),

        "total_discomfort": df["temp_discomfort_K2"].sum(),
        "occupied_discomfort": occ["temp_discomfort_K2"].sum(),
        "unoccupied_discomfort": unocc["temp_discomfort_K2"].sum(),

        "occupied_hot_discomfort": occ["hot_discomfort_K2"].sum(),
        "occupied_cold_discomfort": occ["cold_discomfort_K2"].sum(),
        "unoccupied_hot_discomfort": unocc["hot_discomfort_K2"].sum(),
        "unoccupied_cold_discomfort": unocc["cold_discomfort_K2"].sum(),

        "occupied_violation_hours": (occ["temp_discomfort_K2"] > 0).sum() * base.STEP / 3600,
        "unoccupied_violation_hours": (unocc["temp_discomfort_K2"] > 0).sum() * base.STEP / 3600,

        "occupied_max_zone_temp_C": occ["zone_temp_max_C"].max(),
        "unoccupied_max_zone_temp_C": unocc["zone_temp_max_C"].max(),
        "all_day_max_zone_temp_C": df["zone_temp_max_C"].max(),

        "occupied_min_zone_temp_C": occ["zone_temp_min_C"].min(),
        "unoccupied_min_zone_temp_C": unocc["zone_temp_min_C"].min(),
        "all_day_min_zone_temp_C": df["zone_temp_min_C"].min(),

        "occupied_mean_zone_temp_C": occ["zone_temp_avg_C"].mean(),
        "unoccupied_mean_zone_temp_C": unocc["zone_temp_avg_C"].mean(),

        "mean_sat_C": df["sat_setpoint_C"].mean(),
        "min_sat_C": df["sat_setpoint_C"].min(),
        "max_sat_C": df["sat_setpoint_C"].max(),

        "mean_chw_supply_setpoint_C": df["chw_supply_setpoint_C"].mean(),
        "min_chw_supply_setpoint_C": df["chw_supply_setpoint_C"].min(),
        "max_chw_supply_setpoint_C": df["chw_supply_setpoint_C"].max(),

        "mean_sat_high_price_C": high["sat_setpoint_C"].mean() if len(high) else np.nan,
        "mean_sat_non_high_price_C": low["sat_setpoint_C"].mean() if len(low) else np.nan,

        "mean_chw_high_price_C": high["chw_supply_setpoint_C"].mean() if len(high) else np.nan,
        "mean_chw_non_high_price_C": low["chw_supply_setpoint_C"].mean() if len(low) else np.nan,

        "mean_power_high_price_W": high["total_hvac_power_W"].mean() if len(high) else np.nan,
        "mean_power_non_high_price_W": low["total_hvac_power_W"].mean() if len(low) else np.nan,

        "max_total_hvac_power_W": df["total_hvac_power_W"].max(),
        "max_high_price_power_W": high["total_hvac_power_W"].max() if len(high) else np.nan,

        "avg_electricity_price": df["electricity_price"].mean(),
        "max_electricity_price": df["electricity_price"].max(),
        "min_electricity_price": df["electricity_price"].min(),

        "shield_applied_count": df["shield_applied"].sum(),
        "shield_applied_hours": df["shield_applied"].sum() * base.STEP / 3600,

        "high_price_setpoint_penalty_sum": df["high_price_setpoint_penalty"].sum(),
        "low_price_precool_penalty_sum": df["low_price_precool_penalty"].sum(),

        "use_boptest_price": df["use_boptest_price"].max(),
        "price_point_name": df["price_point_name"].iloc[0],
    }

    shield_counts = df["shield_reason"].value_counts().to_dict()
    for reason, count in shield_counts.items():
        summary[f"shield_count_{reason}"] = count

    return pd.DataFrame([summary])


def evaluate_model_cost_v3(model, vec_env):
    print("\n====================================================")
    print("Evaluating 6-6 Cost-oriented PPO")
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
    summary = summarize_eval_cost_v3(df)

    df.to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(EVAL_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("6-6 Cost-oriented PPO evaluation finished.")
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

    model, vec_env = train_ppo_cost_v3()
    evaluate_model_cost_v3(model, vec_env)


if __name__ == "__main__":
    main()