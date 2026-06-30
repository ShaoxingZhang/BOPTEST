from collections import deque
from pathlib import Path
import math

import numpy as np
import pandas as pd
import torch.nn as nn
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import train_complex_air_ppo_sat_chw as base


# ============================================================
# 8-2: PPO + historical features + unoccupied temperature drift
#
# Purpose:
#   Let RL truly learn:
#   - occupied period: maintain 20-26 C comfort
#   - unoccupied far from next occupancy: allow zone temperature drift up to 30 C
#   - recovery period before next occupancy: restore comfort before occupied starts
#
# Compared with 7-2:
#   - keep historical features
#   - add time_to_next_occupied_h
#   - dynamic action mapping by operation mode
#   - occupancy-aware shield
#   - reward emphasizes occupied comfort and unoccupied cost saving
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

TRAIN_EPISODES = 10
EPISODE_DAYS = 3
N_STEPS = EPISODE_DAYS * 24 * 4
TOTAL_TIMESTEPS = TRAIN_EPISODES * N_STEPS
STEP = base.STEP

base.MAX_STEPS = N_STEPS

MODEL_NAME = SCRIPT_DIR / "ppo_complex_air_8_2_unoccupied_drift"
EVAL_CSV = SCRIPT_DIR / "ppo_complex_air_8_2_unoccupied_drift_eval.csv"
EVAL_SUMMARY_CSV = SCRIPT_DIR / "ppo_complex_air_8_2_unoccupied_drift_eval_summary.csv"
MONITOR_FILE = SCRIPT_DIR / "ppo_complex_air_8_2_unoccupied_drift.monitor.csv"
LEARNING_CURVE_CSV = SCRIPT_DIR / "ppo_complex_air_8_2_unoccupied_drift_learning_curve.csv"


# ============================================================
# Historical features
# ============================================================
HIST_STEPS = 4  # 4 × 15min = 1 hour


# ============================================================
# Operation mode settings
# ============================================================
RECOVERY_HOURS = 2.5

# Occupied action range
SAT_OCC_MIN_C = 16.0
SAT_OCC_MAX_C = 20.0
CHW_OCC_MIN_C = 12.0
CHW_OCC_MAX_C = 15.0

# Unoccupied far action range: allow relaxed cooling
SAT_UNOCC_MIN_C = 20.0
SAT_UNOCC_MAX_C = 26.0
CHW_UNOCC_MIN_C = 15.0
CHW_UNOCC_MAX_C = 20.0

# Recovery range: between relaxed and normal control
SAT_REC_MIN_C = 16.0
SAT_REC_MAX_C = 22.0
CHW_REC_MIN_C = 12.0
CHW_REC_MAX_C = 18.0


# ============================================================
# Comfort / shield settings
# ============================================================
OCC_LOWER_C = 20.0
OCC_UPPER_C = 26.0

UNOCC_LOWER_C = 18.0
UNOCC_UPPER_C = 30.0

# Shield thresholds
OCC_HOT_SHIELD_C = 26.0
OCC_COLD_SHIELD_C = 20.0

UNOCC_HOT_SHIELD_C = 29.0
UNOCC_COLD_SHIELD_C = 18.0

RECOVERY_HOT_GUARD_C = 25.5
RECOVERY_STRONG_HOT_C = 26.0


# ============================================================
# Reward weights
# Keep main reward relatively simple.
# ============================================================
W_ELECTRICITY_COST = 1.0
W_HIGH_PRICE_COST = 0.5

W_OCC_HOT = 100.0
W_OCC_COLD = 100.0

W_UNOCC_HOT = 1.0
W_UNOCC_COLD = 1.0

W_RECOVERY_HOT = 40.0

W_ACTION_CHANGE = 0.05

# Small shaping: when unoccupied and far from next occupancy,
# encourage high SAT/CHW if zone temperature is still below 28.5 C.
W_UNOCC_RELAX_SHAPING = 0.8

# Soft peak power penalty
PEAK_POWER_LIMIT_KW = 1200.0
W_PEAK_POWER = 0.02


print("\n====================================================")
print("8-2: PPO + historical features + unoccupied temperature drift")
print("TRAIN_EPISODES =", TRAIN_EPISODES)
print("EPISODE_DAYS =", EPISODE_DAYS)
print("N_STEPS =", N_STEPS)
print("TOTAL_TIMESTEPS =", TOTAL_TIMESTEPS)
print("Occupied range: SAT 16-20 C, CHW 12-15 C")
print("Unoccupied far range: SAT 20-26 C, CHW 15-20 C")
print("Recovery range: SAT 16-22 C, CHW 12-18 C")
print("Occupied comfort: 20-26 C")
print("Unoccupied comfort: 18-30 C")
print("====================================================")


# ============================================================
# Utility
# ============================================================
def clip(x, lo, hi):
    return float(np.clip(x, lo, hi))


def scale_action_to_range(a, lo, hi):
    """
    Map action from [-1, 1] to [lo, hi].
    """
    a = float(np.clip(a, -1.0, 1.0))
    return lo + (a + 1.0) * 0.5 * (hi - lo)


def build_control_payload(ahu_sat_c, chw_supply_c):
    payload = {}

    for floor in base.FLOORS:
        act_key, u_key = base.AHU_SAT_KEYS[floor]
        payload[act_key] = 1
        payload[u_key] = base.c_to_k(ahu_sat_c)

    payload[base.CHW_SET_ACTIVATE] = 1
    payload[base.CHW_SET_U] = base.c_to_k(chw_supply_c)

    return payload


def get_time_to_next_occupied_h(time_s, max_search_days=7):
    """
    Search forward with 15-min resolution.
    Returns 0 if currently occupied.
    """
    if base.is_occupied_complex_air(time_s):
        return 0.0

    max_steps = max_search_days * 24 * 4
    for i in range(1, max_steps + 1):
        t = time_s + i * STEP
        if base.is_occupied_complex_air(t):
            return i * STEP / 3600.0

    return 999.0


def get_operation_mode(time_s):
    """
    Three modes:
      occupied
      recovery: unoccupied but next occupied period is close
      unoccupied_far: unoccupied and enough time before next occupied period
    """
    occupied = base.is_occupied_complex_air(time_s)
    t_next_occ_h = get_time_to_next_occupied_h(time_s)

    if occupied:
        return "occupied", t_next_occ_h

    if t_next_occ_h <= RECOVERY_HOURS:
        return "recovery", t_next_occ_h

    return "unoccupied_far", t_next_occ_h


# ============================================================
# Environment
# ============================================================
class ComplexAirUnoccupiedDriftEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        self.history = deque(maxlen=HIST_STEPS + 1)

        self.testid = base.select_testcase(max_retries=2)
        base.set_step(self.testid)
        base.set_scenario(self.testid)

        print("\nQuerying measurements metadata...")
        self.meas_meta = base.get_measurements_metadata(self.testid)

        print("\nInitializing once for key detection and price forecast...")
        first_payload = base.initialize_case(self.testid)

        self.zone_temp_keys = base.detect_zone_temperature_keys(self.meas_meta, first_payload)
        self.power_keys = base.detect_power_keys(self.meas_meta, first_payload)

        (
            self.cold_source_power_keys,
            self.fan_power_keys,
            self.pump_power_keys,
            self.other_power_keys,
        ) = base.classify_power_keys(self.power_keys)

        self.chw_supply_temp_keys, self.chw_return_temp_keys = base.detect_chw_temp_keys(self.meas_meta)

        self.price_times, self.price_values, self.use_boptest_price, self.price_point_name = base.prepare_price_series(
            testid=self.testid,
            start_time_s=first_payload["time"],
        )

        print("Detected zone temp keys:", len(self.zone_temp_keys))
        print("Detected power keys:", len(self.power_keys))
        print("Cold source power keys:", self.cold_source_power_keys)
        print("Fan power keys:", self.fan_power_keys)
        print("Pump power keys:", self.pump_power_keys)
        print("Price point:", self.price_point_name)

        self.current_sat_c = 18.0
        self.current_chw_c = 14.0
        self.step_count = 0
        self.payload = None

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Original 29 features + 7 history + 3 occupancy timing/mode features = 39
        low = np.array(
            [15.0] * 15
            + [
                -20.0,          # outdoor dry-bulb
                0.0,            # solar
                16.0,           # current SAT
                12.0,           # current CHW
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
            ]
            + [
                0.0,            # time_to_next_occupied_norm
                0.0,            # recovery flag
                0.0,            # unoccupied far flag
            ],
            dtype=np.float32,
        )

        high = np.array(
            [35.0] * 15
            + [
                45.0,           # outdoor dry-bulb
                1200.0,         # solar
                26.0,           # current SAT
                20.0,           # current CHW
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
                2.0,
                2.0,
                2.0,
                5.0,
                10.0,
                3.0,
                3.0,
            ]
            + [
                1.0,            # time_to_next_occupied_norm
                1.0,            # recovery flag
                1.0,            # unoccupied far flag
            ],
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    # ------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------
    def _extract_zone_temps(self, payload):
        temps = []
        for k in self.zone_temp_keys:
            if k in payload:
                temps.append(base.k_to_c(payload[k]))

        if len(temps) == 0:
            temps = [22.0] * 15

        return temps

    def _extract_power(self, payload, keys):
        return sum(float(base.safe_get(payload, k, 0.0)) for k in keys)

    def _extract_total_power_w(self, payload):
        return self._extract_power(payload, self.power_keys)

    # ------------------------------------------------------------
    # History features
    # ------------------------------------------------------------
    def _make_history_snapshot(self, payload):
        zone_temps = self._extract_zone_temps(payload)
        total_power_kw = self._extract_total_power_w(payload) / 1000.0

        return {
            "time_s": float(payload["time"]),
            "zone_avg_C": float(np.mean(zone_temps)),
            "zone_max_C": float(np.max(zone_temps)),
            "zone_min_C": float(np.min(zone_temps)),
            "power_kW": float(total_power_kw),
            "sat_C": float(self.current_sat_c),
            "chw_C": float(self.current_chw_c),
        }

    def _update_history(self, payload):
        snap = self._make_history_snapshot(payload)

        if len(self.history) == 0:
            for _ in range(HIST_STEPS + 1):
                self.history.append(snap)
            return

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
        prev = self.history[-2] if len(self.history) >= 2 else now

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

        features = np.array(
            [
                raw["zone_avg_delta_1h_C"] / 5.0,
                raw["zone_max_delta_1h_C"] / 5.0,
                raw["zone_min_delta_1h_C"] / 5.0,
                raw["power_delta_1h_kW"] / 2000.0,
                raw["power_mean_1h_kW"] / 2000.0,
                raw["sat_delta_last_C"] / 0.5,
                raw["chw_delta_last_C"] / 0.5,
            ],
            dtype=np.float32,
        )

        features = np.clip(
            features,
            np.array([-2.0, -2.0, -2.0, -5.0, 0.0, -3.0, -3.0], dtype=np.float32),
            np.array([2.0, 2.0, 2.0, 5.0, 10.0, 3.0, 3.0], dtype=np.float32),
        )

        return features.tolist()

    # ------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------
    def _get_obs(self, payload):
        zone_temps = self._extract_zone_temps(payload)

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
        mode, time_to_next_occupied_h = get_operation_mode(time_s)

        recovery_flag = 1.0 if mode == "recovery" else 0.0
        unoccupied_far_flag = 1.0 if mode == "unoccupied_far" else 0.0

        price_features = base.get_price_features(
            time_s,
            self.price_times,
            self.price_values,
        )

        self._update_history(payload)
        hist_features = self._get_history_features_norm()

        time_to_next_occupied_norm = min(time_to_next_occupied_h, 24.0) / 24.0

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
            + hist_features
            + [
                time_to_next_occupied_norm,
                recovery_flag,
                unoccupied_far_flag,
            ],
            dtype=np.float32,
        )

        return obs

    # ------------------------------------------------------------
    # Action mapping
    # ------------------------------------------------------------
    def _map_action_to_setpoints(self, action, payload):
        a_sat = float(np.asarray(action)[0])
        a_chw = float(np.asarray(action)[1])

        time_s = payload["time"]
        mode, time_to_next_occupied_h = get_operation_mode(time_s)

        if mode == "occupied":
            sat = scale_action_to_range(a_sat, SAT_OCC_MIN_C, SAT_OCC_MAX_C)
            chw = scale_action_to_range(a_chw, CHW_OCC_MIN_C, CHW_OCC_MAX_C)

        elif mode == "recovery":
            sat = scale_action_to_range(a_sat, SAT_REC_MIN_C, SAT_REC_MAX_C)
            chw = scale_action_to_range(a_chw, CHW_REC_MIN_C, CHW_REC_MAX_C)

        else:
            sat = scale_action_to_range(a_sat, SAT_UNOCC_MIN_C, SAT_UNOCC_MAX_C)
            chw = scale_action_to_range(a_chw, CHW_UNOCC_MIN_C, CHW_UNOCC_MAX_C)

        return sat, chw, mode, time_to_next_occupied_h

    # ------------------------------------------------------------
    # Occupancy-aware shield
    # ------------------------------------------------------------
    def _apply_shield(self, sat, chw, payload, mode, time_to_next_occupied_h):
        zone_temps = self._extract_zone_temps(payload)
        zone_max = max(zone_temps)
        zone_min = min(zone_temps)

        sat_prev = self.current_sat_c
        chw_prev = self.current_chw_c

        shield_applied = 0
        reasons = []

        if mode == "occupied":
            # Avoid further relaxation when too hot
            if zone_max > OCC_HOT_SHIELD_C and (sat > sat_prev or chw > chw_prev):
                sat = min(sat, sat_prev)
                chw = min(chw, chw_prev)
                shield_applied = 1
                reasons.append("occupied_block_warmer_action")

            if zone_max > 26.5:
                sat = min(sat, 17.0)
                chw = min(chw, 13.0)
                shield_applied = 1
                reasons.append("occupied_strong_hot_protection")

            # Avoid further cooling when too cold
            if zone_min < OCC_COLD_SHIELD_C and (sat < sat_prev or chw < chw_prev):
                sat = max(sat, sat_prev)
                chw = max(chw, chw_prev)
                shield_applied = 1
                reasons.append("occupied_block_colder_action")

            if zone_min < 19.5:
                sat = max(sat, 19.0)
                chw = max(chw, 14.5)
                shield_applied = 1
                reasons.append("occupied_strong_cold_protection")

            sat = clip(sat, SAT_OCC_MIN_C, SAT_OCC_MAX_C)
            chw = clip(chw, CHW_OCC_MIN_C, CHW_OCC_MAX_C)

        elif mode == "recovery":
            # Recovery period: start pulling temperature back before occupied period
            if zone_max > RECOVERY_HOT_GUARD_C:
                sat = min(sat, 18.0)
                chw = min(chw, 14.0)
                shield_applied = 1
                reasons.append("recovery_hot_guard")

            if zone_max > RECOVERY_STRONG_HOT_C:
                sat = min(sat, 17.0)
                chw = min(chw, 13.0)
                shield_applied = 1
                reasons.append("recovery_strong_hot_protection")

            if zone_min < 19.0:
                sat = max(sat, 20.0)
                chw = max(chw, 15.0)
                shield_applied = 1
                reasons.append("recovery_cold_protection")

            sat = clip(sat, SAT_REC_MIN_C, SAT_REC_MAX_C)
            chw = clip(chw, CHW_REC_MIN_C, CHW_REC_MAX_C)

        else:
            # Unoccupied far: allow drift, but not beyond 30 C upper bound
            if zone_max > UNOCC_HOT_SHIELD_C and (sat > sat_prev or chw > chw_prev):
                sat = min(sat, sat_prev)
                chw = min(chw, chw_prev)
                shield_applied = 1
                reasons.append("unoccupied_block_warmer_action")

            if zone_max > 29.5:
                sat = min(sat, 21.0)
                chw = min(chw, 16.0)
                shield_applied = 1
                reasons.append("unoccupied_strong_hot_protection")

            if zone_min < UNOCC_COLD_SHIELD_C and (sat < sat_prev or chw < chw_prev):
                sat = max(sat, sat_prev)
                chw = max(chw, chw_prev)
                shield_applied = 1
                reasons.append("unoccupied_block_colder_action")

            sat = clip(sat, SAT_UNOCC_MIN_C, SAT_UNOCC_MAX_C)
            chw = clip(chw, CHW_UNOCC_MIN_C, CHW_UNOCC_MAX_C)

        reason = "none" if len(reasons) == 0 else "|".join(reasons)
        return sat, chw, shield_applied, reason

    # ------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------
    def _calculate_reward(
        self,
        payload,
        sat_prev,
        sat_next,
        chw_prev,
        chw_next,
        mode,
        time_to_next_occupied_h,
        shield_applied,
        shield_reason,
    ):
        time_s = payload["time"]
        occupied = base.is_occupied_complex_air(time_s)

        zone_temps = self._extract_zone_temps(payload)
        zone_max = max(zone_temps)
        zone_min = min(zone_temps)
        zone_avg = float(np.mean(zone_temps))

        if occupied:
            lower_c = OCC_LOWER_C
            upper_c = OCC_UPPER_C
        else:
            lower_c = UNOCC_LOWER_C
            upper_c = UNOCC_UPPER_C

        hot_discomfort = sum(max(0.0, t - upper_c) ** 2 for t in zone_temps)
        cold_discomfort = sum(max(0.0, lower_c - t) ** 2 for t in zone_temps)
        total_discomfort = hot_discomfort + cold_discomfort

        total_power_w = self._extract_total_power_w(payload)
        total_power_kw = total_power_w / 1000.0

        cold_source_power_w = self._extract_power(payload, self.cold_source_power_keys)
        fan_power_w = self._extract_power(payload, self.fan_power_keys)
        pump_power_w = self._extract_power(payload, self.pump_power_keys)

        energy_kwh = total_power_w * STEP / 3600.0 / 1000.0
        cold_source_energy_kwh = cold_source_power_w * STEP / 3600.0 / 1000.0
        fan_energy_kwh = fan_power_w * STEP / 3600.0 / 1000.0
        pump_energy_kwh = pump_power_w * STEP / 3600.0 / 1000.0

        price_features = base.get_price_features(
            time_s,
            self.price_times,
            self.price_values,
        )

        electricity_price = price_features["electricity_price"]
        electricity_cost = energy_kwh * electricity_price
        high_price_flag = price_features["high_price_flag"]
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

        # Recovery penalty:
        # Even before occupied starts, if zone_max remains too high,
        # penalize it to encourage pre-restoration.
        recovery_penalty = 0.0
        if mode == "recovery":
            # More urgent when closer to occupied time
            urgency = max(0.0, (RECOVERY_HOURS - time_to_next_occupied_h) / RECOVERY_HOURS)
            recovery_penalty = (1.0 + urgency) * max(0.0, zone_max - RECOVERY_HOT_GUARD_C) ** 2

        # Action smoothness
        action_change = (sat_next - sat_prev) ** 2 + (chw_next - chw_prev) ** 2

        # Soft peak power
        peak_power_penalty = max(0.0, total_power_kw - PEAK_POWER_LIMIT_KW) ** 2 / 1000.0

        # Unoccupied relaxation shaping:
        # only when far from next occupied period and indoor temperature is not near 30 C.
        unoccupied_relax_penalty = 0.0
        if mode == "unoccupied_far" and zone_max < 28.5:
            unoccupied_relax_penalty = (
                ((SAT_UNOCC_MAX_C - sat_next) / (SAT_UNOCC_MAX_C - SAT_UNOCC_MIN_C)) ** 2
                + ((CHW_UNOCC_MAX_C - chw_next) / (CHW_UNOCC_MAX_C - CHW_UNOCC_MIN_C)) ** 2
            )

        reward = -(
            W_ELECTRICITY_COST * electricity_cost
            + W_HIGH_PRICE_COST * high_price_cost_penalty
            + comfort_penalty
            + W_RECOVERY_HOT * recovery_penalty
            + W_PEAK_POWER * peak_power_penalty
            + W_ACTION_CHANGE * action_change
            + W_UNOCC_RELAX_SHAPING * unoccupied_relax_penalty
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
            "time_to_next_high_price_h": price_features["time_to_next_high_price_h"],
            "mean_price_24h": price_features["mean_price_24h"],
            "max_price_24h": price_features["max_price_24h"],

            "temp_discomfort_K2": total_discomfort,
            "hot_discomfort_K2": hot_discomfort,
            "cold_discomfort_K2": cold_discomfort,
            "comfort_violation": int(total_discomfort > 0),

            "occupied": int(occupied),
            "operation_mode": mode,
            "time_to_next_occupied_h": time_to_next_occupied_h,

            "comfort_lower_C": lower_c,
            "comfort_upper_C": upper_c,

            "recovery_penalty": recovery_penalty,
            "peak_power_penalty": peak_power_penalty,
            "action_change": action_change,
            "unoccupied_relax_penalty": unoccupied_relax_penalty,

            "shield_applied": shield_applied,
            "shield_reason": shield_reason,

            "zone_temp_avg_C": zone_avg,
            "zone_temp_max_C": zone_max,
            "zone_temp_min_C": zone_min,
        }

        for idx, t in enumerate(zone_temps):
            d_hot = max(0.0, t - upper_c) ** 2
            d_cold = max(0.0, lower_c - t) ** 2
            reward_terms[f"zone_{idx+1}_temp_C"] = t
            reward_terms[f"zone_{idx+1}_discomfort"] = d_hot + d_cold
            reward_terms[f"zone_{idx+1}_violation"] = int((d_hot + d_cold) > 0)

        return reward, reward_terms

    # ------------------------------------------------------------
    # Info
    # ------------------------------------------------------------
    def _get_info(self, payload, reward_terms):
        time_s = payload["time"]
        hour = base.get_hour_of_day(time_s)
        dow = base.get_day_of_week(time_s)
        occupied = base.is_occupied_complex_air(time_s)
        mode, time_to_next_occupied_h = get_operation_mode(time_s)

        raw_hist = self._get_history_features_raw()

        chw_sup_temps_c = [
            base.k_to_c(payload[k])
            for k in self.chw_supply_temp_keys
            if k in payload
        ]
        chw_ret_temps_c = [
            base.k_to_c(payload[k])
            for k in self.chw_return_temp_keys
            if k in payload
        ]

        info = {
            "time_s": time_s,
            "day_of_week": dow,
            "hour_of_day": hour,
            "occupied": int(occupied),
            "operation_mode": mode,
            "time_to_next_occupied_h": time_to_next_occupied_h,

            "sat_setpoint_C": self.current_sat_c,
            "chw_supply_setpoint_C": self.current_chw_c,

            "measured_chw_supply_temp_C": np.nan if len(chw_sup_temps_c) == 0 else float(np.mean(chw_sup_temps_c)),
            "measured_chw_return_temp_C": np.nan if len(chw_ret_temps_c) == 0 else float(np.mean(chw_ret_temps_c)),

            "obs_dim": 39,
            "history_steps": HIST_STEPS,
            "history_window_hours": HIST_STEPS * STEP / 3600.0,
        }

        info.update(reward_terms)
        info.update(raw_hist)

        return info

    # ------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.step_count = 0
        self.current_sat_c = 18.0
        self.current_chw_c = 14.0
        self.history.clear()

        self.payload = base.initialize_case(self.testid)

        obs = self._get_obs(self.payload)

        dummy_reward_terms = {
            "reward": 0.0,
            "energy_kWh": 0.0,
            "electricity_cost": 0.0,
            "shield_applied": 0,
            "shield_reason": "reset",
        }

        info = self._get_info(self.payload, dummy_reward_terms)

        return obs, info

    def step(self, action):
        sat_prev = self.current_sat_c
        chw_prev = self.current_chw_c

        # Map action according to current mode
        sat_next, chw_next, mode, time_to_next_occupied_h = self._map_action_to_setpoints(
            action,
            self.payload,
        )

        # Occupancy-aware shield
        sat_next, chw_next, shield_applied, shield_reason = self._apply_shield(
            sat=sat_next,
            chw=chw_next,
            payload=self.payload,
            mode=mode,
            time_to_next_occupied_h=time_to_next_occupied_h,
        )

        control_payload = build_control_payload(sat_next, chw_next)

        # Update current setpoints before advance, so observation and history use the applied setpoints
        self.current_sat_c = sat_next
        self.current_chw_c = chw_next

        new_payload = base.advance_case(self.testid, control_payload)
        self.payload = new_payload

        reward, reward_terms = self._calculate_reward(
            payload=new_payload,
            sat_prev=sat_prev,
            sat_next=sat_next,
            chw_prev=chw_prev,
            chw_next=chw_next,
            mode=mode,
            time_to_next_occupied_h=time_to_next_occupied_h,
            shield_applied=shield_applied,
            shield_reason=shield_reason,
        )

        obs = self._get_obs(new_payload)
        info = self._get_info(new_payload, reward_terms)

        self.step_count += 1
        terminated = False
        truncated = self.step_count >= N_STEPS

        return obs, reward, terminated, truncated, info


# ============================================================
# Environment factory
# ============================================================
def make_env():
    def _init():
        env = ComplexAirUnoccupiedDriftEnv()
        env = Monitor(env, filename=str(MONITOR_FILE))
        return env

    return _init


# ============================================================
# Training
# ============================================================
def train_ppo_8_2():
    print("\n====================================================")
    print("Training 8-2 PPO unoccupied temperature drift")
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
        n_steps=N_STEPS,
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
def summarize_eval(df):
    g = df.copy()
    occ = g[g["occupied"] == 1]
    unocc = g[g["occupied"] == 0]
    high = g[g["high_price_flag"] == 1]
    non_high = g[g["high_price_flag"] == 0]

    total_energy = g["energy_kWh"].sum()
    total_cost = g["electricity_cost"].sum()

    summary = pd.DataFrame([{
        "case": "ppo_complex_air_8_2_unoccupied_drift",
        "train_episodes": TRAIN_EPISODES,
        "train_total_timesteps": TOTAL_TIMESTEPS,
        "episode_days": EPISODE_DAYS,

        "total_steps": len(g),
        "total_energy_kWh": total_energy,
        "total_electricity_cost": total_cost,

        "occupied_energy_kWh": occ["energy_kWh"].sum(),
        "unoccupied_energy_kWh": unocc["energy_kWh"].sum(),
        "occupied_electricity_cost": occ["electricity_cost"].sum(),
        "unoccupied_electricity_cost": unocc["electricity_cost"].sum(),

        "high_price_energy_kWh": high["energy_kWh"].sum(),
        "high_price_electricity_cost": high["electricity_cost"].sum(),
        "non_high_price_energy_kWh": non_high["energy_kWh"].sum(),
        "non_high_price_electricity_cost": non_high["electricity_cost"].sum(),

        "avg_effective_price": total_cost / total_energy if total_energy > 0 else np.nan,

        "total_cold_source_energy_kWh": g["cold_source_energy_kWh"].sum(),
        "total_fan_energy_kWh": g["fan_energy_kWh"].sum(),
        "total_pump_energy_kWh": g["pump_energy_kWh"].sum(),

        "total_discomfort": g["temp_discomfort_K2"].sum(),
        "occupied_discomfort": occ["temp_discomfort_K2"].sum(),
        "occupied_hot_discomfort": occ["hot_discomfort_K2"].sum(),
        "occupied_cold_discomfort": occ["cold_discomfort_K2"].sum(),
        "unoccupied_discomfort": unocc["temp_discomfort_K2"].sum(),

        "occupied_violation_hours": (occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0,
        "unoccupied_violation_hours": (unocc["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0,

        "occupied_max_zone_temp_C": occ["zone_temp_max_C"].max(),
        "occupied_min_zone_temp_C": occ["zone_temp_min_C"].min(),
        "unoccupied_max_zone_temp_C": unocc["zone_temp_max_C"].max(),
        "unoccupied_min_zone_temp_C": unocc["zone_temp_min_C"].min(),

        "occupied_mean_zone_temp_C": occ["zone_temp_avg_C"].mean(),
        "unoccupied_mean_zone_temp_C": unocc["zone_temp_avg_C"].mean(),

        "mean_sat_C": g["sat_setpoint_C"].mean(),
        "mean_chw_supply_setpoint_C": g["chw_supply_setpoint_C"].mean(),

        "mean_sat_occupied_C": occ["sat_setpoint_C"].mean(),
        "mean_chw_occupied_C": occ["chw_supply_setpoint_C"].mean(),
        "mean_sat_unoccupied_C": unocc["sat_setpoint_C"].mean(),
        "mean_chw_unoccupied_C": unocc["chw_supply_setpoint_C"].mean(),

        "mean_sat_high_price_C": high["sat_setpoint_C"].mean(),
        "mean_sat_non_high_price_C": non_high["sat_setpoint_C"].mean(),
        "mean_chw_high_price_C": high["chw_supply_setpoint_C"].mean(),
        "mean_chw_non_high_price_C": non_high["chw_supply_setpoint_C"].mean(),

        "shield_applied_count": int(g["shield_applied"].sum()),
        "shield_applied_ratio": g["shield_applied"].mean(),
        "occupied_shield_applied_count": int(occ["shield_applied"].sum()),
        "occupied_shield_applied_ratio": occ["shield_applied"].mean(),
        "unoccupied_shield_applied_count": int(unocc["shield_applied"].sum()),
        "unoccupied_shield_applied_ratio": unocc["shield_applied"].mean(),

        "mode_occupied_steps": int((g["operation_mode"] == "occupied").sum()),
        "mode_recovery_steps": int((g["operation_mode"] == "recovery").sum()),
        "mode_unoccupied_far_steps": int((g["operation_mode"] == "unoccupied_far").sum()),
    }])

    return summary


# ============================================================
# Evaluation
# ============================================================
def evaluate_model(model, vec_env):
    print("\n====================================================")
    print("Evaluating 8-2 PPO unoccupied temperature drift")
    print("====================================================")

    env = vec_env.envs[0]
    obs, info = env.reset()
    rows = []

    for i in range(N_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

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
                f"mode={info['operation_mode']}, "
                f"occ={info['occupied']}, "
                f"nextOcc={info['time_to_next_occupied_h']:.2f}h, "
                f"price={info['electricity_price']:.4f}, "
                f"SAT={info['sat_setpoint_C']:.2f}°C, "
                f"CHW={info['chw_supply_setpoint_C']:.2f}°C, "
                f"shield={info['shield_applied']}, "
                f"Tz_max={info['zone_temp_max_C']:.2f}°C, "
                f"Tz_min={info['zone_temp_min_C']:.2f}°C, "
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
    summary = summarize_eval(df)

    df.to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(EVAL_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("8-2 evaluation finished.")
    print("Saved files:")
    print(EVAL_CSV)
    print(EVAL_SUMMARY_CSV)
    print(MODEL_NAME.with_suffix(".zip"))
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 360)
    print(summary.T)


# ============================================================
# Main
# ============================================================
def main():
    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    model, vec_env = train_ppo_8_2()

    save_learning_curve()

    evaluate_model(model, vec_env)


if __name__ == "__main__":
    main()