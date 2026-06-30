import time
import math
from pathlib import Path

import requests
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv


# ============================================================
# Basic settings
# ============================================================
BASE_URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_air"

START_TIME = 16887600

STEP = 900          # 15 min
WARMUP = 604800     # 7 days
N_DAYS = 5
MAX_STEPS = N_DAYS * 24 * 4

# Dynamic electricity price scenario
PRICE_SCENARIO = "dynamic"
FALLBACK_CONSTANT_PRICE = 0.094

# Future electricity price horizon
FUTURE_PRICE_HOURS = 24
FUTURE_PRICE_STEPS = int(FUTURE_PRICE_HOURS * 3600 / STEP)  # 96

# Occupancy schedule
OCC_START_HOUR = 8
OCC_END_HOUR = 18

# Comfort evaluation bounds
OCC_COMFORT_LOWER_C = 20.0
OCC_COMFORT_UPPER_C = 26.0

UNOCC_COMFORT_LOWER_C = 18.0
UNOCC_COMFORT_UPPER_C = 30.0

# Heating setpoints
OCC_ZONE_HEATING_SETPOINT_C = 20.0
UNOCC_ZONE_HEATING_SETPOINT_C = 18.0

# Cooling setpoint action ranges
OCC_COOL_SP_MIN_C = 24.5
OCC_COOL_SP_MAX_C = 27.5

UNOCC_COOL_SP_MIN_C = 26.0
UNOCC_COOL_SP_MAX_C = 30.0

COOL_SP_INITIAL_C = 26.0
MAX_COOL_SP_DELTA_C = 0.5

# AHU supply air temperature action range
SAT_MIN_C = 12.0
SAT_MAX_C = 18.0
SAT_INITIAL_C = 14.0
MAX_SAT_DELTA_C = 0.5

# Shield thresholds, occupied period only
SHIELD_BLOCK_INCREASE_TEMP_C = 26.0
SHIELD_FORCE_DECREASE_TEMP_C = 26.5
SHIELD_STRONG_DECREASE_TEMP_C = 27.0

SHIELD_BLOCK_OVERCOOL_TEMP_C = 20.0
SHIELD_FORCE_WARMER_TEMP_C = 19.5

# Reward weights
W_PRICE_ENERGY = 1.0
W_PEAK_ENERGY = 3.0
W_OCC_DISCOMFORT = 10.0
W_UNOCC_DISCOMFORT = 1.0
W_ACTION_CHANGE = 0.05
W_LOW_SAT = 0.00
W_LOW_COOL_SP = 0.00

# Training settings
TRAIN_EPISODES = 10
TOTAL_TIMESTEPS = TRAIN_EPISODES * MAX_STEPS

MODEL_NAME = "ppo_simple_air_price24h_2action_shield"
EVAL_CSV = "ppo_simple_air_price24h_2action_shield_eval.csv"
EVAL_SUMMARY_CSV = "ppo_simple_air_price24h_2action_shield_eval_summary.csv"

ZONE_KEYS = ["Cor", "Eas", "Nor", "Sou", "Wes"]

SESSION = requests.Session()
SESSION.trust_env = False


# ============================================================
# Helper functions
# ============================================================
def k_to_c(x):
    return x - 273.15


def c_to_k(x):
    return x + 273.15


def clip(x, lower, upper):
    return max(lower, min(upper, x))


def wait_api_ready(timeout_s=60):
    print("Waiting for BOPTEST API...")

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            r = SESSION.get(f"{BASE_URL}/testcases", timeout=5)
            if r.status_code == 200:
                print("BOPTEST API is ready.")
                return True
        except Exception:
            pass

        time.sleep(3)

    return False


def safe_get(payload, key, default=0.0):
    return payload[key] if key in payload else default


def get_hour_of_day(time_s):
    return (time_s % 86400) / 3600.0


def is_occupied(time_s):
    hour = get_hour_of_day(time_s)
    return OCC_START_HOUR <= hour < OCC_END_HOUR


def get_comfort_bounds(time_s):
    if is_occupied(time_s):
        return OCC_COMFORT_LOWER_C, OCC_COMFORT_UPPER_C
    return UNOCC_COMFORT_LOWER_C, UNOCC_COMFORT_UPPER_C


def get_heating_setpoint(time_s):
    if is_occupied(time_s):
        return OCC_ZONE_HEATING_SETPOINT_C
    return UNOCC_ZONE_HEATING_SETPOINT_C


def get_cooling_sp_bounds(time_s):
    if is_occupied(time_s):
        return OCC_COOL_SP_MIN_C, OCC_COOL_SP_MAX_C
    return UNOCC_COOL_SP_MIN_C, UNOCC_COOL_SP_MAX_C


def calc_zone_discomforts(zone_temps_c, lower_c, upper_c):
    zone_discomforts = {}

    for zone_name, t in zip(ZONE_KEYS, zone_temps_c):
        discomfort = 0.0
        discomfort += max(0.0, t - upper_c) ** 2
        discomfort += max(0.0, lower_c - t) ** 2
        zone_discomforts[zone_name] = discomfort

    return zone_discomforts


def calc_total_discomfort(zone_temps_c, lower_c, upper_c):
    zone_discomforts = calc_zone_discomforts(zone_temps_c, lower_c, upper_c)
    return sum(zone_discomforts.values()), zone_discomforts


def synthetic_tou_price(time_s):
    hour = get_hour_of_day(time_s)

    if 14 <= hour < 19:
        return 0.20
    elif 8 <= hour < 14 or 19 <= hour < 22:
        return 0.10
    else:
        return 0.05


# ============================================================
# Gym environment: PPO + shield + 24h price + two actions
# ============================================================
class SimpleAirPrice24hTwoActionShieldEnv(gym.Env):
    """
    Two-action PPO environment.

    Action:
        action[0] in [-1, 1] -> AHU SAT increment, max ±0.5°C
        action[1] in [-1, 1] -> zone cooling setpoint increment, max ±0.5°C

    Controlled variables:
        hvac_oveAhu_TSupSet_u
        hvac_oveZonSup*_TZonCooSet_u

    Price information:
        current price
        future 24h price vector, 96 points
        future 24h price statistics
        time to next high-price period
        high-price flag

    Shield:
        Occupied only.
        Hot-zone protection:
            high zone temperature blocks/forces lower SAT and lower cooling setpoint.
        Overcooling protection:
            low zone temperature blocks/forces warmer SAT and higher cooling setpoint.
    """

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        self.testid = None
        self.current_sat_c = SAT_INITIAL_C
        self.current_cooling_sp_c = COOL_SP_INITIAL_C
        self.current_step = 0
        self.last_payload = None

        self.price_point_name = None
        self.price_times = None
        self.price_values = None
        self.price_norm_denom = 1.0
        self.high_price_threshold = 0.15
        self.use_boptest_price = False

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Base observation:
        # 5 zone temps
        # outdoor dry, outdoor wet, solar
        # current SAT, current cooling setpoint, AHU flow, total HVAC power
        # occupied flag
        # price features: current, mean24, max24, price_weight, time_to_peak, high_flag
        # sin hour, cos hour
        # future 24h price vector, 96 points
        base_low = [
            15, 15, 15, 15, 15,
            -20, -20, 0,
            SAT_MIN_C, OCC_COOL_SP_MIN_C, 0, 0,
            0,
            0, 0, 0, 0, 0, 0,
            -1, -1,
        ]

        base_high = [
            35, 35, 35, 35, 35,
            45, 35, 1200,
            SAT_MAX_C, UNOCC_COOL_SP_MAX_C, 20, 200,
            1,
            1, 1, 1, 3, 1, 1,
            1, 1,
        ]

        low = np.array(base_low + [0.0] * FUTURE_PRICE_STEPS, dtype=np.float32)
        high = np.array(base_high + [1.0] * FUTURE_PRICE_STEPS, dtype=np.float32)

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self._select_testcase()
        self._set_step()
        self._set_scenario()
        self._select_price_point()

    # --------------------------------------------------------
    # BOPTEST API
    # --------------------------------------------------------
    def _select_testcase(self):
        print(f"\nSelecting testcase: {TESTCASE}")

        last_error = None

        for attempt in range(1, 3):
            try:
                print(f"Select attempt {attempt}/2")

                r = SESSION.post(
                    f"{BASE_URL}/testcases/{TESTCASE}/select",
                    timeout=300,
                )

                print("Select response:", r.text[:300])
                r.raise_for_status()

                self.testid = r.json()["testid"]
                print("Selected testid:", self.testid)
                return

            except Exception as e:
                last_error = e
                print(f"Select failed: {e}")
                print("Waiting 20 seconds before retry...")
                time.sleep(20)

        raise RuntimeError(f"Failed to select testcase after retries: {last_error}")

    def _set_step(self):
        r = SESSION.put(
            f"{BASE_URL}/step/{self.testid}",
            json={"step": STEP},
            timeout=60,
        )

        print("Step response:", r.text[:250])
        r.raise_for_status()

    def _set_scenario(self):
        print(f"\nSetting electricity price scenario: {PRICE_SCENARIO}")

        scenario_payloads = [
            {"electricity_price": PRICE_SCENARIO},
            {"electricity_price": PRICE_SCENARIO, "time_period": "custom"},
        ]

        for payload in scenario_payloads:
            try:
                r = SESSION.put(
                    f"{BASE_URL}/scenario/{self.testid}",
                    json=payload,
                    timeout=120,
                )

                print("Scenario response:", r.text[:300])

                if r.status_code == 200:
                    data = r.json()
                    if data.get("status", 200) == 200:
                        print("Scenario set successfully or accepted.")
                        return

            except Exception as e:
                print(f"Scenario setting attempt failed: {e}")

        print("Warning: scenario endpoint did not confirm success. Continuing anyway.")

    def _select_price_point(self):
        print("\nSearching for price forecast points...")

        try:
            r = SESSION.get(
                f"{BASE_URL}/forecast_points/{self.testid}",
                timeout=120,
            )
            print("Forecast points response:", r.text[:500])
            r.raise_for_status()

            data = r.json()
            payload = data.get("payload", data)

            if isinstance(payload, dict):
                point_names = list(payload.keys())
            elif isinstance(payload, list):
                point_names = payload
            else:
                point_names = []

            price_candidates = [
                p for p in point_names
                if "price" in str(p).lower()
                and "electric" in str(p).lower()
            ]

            print("Price candidates:", price_candidates)

            preferred = [
                "PriceElectricPowerDynamic",
                "PriceElectricPower",
                "PriceElectricPowerHighlyDynamic",
                "PriceElectricPowerConstant",
            ]

            for p in preferred:
                if p in price_candidates:
                    self.price_point_name = p
                    print("Selected price point:", self.price_point_name)
                    return

            if price_candidates:
                self.price_point_name = price_candidates[0]
                print("Selected price point:", self.price_point_name)
                return

        except Exception as e:
            print(f"Could not retrieve forecast points: {e}")

        self.price_point_name = None
        print("Warning: no BOPTEST price point found. Will use fallback price profile.")

    def _initialize(self):
        r = SESSION.put(
            f"{BASE_URL}/initialize/{self.testid}",
            json={
                "start_time": START_TIME,
                "warmup_period": WARMUP,
            },
            timeout=300,
        )

        print("Initialize response:", r.text[:250])
        r.raise_for_status()

        data = r.json()
        if data.get("status") != 200:
            raise RuntimeError(f"Initialize failed: {data}")

        payload = data["payload"]

        self._prepare_price_series(payload["time"])

        return payload

    def _advance(self, sat_sp_c, cooling_sp_c, current_time_s):
        payload = self._build_control_payload(sat_sp_c, cooling_sp_c, current_time_s)

        r = SESSION.post(
            f"{BASE_URL}/advance/{self.testid}",
            json=payload,
            timeout=180,
        )

        r.raise_for_status()

        data = r.json()
        if data.get("status") != 200:
            raise RuntimeError(f"Advance failed: {data}")

        return data["payload"]

    def _prepare_price_series(self, start_time_s):
        horizon = MAX_STEPS * STEP + FUTURE_PRICE_HOURS * 3600 + 3600
        interval = STEP

        times = np.arange(
            start_time_s,
            start_time_s + horizon + interval,
            interval,
            dtype=float,
        )

        self.price_times = times
        self.price_values = np.array([synthetic_tou_price(t) for t in times], dtype=float)
        self.use_boptest_price = False

        if self.price_point_name is None:
            self._finalize_price_stats()
            print("Using fallback price profile.")
            return

        print(f"\nRetrieving BOPTEST price forecast: {self.price_point_name}")

        forecast_payload = {
            "point_names": [self.price_point_name],
            "horizon": horizon,
            "interval": interval,
        }

        responses = []

        try:
            r = SESSION.put(
                f"{BASE_URL}/forecast/{self.testid}",
                json=forecast_payload,
                timeout=180,
            )
            responses.append(r)
        except Exception as e:
            print(f"Forecast JSON request failed: {e}")

        try:
            r = SESSION.put(
                f"{BASE_URL}/forecast/{self.testid}",
                data=forecast_payload,
                timeout=180,
            )
            responses.append(r)
        except Exception as e:
            print(f"Forecast form request failed: {e}")

        for r in responses:
            try:
                print("Forecast response:", r.text[:500])

                if r.status_code != 200:
                    continue

                data = r.json()
                payload = data.get("payload", data)

                if not isinstance(payload, dict):
                    continue

                if self.price_point_name not in payload:
                    continue

                values = payload[self.price_point_name]

                if "time" in payload:
                    forecast_times = np.array(payload["time"], dtype=float)
                else:
                    forecast_times = times[:len(values)]

                values = np.array(values, dtype=float)

                if len(values) < FUTURE_PRICE_STEPS:
                    continue

                self.price_times = forecast_times
                self.price_values = values
                self.use_boptest_price = True
                self._finalize_price_stats()

                print(
                    f"Using BOPTEST price forecast. "
                    f"min={values.min():.4f}, max={values.max():.4f}, "
                    f"mean={values.mean():.4f}, high_threshold={self.high_price_threshold:.4f}"
                )
                return

            except Exception as e:
                print(f"Could not parse forecast response: {e}")

        self._finalize_price_stats()
        print("Warning: BOPTEST price forecast unavailable. Using fallback price profile.")

    def _finalize_price_stats(self):
        values = np.array(self.price_values, dtype=float)
        values = values[np.isfinite(values)]

        if len(values) == 0:
            self.price_norm_denom = FALLBACK_CONSTANT_PRICE
            self.high_price_threshold = 0.15
            return

        self.price_norm_denom = max(float(np.max(values)), 1e-6)

        p75 = float(np.quantile(values, 0.75))
        if np.max(values) >= 0.15:
            self.high_price_threshold = 0.15
        else:
            self.high_price_threshold = p75

    # --------------------------------------------------------
    # Price features
    # --------------------------------------------------------
    def _get_price_at_time(self, time_s):
        if self.price_times is None or self.price_values is None:
            return FALLBACK_CONSTANT_PRICE

        idx = int(np.argmin(np.abs(self.price_times - time_s)))
        price = float(self.price_values[idx])

        if not np.isfinite(price):
            price = FALLBACK_CONSTANT_PRICE

        return max(0.0, price)

    def _get_future_price_vector(self, time_s):
        prices = []

        for i in range(FUTURE_PRICE_STEPS):
            prices.append(self._get_price_at_time(time_s + i * STEP))

        prices = np.array(prices, dtype=float)
        norm_prices = prices / self.price_norm_denom
        norm_prices = np.clip(norm_prices, 0.0, 1.0)

        return prices, norm_prices

    def _get_price_features(self, time_s):
        future_prices, future_prices_norm = self._get_future_price_vector(time_s)

        current_price = float(future_prices[0])
        mean_price_24h = float(np.mean(future_prices))
        max_price_24h = float(np.max(future_prices))

        current_price_norm = current_price / self.price_norm_denom
        mean_price_24h_norm = mean_price_24h / self.price_norm_denom
        max_price_24h_norm = max_price_24h / self.price_norm_denom

        price_weight = current_price / max(mean_price_24h, 1e-6)
        price_weight = float(np.clip(price_weight, 0.0, 3.0))

        high_flags = future_prices >= self.high_price_threshold

        if np.any(high_flags):
            first_peak_index = int(np.argmax(high_flags))
            time_to_next_high_price_h = first_peak_index * STEP / 3600
        else:
            time_to_next_high_price_h = FUTURE_PRICE_HOURS

        time_to_next_high_price_norm = time_to_next_high_price_h / FUTURE_PRICE_HOURS
        high_price_flag = int(current_price >= self.high_price_threshold)

        return {
            "current_price": current_price,
            "mean_price_24h": mean_price_24h,
            "max_price_24h": max_price_24h,
            "current_price_norm": float(np.clip(current_price_norm, 0.0, 1.0)),
            "mean_price_24h_norm": float(np.clip(mean_price_24h_norm, 0.0, 1.0)),
            "max_price_24h_norm": float(np.clip(max_price_24h_norm, 0.0, 1.0)),
            "price_weight": price_weight,
            "time_to_next_high_price_h": time_to_next_high_price_h,
            "time_to_next_high_price_norm": float(np.clip(time_to_next_high_price_norm, 0.0, 1.0)),
            "high_price_flag": high_price_flag,
            "future_price_24h": future_prices,
            "future_price_24h_norm": future_prices_norm,
        }

    # --------------------------------------------------------
    # Control payload
    # --------------------------------------------------------
    def _build_control_payload(self, sat_sp_c, cooling_sp_c, current_time_s):
        payload = {}

        heating_sp_c = get_heating_setpoint(current_time_s)

        for z in ZONE_KEYS:
            payload[f"hvac_oveZonSup{z}_TZonCooSet_activate"] = 1
            payload[f"hvac_oveZonSup{z}_TZonCooSet_u"] = c_to_k(cooling_sp_c)

            payload[f"hvac_oveZonSup{z}_TZonHeaSet_activate"] = 1
            payload[f"hvac_oveZonSup{z}_TZonHeaSet_u"] = c_to_k(heating_sp_c)

        payload.update(
            {
                "hvac_oveAhu_TSupSet_activate": 1,
                "hvac_oveAhu_TSupSet_u": c_to_k(sat_sp_c),
            }
        )

        return payload

    # --------------------------------------------------------
    # Shield
    # --------------------------------------------------------
    def _apply_shield(self, proposed_sat_c, proposed_cooling_sp_c):
        shield_applied = 0
        shield_reason = "none"

        sat_before_shield_c = proposed_sat_c
        cooling_sp_before_shield_c = proposed_cooling_sp_c

        prev_time_s = self.last_payload["time"] if self.last_payload is not None else START_TIME
        cool_min_c, cool_max_c = get_cooling_sp_bounds(prev_time_s)

        sat_after_shield_c = clip(proposed_sat_c, SAT_MIN_C, SAT_MAX_C)
        cooling_sp_after_shield_c = clip(proposed_cooling_sp_c, cool_min_c, cool_max_c)

        if self.last_payload is None:
            return (
                sat_after_shield_c,
                cooling_sp_after_shield_c,
                shield_applied,
                shield_reason,
                sat_before_shield_c,
                cooling_sp_before_shield_c,
            )

        if not is_occupied(prev_time_s):
            return (
                sat_after_shield_c,
                cooling_sp_after_shield_c,
                shield_applied,
                shield_reason,
                sat_before_shield_c,
                cooling_sp_before_shield_c,
            )

        prev_zone_temps = self._extract_zone_temps(self.last_payload)
        prev_zone_max = max(prev_zone_temps)
        prev_zone_min = min(prev_zone_temps)

        # Hot protection: reduce SAT and cooling setpoint if zone is too hot
        if prev_zone_max > SHIELD_STRONG_DECREASE_TEMP_C:
            sat_after_shield_c = min(sat_after_shield_c, self.current_sat_c - 1.0)
            cooling_sp_after_shield_c = min(cooling_sp_after_shield_c, self.current_cooling_sp_c - 1.0)
            shield_applied = 1
            shield_reason = "strong_hot_protection_zone_gt_27C"

        elif prev_zone_max > SHIELD_FORCE_DECREASE_TEMP_C:
            sat_after_shield_c = min(sat_after_shield_c, self.current_sat_c - MAX_SAT_DELTA_C)
            cooling_sp_after_shield_c = min(cooling_sp_after_shield_c, self.current_cooling_sp_c - MAX_COOL_SP_DELTA_C)
            shield_applied = 1
            shield_reason = "hot_protection_zone_gt_26p5C"

        elif prev_zone_max > SHIELD_BLOCK_INCREASE_TEMP_C:
            sat_after_shield_c = min(sat_after_shield_c, self.current_sat_c)
            cooling_sp_after_shield_c = min(cooling_sp_after_shield_c, self.current_cooling_sp_c)
            shield_applied = 1
            shield_reason = "block_warmer_actions_zone_gt_26C"

        # Overcooling protection: avoid making zones too cold
        if prev_zone_min < SHIELD_FORCE_WARMER_TEMP_C:
            sat_after_shield_c = max(sat_after_shield_c, self.current_sat_c + MAX_SAT_DELTA_C)
            cooling_sp_after_shield_c = max(cooling_sp_after_shield_c, self.current_cooling_sp_c + MAX_COOL_SP_DELTA_C)
            shield_applied = 1
            shield_reason = "strong_overcooling_protection_zone_lt_19p5C"

        elif prev_zone_min < SHIELD_BLOCK_OVERCOOL_TEMP_C:
            sat_after_shield_c = max(sat_after_shield_c, self.current_sat_c)
            cooling_sp_after_shield_c = max(cooling_sp_after_shield_c, self.current_cooling_sp_c)
            shield_applied = 1
            shield_reason = "block_colder_actions_zone_lt_20C"

        sat_after_shield_c = clip(sat_after_shield_c, SAT_MIN_C, SAT_MAX_C)
        cooling_sp_after_shield_c = clip(cooling_sp_after_shield_c, cool_min_c, cool_max_c)

        return (
            sat_after_shield_c,
            cooling_sp_after_shield_c,
            shield_applied,
            shield_reason,
            sat_before_shield_c,
            cooling_sp_before_shield_c,
        )

    # --------------------------------------------------------
    # Gym methods
    # --------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_sat_c = SAT_INITIAL_C
        self.current_cooling_sp_c = COOL_SP_INITIAL_C
        self.current_step = 0

        payload = self._initialize()
        self.last_payload = payload

        obs = self._get_obs(payload)
        info = self._get_info(payload, reward_terms=None)

        return obs, info

    def step(self, action):
        action_arr = np.asarray(action).astype(float)

        action_sat = float(action_arr[0])
        action_cooling_sp = float(action_arr[1])

        sat_prev_c = self.current_sat_c
        cooling_sp_prev_c = self.current_cooling_sp_c

        current_time_s = self.last_payload["time"] if self.last_payload is not None else START_TIME
        cool_min_c, cool_max_c = get_cooling_sp_bounds(current_time_s)

        proposed_sat_c = sat_prev_c + action_sat * MAX_SAT_DELTA_C
        proposed_cooling_sp_c = cooling_sp_prev_c + action_cooling_sp * MAX_COOL_SP_DELTA_C

        proposed_sat_c = clip(proposed_sat_c, SAT_MIN_C, SAT_MAX_C)
        proposed_cooling_sp_c = clip(proposed_cooling_sp_c, cool_min_c, cool_max_c)

        (
            next_sat_c,
            next_cooling_sp_c,
            shield_applied,
            shield_reason,
            sat_before_shield_c,
            cooling_sp_before_shield_c,
        ) = self._apply_shield(proposed_sat_c, proposed_cooling_sp_c)

        payload = self._advance(next_sat_c, next_cooling_sp_c, current_time_s)

        reward, reward_terms = self._calculate_reward(
            payload=payload,
            sat_prev_c=sat_prev_c,
            sat_next_c=next_sat_c,
            cooling_sp_prev_c=cooling_sp_prev_c,
            cooling_sp_next_c=next_cooling_sp_c,
        )

        self.current_sat_c = next_sat_c
        self.current_cooling_sp_c = next_cooling_sp_c
        self.current_step += 1
        self.last_payload = payload

        obs = self._get_obs(payload)

        terminated = False
        truncated = self.current_step >= MAX_STEPS

        info = self._get_info(payload, reward_terms)
        info["action_sat_raw"] = action_sat
        info["action_cooling_sp_raw"] = action_cooling_sp

        info["sat_before_shield_C"] = sat_before_shield_c
        info["cooling_sp_before_shield_C"] = cooling_sp_before_shield_c

        info["sat_setpoint_C"] = next_sat_c
        info["cooling_setpoint_C"] = next_cooling_sp_c

        info["shield_applied"] = shield_applied
        info["shield_reason"] = shield_reason

        return obs, reward, terminated, truncated, info

    # --------------------------------------------------------
    # Observation / reward / info
    # --------------------------------------------------------
    def _extract_zone_temps(self, payload):
        return [
            k_to_c(payload["hvac_reaZonCor_TZon_y"]),
            k_to_c(payload["hvac_reaZonEas_TZon_y"]),
            k_to_c(payload["hvac_reaZonNor_TZon_y"]),
            k_to_c(payload["hvac_reaZonSou_TZon_y"]),
            k_to_c(payload["hvac_reaZonWes_TZon_y"]),
        ]

    def _extract_total_hvac_power_w(self, payload):
        chiller_power_w = safe_get(payload, "chi_reaPChi_y", 0.0)
        chw_pump_power_w = safe_get(payload, "chi_reaPPumDis_y", 0.0)

        heat_pump_power_w = safe_get(payload, "heaPum_reaPHeaPum_y", 0.0)
        hw_pump_power_w = safe_get(payload, "heaPum_reaPPumDis_y", 0.0)

        ahu_fan_power_w = safe_get(payload, "hvac_reaAhu_PFanSup_y", 0.0)
        ahu_cooling_pump_power_w = safe_get(payload, "hvac_reaAhu_PPumCoo_y", 0.0)
        ahu_heating_pump_power_w = safe_get(payload, "hvac_reaAhu_PPumHea_y", 0.0)

        return (
            chiller_power_w
            + chw_pump_power_w
            + heat_pump_power_w
            + hw_pump_power_w
            + ahu_fan_power_w
            + ahu_cooling_pump_power_w
            + ahu_heating_pump_power_w
        )

    def _get_obs(self, payload):
        zone_temps = self._extract_zone_temps(payload)

        outdoor_temp_c = k_to_c(payload["weaSta_reaWeaTDryBul_y"])
        outdoor_wetbulb_c = k_to_c(payload["weaSta_reaWeaTWetBul_y"])
        solar = safe_get(payload, "weaSta_reaWeaHGloHor_y", 0.0)

        supply_flow = safe_get(payload, "hvac_reaAhu_V_flow_sup_y", 0.0)
        total_power_kw = self._extract_total_hvac_power_w(payload) / 1000.0

        time_s = payload["time"]
        hour = get_hour_of_day(time_s)
        hour_angle = 2 * math.pi * hour / 24.0
        occupied_flag = 1.0 if is_occupied(time_s) else 0.0

        price_features = self._get_price_features(time_s)

        obs_base = (
            zone_temps
            + [
                outdoor_temp_c,
                outdoor_wetbulb_c,
                solar,
                self.current_sat_c,
                self.current_cooling_sp_c,
                supply_flow,
                total_power_kw,
                occupied_flag,
                price_features["current_price_norm"],
                price_features["mean_price_24h_norm"],
                price_features["max_price_24h_norm"],
                price_features["price_weight"],
                price_features["time_to_next_high_price_norm"],
                price_features["high_price_flag"],
                math.sin(hour_angle),
                math.cos(hour_angle),
            ]
        )

        obs = np.array(
            obs_base + list(price_features["future_price_24h_norm"]),
            dtype=np.float32,
        )

        return obs

    def _calculate_reward(
        self,
        payload,
        sat_prev_c,
        sat_next_c,
        cooling_sp_prev_c,
        cooling_sp_next_c,
    ):
        total_power_w = self._extract_total_hvac_power_w(payload)
        total_power_kw = total_power_w / 1000.0
        energy_kwh = total_power_w * STEP / 3600.0 / 1000.0

        time_s = payload["time"]
        occupied = is_occupied(time_s)
        lower_c, upper_c = get_comfort_bounds(time_s)

        price_features = self._get_price_features(time_s)
        current_price = price_features["current_price"]
        price_weight = price_features["price_weight"]
        high_price_flag = price_features["high_price_flag"]

        electricity_cost = energy_kwh * current_price

        zone_temps = self._extract_zone_temps(payload)
        discomfort, zone_discomforts = calc_total_discomfort(zone_temps, lower_c, upper_c)

        discomfort_weight = W_OCC_DISCOMFORT if occupied else W_UNOCC_DISCOMFORT

        sat_change = (sat_next_c - sat_prev_c) ** 2
        cooling_sp_change = (cooling_sp_next_c - cooling_sp_prev_c) ** 2
        action_change = sat_change + cooling_sp_change

        low_sat_penalty = max(0.0, 14.0 - sat_next_c) ** 2
        low_cooling_sp_penalty = max(0.0, 25.0 - cooling_sp_next_c) ** 2

        price_weighted_energy_penalty = energy_kwh * price_weight
        high_price_energy_penalty = high_price_flag * energy_kwh * price_weight

        reward = -(
            W_PRICE_ENERGY * price_weighted_energy_penalty
            + W_PEAK_ENERGY * high_price_energy_penalty
            + discomfort_weight * discomfort
            + W_ACTION_CHANGE * action_change
            + W_LOW_SAT * low_sat_penalty
            + W_LOW_COOL_SP * low_cooling_sp_penalty
        )

        reward_terms = {
            "energy_kwh": energy_kwh,
            "total_power_kw": total_power_kw,
            "electricity_price": current_price,
            "electricity_cost": electricity_cost,
            "price_weight": price_weight,
            "high_price_flag": high_price_flag,
            "price_weighted_energy_penalty": price_weighted_energy_penalty,
            "high_price_energy_penalty": high_price_energy_penalty,
            "discomfort": discomfort,
            "discomfort_weight": discomfort_weight,
            "sat_change": sat_change,
            "cooling_sp_change": cooling_sp_change,
            "action_change": action_change,
            "low_sat_penalty": low_sat_penalty,
            "low_cooling_sp_penalty": low_cooling_sp_penalty,
            "reward": reward,
            "occupied": int(occupied),
            "comfort_lower_C": lower_c,
            "comfort_upper_C": upper_c,
            "mean_price_24h": price_features["mean_price_24h"],
            "max_price_24h": price_features["max_price_24h"],
            "time_to_next_high_price_h": price_features["time_to_next_high_price_h"],
        }

        for zone_name in ZONE_KEYS:
            reward_terms[f"zone_discomfort_{zone_name}"] = zone_discomforts[zone_name]
            reward_terms[f"zone_violation_{zone_name}"] = int(zone_discomforts[zone_name] > 0)

        return reward, reward_terms

    def _get_info(self, payload, reward_terms):
        zone_temps = self._extract_zone_temps(payload)
        total_power_w = self._extract_total_hvac_power_w(payload)

        time_s = payload["time"]
        occupied = is_occupied(time_s)
        lower_c, upper_c = get_comfort_bounds(time_s)
        heating_sp_c = get_heating_setpoint(time_s)
        cool_min_c, cool_max_c = get_cooling_sp_bounds(time_s)

        info = {
            "time_s": time_s,
            "hour_of_day": get_hour_of_day(time_s),
            "occupied": int(occupied),

            "zone_temp_Cor_C": zone_temps[0],
            "zone_temp_Eas_C": zone_temps[1],
            "zone_temp_Nor_C": zone_temps[2],
            "zone_temp_Sou_C": zone_temps[3],
            "zone_temp_Wes_C": zone_temps[4],
            "zone_temp_avg_C": sum(zone_temps) / len(zone_temps),
            "zone_temp_max_C": max(zone_temps),
            "zone_temp_min_C": min(zone_temps),

            "outdoor_temp_C": k_to_c(payload["weaSta_reaWeaTDryBul_y"]),
            "outdoor_wetbulb_C": k_to_c(payload["weaSta_reaWeaTWetBul_y"]),
            "solar_global_W_m2": safe_get(payload, "weaSta_reaWeaHGloHor_y", 0.0),

            "actual_ahu_supply_air_temp_C": k_to_c(payload["hvac_reaAhu_TSup_y"]),
            "ahu_supply_air_flow_m3_s": safe_get(payload, "hvac_reaAhu_V_flow_sup_y", 0.0),

            "chiller_power_W": safe_get(payload, "chi_reaPChi_y", 0.0),
            "ahu_fan_power_W": safe_get(payload, "hvac_reaAhu_PFanSup_y", 0.0),
            "total_hvac_power_W": total_power_w,

            "current_sat_C": self.current_sat_c,
            "current_cooling_sp_C": self.current_cooling_sp_c,

            "zone_heating_setpoint_C": heating_sp_c,
            "zone_cooling_setpoint_C": self.current_cooling_sp_c,
            "cooling_sp_min_C": cool_min_c,
            "cooling_sp_max_C": cool_max_c,

            "comfort_lower_C": lower_c,
            "comfort_upper_C": upper_c,

            "price_point_name": self.price_point_name if self.price_point_name else "fallback",
            "use_boptest_price": int(self.use_boptest_price),
            "price_norm_denom": self.price_norm_denom,
            "high_price_threshold": self.high_price_threshold,
        }

        if reward_terms:
            info.update(reward_terms)

        return info


# ============================================================
# Training and evaluation
# ============================================================
def make_env():
    def _init():
        env = SimpleAirPrice24hTwoActionShieldEnv()
        env = Monitor(env)
        return env

    return _init


def train_ppo_two_action():
    if not wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready. Please start Docker/BOPTEST services first.")

    print("\n====================================================")
    print("Training PPO + shield + 24h price + two actions")
    print("====================================================")

    vec_env = DummyVecEnv([make_env()])

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=MAX_STEPS,
        batch_size=120,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=42,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model.save(MODEL_NAME)
    print(f"Saved model to {MODEL_NAME}.zip")

    return model, vec_env


def summarize_eval(df):
    high = df[df["high_price_flag"] == 1]
    low = df[df["high_price_flag"] == 0]

    summary = {
        "total_reward": df["reward"].sum(),
        "mean_reward": df["reward"].mean(),

        "total_energy_kWh": df["energy_kwh"].sum(),
        "occupied_energy_kWh": df.loc[df["occupied"] == 1, "energy_kwh"].sum(),
        "unoccupied_energy_kWh": df.loc[df["occupied"] == 0, "energy_kwh"].sum(),
        "high_price_energy_kWh": high["energy_kwh"].sum(),
        "non_high_price_energy_kWh": low["energy_kwh"].sum(),

        "total_electricity_cost": df["electricity_cost"].sum(),
        "occupied_electricity_cost": df.loc[df["occupied"] == 1, "electricity_cost"].sum(),
        "unoccupied_electricity_cost": df.loc[df["occupied"] == 0, "electricity_cost"].sum(),
        "high_price_electricity_cost": high["electricity_cost"].sum(),
        "non_high_price_electricity_cost": low["electricity_cost"].sum(),

        "avg_electricity_price": df["electricity_price"].mean(),
        "max_electricity_price": df["electricity_price"].max(),
        "min_electricity_price": df["electricity_price"].min(),
        "high_price_threshold": df["high_price_threshold"].iloc[0],

        "mean_power_high_price_W": high["total_hvac_power_W"].mean() if len(high) else np.nan,
        "mean_power_non_high_price_W": low["total_hvac_power_W"].mean() if len(low) else np.nan,

        "mean_sat_high_price_C": high["sat_setpoint_C"].mean() if len(high) else np.nan,
        "mean_sat_non_high_price_C": low["sat_setpoint_C"].mean() if len(low) else np.nan,

        "mean_cooling_sp_high_price_C": high["cooling_setpoint_C"].mean() if len(high) else np.nan,
        "mean_cooling_sp_non_high_price_C": low["cooling_setpoint_C"].mean() if len(low) else np.nan,

        "total_discomfort": df["discomfort"].sum(),
        "occupied_discomfort": df.loc[df["occupied"] == 1, "discomfort"].sum(),
        "unoccupied_discomfort": df.loc[df["occupied"] == 0, "discomfort"].sum(),

        "occupied_violation_hours": (
            ((df["occupied"] == 1) & (df["discomfort"] > 0)).sum() * STEP / 3600
        ),
        "unoccupied_violation_hours": (
            ((df["occupied"] == 0) & (df["discomfort"] > 0)).sum() * STEP / 3600
        ),

        "occupied_max_zone_temp_C": df.loc[df["occupied"] == 1, "zone_temp_max_C"].max(),
        "unoccupied_max_zone_temp_C": df.loc[df["occupied"] == 0, "zone_temp_max_C"].max(),
        "all_day_max_zone_temp_C": df["zone_temp_max_C"].max(),

        "mean_zone_temp_C": df["zone_temp_avg_C"].mean(),

        "mean_sat_C": df["sat_setpoint_C"].mean(),
        "min_sat_C": df["sat_setpoint_C"].min(),
        "max_sat_C": df["sat_setpoint_C"].max(),

        "mean_cooling_sp_C": df["cooling_setpoint_C"].mean(),
        "min_cooling_sp_C": df["cooling_setpoint_C"].min(),
        "max_cooling_sp_C": df["cooling_setpoint_C"].max(),

        "mean_total_hvac_power_W": df["total_hvac_power_W"].mean(),
        "mean_chiller_power_W": df["chiller_power_W"].mean(),
        "mean_fan_power_W": df["ahu_fan_power_W"].mean(),

        "total_chiller_energy_kWh": df["chiller_power_W"].sum() * STEP / 3600 / 1000,
        "total_fan_energy_kWh": df["ahu_fan_power_W"].sum() * STEP / 3600 / 1000,

        "shield_applied_count": df["shield_applied"].sum(),
        "shield_applied_hours": df["shield_applied"].sum() * STEP / 3600,

        "use_boptest_price": df["use_boptest_price"].max(),
    }

    for zone_name in ZONE_KEYS:
        dis_col = f"zone_discomfort_{zone_name}"
        vio_col = f"zone_violation_{zone_name}"
        temp_col = f"zone_temp_{zone_name}_C"

        summary[f"total_discomfort_{zone_name}"] = df[dis_col].sum()
        summary[f"occupied_discomfort_{zone_name}"] = df.loc[df["occupied"] == 1, dis_col].sum()
        summary[f"unoccupied_discomfort_{zone_name}"] = df.loc[df["occupied"] == 0, dis_col].sum()

        summary[f"occupied_violation_hours_{zone_name}"] = (
            df.loc[df["occupied"] == 1, vio_col].sum() * STEP / 3600
        )
        summary[f"unoccupied_violation_hours_{zone_name}"] = (
            df.loc[df["occupied"] == 0, vio_col].sum() * STEP / 3600
        )

        summary[f"occupied_max_temp_{zone_name}_C"] = df.loc[df["occupied"] == 1, temp_col].max()
        summary[f"unoccupied_max_temp_{zone_name}_C"] = df.loc[df["occupied"] == 0, temp_col].max()

    return pd.DataFrame([summary])


def evaluate_model(model, vec_env):
    print("\n====================================================")
    print("Evaluating PPO + shield + 24h price + two actions")
    print("====================================================")

    eval_env = vec_env.envs[0]

    obs, info = eval_env.reset()

    rows = []

    for i in range(MAX_STEPS):
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = eval_env.step(action)

        row = {
            "step": i,
            "reward": reward,
            "action_sat": float(np.asarray(action)[0]),
            "action_cooling_sp": float(np.asarray(action)[1]),
            **info,
        }

        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"time={info['time_s']:.0f}s, "
                f"hour={info['hour_of_day']:.1f}, "
                f"occ={info['occupied']}, "
                f"price={info['electricity_price']:.4f}, "
                f"high={info['high_price_flag']}, "
                f"SAT={info['sat_setpoint_C']:.2f}°C, "
                f"CSP={info['cooling_setpoint_C']:.2f}°C, "
                f"shield={info['shield_applied']}, "
                f"Tz_max={info['zone_temp_max_C']:.2f}°C, "
                f"Ptot={info['total_hvac_power_W']:.1f} W, "
                f"cost={info['electricity_cost']:.4f}, "
                f"reward={reward:.3f}"
            )

        if i > 0 and i % 96 == 0:
            pd.DataFrame(rows).to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")

        if terminated or truncated:
            print("Evaluation episode finished.")
            break

    df = pd.DataFrame(rows)
    df.to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")

    summary_df = summarize_eval(df)
    summary_df.to_csv(EVAL_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("Evaluation finished.")
    print(f"Saved rollout to {EVAL_CSV}")
    print(f"Saved summary to {EVAL_SUMMARY_CSV}")
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 280)
    print(summary_df.T)


def main():
    Path(".").mkdir(parents=True, exist_ok=True)

    model, vec_env = train_ppo_two_action()
    evaluate_model(model, vec_env)


if __name__ == "__main__":
    main()