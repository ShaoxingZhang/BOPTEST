import time
import json
import math
import subprocess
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
TESTCASE = "multizone_office_complex_air"

COMPOSE_DIR = "/mnt/c/boptest/project1-boptest-master"
RESET_BOPTEST_BEFORE_SELECT = True

SCRIPT_DIR = Path(__file__).resolve().parent

START_TIME = 16887600
STEP = 900
WARMUP = 604800

N_DAYS = 3
MAX_STEPS = N_DAYS * 24 * 4

TRAIN_EPISODES = 10
TOTAL_TIMESTEPS = TRAIN_EPISODES * MAX_STEPS

USE_DYNAMIC_PRICE = True
PRICE_SCENARIO = "dynamic"
FALLBACK_CONSTANT_PRICE = 0.094

FUTURE_PRICE_HOURS = 24
FUTURE_PRICE_STEPS = int(FUTURE_PRICE_HOURS * 3600 / STEP)

# complex_air official occupancy:
# Weekday: 6:00–22:00
# Saturday: 6:00–18:00
# Sunday: unoccupied
OCC_COMFORT_LOWER_C = 20.0
OCC_COMFORT_UPPER_C = 26.0
UNOCC_COMFORT_LOWER_C = 18.0
UNOCC_COMFORT_UPPER_C = 30.0

# Control ranges
SAT_MIN_C = 12.0
SAT_MAX_C = 18.0
SAT_INITIAL_C = 18.0

CHW_MIN_C = 6.0
CHW_MAX_C = 12.0
CHW_INITIAL_C = 12.0

MAX_SAT_DELTA_C = 0.5
MAX_CHW_DELTA_C = 0.5

# Shield thresholds
HOT_BLOCK_C = 26.0
HOT_MODERATE_C = 26.3
HOT_STRONG_C = 26.6

COLD_BLOCK_C = 20.0
COLD_STRONG_C = 19.6

# Reward weights
W_PRICE_ENERGY = 1.0
W_HIGH_PRICE_ENERGY = 2.0
W_OCC_DISCOMFORT = 50.0
W_UNOCC_DISCOMFORT = 2.0
W_ACTION_CHANGE = 0.05

FLOORS = ["floor1", "floor2", "floor3"]

AHU_SAT_KEYS = {
    "floor1": ("floor1_TSupAirSet_activate", "floor1_TSupAirSet_u"),
    "floor2": ("floor2_TSupAirSet_activate", "floor2_TSupAirSet_u"),
    "floor3": ("floor3_TSupAirSet_activate", "floor3_TSupAirSet_u"),
}

CHW_SET_ACTIVATE = "oveChiWatSys_TWSet_activate"
CHW_SET_U = "oveChiWatSys_TWSet_u"

MODEL_NAME = SCRIPT_DIR / "ppo_complex_air_sat_chw"
EVAL_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_eval.csv"
EVAL_SUMMARY_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_eval_summary.csv"
MEAS_META_JSON = SCRIPT_DIR / "measurements_complex_air_ppo.json"

SESSION = requests.Session()
SESSION.trust_env = False


# ============================================================
# Docker / BOPTEST service helpers
# ============================================================
def run_cmd(cmd, timeout=180, check=False):
    print(f"\n>>> {cmd}")

    try:
        result = subprocess.run(
            cmd,
            shell=True,
            cwd=COMPOSE_DIR,
            text=True,
            capture_output=True,
            timeout=timeout,
        )

        if result.stdout:
            print(result.stdout)

        if result.stderr:
            print(result.stderr)

        if check and result.returncode != 0:
            raise RuntimeError(f"Command failed: {cmd}")

        return result.returncode == 0

    except subprocess.TimeoutExpired:
        print(f"Command timeout after {timeout}s: {cmd}")
        return False


def wait_api_ready(timeout_s=90):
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


def reset_boptest_services():
    print("\n====================================================")
    print("Resetting BOPTEST services before select")
    print("====================================================")

    if not wait_api_ready(timeout_s=10):
        print("BOPTEST API not ready. Starting services in background...")
        run_cmd(
            "docker compose up -d --no-build redis minio web worker",
            timeout=240,
            check=False,
        )
        time.sleep(20)

    ok_flush = run_cmd(
        "docker compose exec -T redis redis-cli FLUSHALL",
        timeout=60,
        check=False,
    )

    if not ok_flush:
        print("Redis FLUSHALL failed or timed out. Doing hard restart...")
        run_cmd("docker compose down", timeout=180, check=False)
        run_cmd(
            "docker compose up -d --no-build redis minio web worker",
            timeout=240,
            check=False,
        )
        time.sleep(30)
    else:
        print("Redis flushed successfully. Restarting web/worker/redis...")
        run_cmd("docker compose restart redis web worker", timeout=180, check=False)
        time.sleep(25)

    if not wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready after reset.")

    try:
        r = SESSION.get(f"{BASE_URL}/testcases", timeout=10)
        if TESTCASE not in r.text:
            print(f"{TESTCASE} not found. Running provision...")
            run_cmd("docker compose run --rm provision", timeout=300, check=False)
            time.sleep(10)
    except Exception as e:
        print(f"Could not verify testcase list: {e}")

    print("BOPTEST reset completed.")


# ============================================================
# Helper functions
# ============================================================
def k_to_c(x):
    return x - 273.15


def c_to_k(x):
    return x + 273.15


def clip(x, lower, upper):
    return max(lower, min(upper, x))


def safe_get(payload, key, default=0.0):
    return payload[key] if key in payload else default


def get_hour_of_day(time_s):
    return (time_s % 86400) / 3600.0


def get_day_of_week(time_s):
    return int(time_s // 86400) % 7


def is_occupied_complex_air(time_s):
    hour = get_hour_of_day(time_s)
    dow = get_day_of_week(time_s)

    if 0 <= dow <= 4:
        return 6.0 <= hour < 22.0

    if dow == 5:
        return 6.0 <= hour < 18.0

    return False


def get_comfort_bounds(time_s):
    if is_occupied_complex_air(time_s):
        return OCC_COMFORT_LOWER_C, OCC_COMFORT_UPPER_C
    return UNOCC_COMFORT_LOWER_C, UNOCC_COMFORT_UPPER_C


def calc_discomfort(zone_temps_c, lower_c, upper_c):
    total = 0.0
    zone_dis = []

    for t in zone_temps_c:
        d = 0.0
        d += max(0.0, t - upper_c) ** 2
        d += max(0.0, lower_c - t) ** 2
        zone_dis.append(d)
        total += d

    return total, zone_dis


def synthetic_tou_price(time_s):
    hour = get_hour_of_day(time_s)

    if 14 <= hour < 19:
        return 0.20
    elif 8 <= hour < 14 or 19 <= hour < 22:
        return 0.10
    else:
        return 0.05


# ============================================================
# BOPTEST API functions
# ============================================================
def select_testcase(max_retries=2):
    for attempt in range(1, max_retries + 1):
        try:
            print(f"\nSelecting testcase: {TESTCASE}, attempt {attempt}/{max_retries}")

            r = SESSION.post(
                f"{BASE_URL}/testcases/{TESTCASE}/select",
                timeout=180,
            )

            print("Select response:", r.text[:300])
            r.raise_for_status()

            testid = r.json()["testid"]
            print("Selected testid:", testid)
            return testid

        except Exception as e:
            print(f"Select failed: {e}")

            if attempt < max_retries:
                print("Resetting BOPTEST and retrying select...")
                reset_boptest_services()
            else:
                raise


def set_step(testid):
    r = SESSION.put(
        f"{BASE_URL}/step/{testid}",
        json={"step": STEP},
        timeout=60,
    )

    print("Step response:", r.text[:250])
    r.raise_for_status()


def set_scenario(testid):
    if not USE_DYNAMIC_PRICE:
        return

    print(f"\nSetting electricity price scenario: {PRICE_SCENARIO}")

    payloads = [
        {"electricity_price": PRICE_SCENARIO},
        {"electricity_price": PRICE_SCENARIO, "time_period": "custom"},
    ]

    for payload in payloads:
        try:
            r = SESSION.put(
                f"{BASE_URL}/scenario/{testid}",
                json=payload,
                timeout=120,
            )

            print("Scenario response:", r.text[:300])

            if r.status_code == 200:
                data = r.json()
                if data.get("status", 200) == 200:
                    print("Scenario accepted.")
                    return
        except Exception as e:
            print(f"Scenario setting failed: {e}")

    print("Warning: scenario setting not confirmed. Continue anyway.")


def initialize_case(testid):
    r = SESSION.put(
        f"{BASE_URL}/initialize/{testid}",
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

    return data["payload"]


def advance_case(testid, control_payload):
    r = SESSION.post(
        f"{BASE_URL}/advance/{testid}",
        json=control_payload,
        timeout=180,
    )

    r.raise_for_status()

    data = r.json()
    if data.get("status") != 200:
        raise RuntimeError(f"Advance failed: {data}")

    return data["payload"]


def get_measurements_metadata(testid):
    r = SESSION.get(
        f"{BASE_URL}/measurements/{testid}",
        timeout=120,
    )

    r.raise_for_status()
    data = r.json()

    MEAS_META_JSON.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return data.get("payload", data)


def get_forecast_points(testid):
    try:
        r = SESSION.get(
            f"{BASE_URL}/forecast_points/{testid}",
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
                return p

        if price_candidates:
            return price_candidates[0]

    except Exception as e:
        print(f"Could not get forecast points: {e}")

    return None


def prepare_price_series(testid, start_time_s):
    horizon = MAX_STEPS * STEP + FUTURE_PRICE_HOURS * 3600 + 3600
    interval = STEP

    times = np.arange(
        start_time_s,
        start_time_s + horizon + interval,
        interval,
        dtype=float,
    )

    fallback_values = np.array([synthetic_tou_price(t) for t in times], dtype=float)

    if not USE_DYNAMIC_PRICE:
        return times, fallback_values, False, "fallback"

    price_point = get_forecast_points(testid)

    if price_point is None:
        print("Using fallback TOU price.")
        return times, fallback_values, False, "fallback"

    print(f"\nRetrieving BOPTEST price forecast: {price_point}")

    forecast_payload = {
        "point_names": [price_point],
        "horizon": horizon,
        "interval": interval,
    }

    responses = []

    try:
        r = SESSION.put(
            f"{BASE_URL}/forecast/{testid}",
            json=forecast_payload,
            timeout=180,
        )
        responses.append(r)
    except Exception as e:
        print(f"Forecast JSON request failed: {e}")

    try:
        r = SESSION.put(
            f"{BASE_URL}/forecast/{testid}",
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

            if price_point not in payload:
                continue

            values = np.array(payload[price_point], dtype=float)

            if "time" in payload:
                forecast_times = np.array(payload["time"], dtype=float)
            else:
                forecast_times = times[:len(values)]

            if len(values) < FUTURE_PRICE_STEPS:
                continue

            print(
                f"Using BOPTEST price. "
                f"min={values.min():.4f}, max={values.max():.4f}, mean={values.mean():.4f}"
            )

            return forecast_times, values, True, price_point

        except Exception as e:
            print(f"Could not parse forecast response: {e}")

    print("Using fallback TOU price.")
    return times, fallback_values, False, "fallback"


def get_price_at_time(time_s, price_times, price_values):
    idx = int(np.argmin(np.abs(price_times - time_s)))
    price = float(price_values[idx])

    if not np.isfinite(price):
        price = FALLBACK_CONSTANT_PRICE

    return max(0.0, price)


def get_price_features(time_s, price_times, price_values):
    future = []
    for i in range(FUTURE_PRICE_STEPS):
        future.append(get_price_at_time(time_s + i * STEP, price_times, price_values))

    future = np.array(future, dtype=float)

    current_price = float(future[0])
    mean_24h = float(np.mean(future))
    max_24h = float(np.max(future))

    if np.max(price_values) >= 0.15:
        high_threshold = 0.15
    else:
        high_threshold = float(np.quantile(price_values, 0.75))

    high_flags = future >= high_threshold

    if np.any(high_flags):
        first_peak_idx = int(np.argmax(high_flags))
        time_to_next_high_h = first_peak_idx * STEP / 3600
    else:
        time_to_next_high_h = FUTURE_PRICE_HOURS

    high_price_flag = int(current_price >= high_threshold)

    price_norm_denom = max(float(np.max(price_values)), 1e-6)
    current_price_norm = current_price / price_norm_denom
    mean_price_norm = mean_24h / price_norm_denom
    max_price_norm = max_24h / price_norm_denom

    price_weight = current_price / max(mean_24h, 1e-6)
    price_weight = float(np.clip(price_weight, 0.0, 3.0))

    return {
        "electricity_price": current_price,
        "mean_price_24h": mean_24h,
        "max_price_24h": max_24h,
        "current_price_norm": float(np.clip(current_price_norm, 0.0, 1.0)),
        "mean_price_24h_norm": float(np.clip(mean_price_norm, 0.0, 1.0)),
        "max_price_24h_norm": float(np.clip(max_price_norm, 0.0, 1.0)),
        "price_weight": price_weight,
        "high_price_threshold": high_threshold,
        "high_price_flag": high_price_flag,
        "time_to_next_high_price_h": time_to_next_high_h,
        "time_to_next_high_price_norm": float(
            np.clip(time_to_next_high_h / FUTURE_PRICE_HOURS, 0.0, 1.0)
        ),
    }


# ============================================================
# Measurement detection
# ============================================================
def detect_zone_temperature_keys(meas_meta, first_payload):
    keys = []

    for k, v in meas_meta.items():
        desc = str(v.get("Description", "")).lower()
        unit = str(v.get("Unit", "")).lower()

        if unit in ["k", "kelvin"] and (
            "zone air temperature" in desc
            or "room air temperature" in desc
            or "zone temperature" in desc
        ):
            keys.append(k)

    if not keys:
        for k, val in first_payload.items():
            kl = k.lower()
            if (
                ("tzon" in kl or "tzone" in kl or "zone" in kl)
                and isinstance(val, (int, float))
                and 250 < float(val) < 330
            ):
                keys.append(k)

    keys = list(dict.fromkeys(keys))

    print("\nDetected zone temperature keys:")
    for k in keys:
        print("  ", k)

    print(f"Total zone temperature keys: {len(keys)}")

    if not keys:
        raise RuntimeError("No zone temperature keys detected.")

    return keys


def detect_power_keys(meas_meta, first_payload):
    keys = []

    for k, v in meas_meta.items():
        desc = str(v.get("Description", "")).lower()
        unit = str(v.get("Unit", "")).lower()
        kl = k.lower()

        if unit != "w":
            continue

        if not any(w in desc or w in kl for w in ["power", "electric", "ele", "pwr", "pfan", "pchi", "ppum"]):
            continue

        if any(w in desc for w in ["thermal", "heat flow", "cooling load", "heating load"]):
            continue

        keys.append(k)

    if not keys:
        for k, val in first_payload.items():
            kl = k.lower()
            if isinstance(val, (int, float)) and (
                "power" in kl
                or "pfan" in kl
                or "pchi" in kl
                or "ppum" in kl
                or kl.endswith("_p_y")
            ):
                keys.append(k)

    keys = list(dict.fromkeys(keys))

    print("\nDetected HVAC/electrical power keys:")
    for k in keys:
        print("  ", k)

    print(f"Total power keys: {len(keys)}")

    return keys


def classify_power_keys(power_keys):
    cold_source_keys = []
    fan_keys = []
    pump_keys = []
    other_keys = []

    for k in power_keys:
        kl = k.lower()

        if "chiwatsys" in kl or "chiller" in kl or "chicoo" in kl:
            cold_source_keys.append(k)
        elif "fan" in kl:
            fan_keys.append(k)
        elif "pum" in kl or "pump" in kl:
            pump_keys.append(k)
        else:
            other_keys.append(k)

    return cold_source_keys, fan_keys, pump_keys, other_keys


def detect_chw_temp_keys(meas_meta):
    supply_keys = []
    return_keys = []

    for k, v in meas_meta.items():
        unit = str(v.get("Unit", "")).lower()
        kl = k.lower()

        if unit not in ["k", "kelvin"]:
            continue

        if "chwsup" in kl or ("chw" in kl and "sup" in kl):
            supply_keys.append(k)
        elif "chwret" in kl or ("chw" in kl and "ret" in kl):
            return_keys.append(k)

    return list(dict.fromkeys(supply_keys)), list(dict.fromkeys(return_keys))


# ============================================================
# Gym environment
# ============================================================
class ComplexAirSatChwEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        self.testid = None
        self.zone_temp_keys = []
        self.power_keys = []
        self.cold_source_power_keys = []
        self.fan_power_keys = []
        self.pump_power_keys = []
        self.chw_supply_temp_keys = []
        self.chw_return_temp_keys = []

        self.price_times = None
        self.price_values = None
        self.use_boptest_price = False
        self.price_point_name = "fallback"

        self.current_sat_c = SAT_INITIAL_C
        self.current_chw_c = CHW_INITIAL_C
        self.current_step = 0
        self.last_payload = None

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Observation:
        # 15 zone temperatures
        # outdoor dry-bulb, solar
        # current SAT, current CHW
        # total power kW
        # occupied flag
        # current price norm, mean price 24h norm, max price 24h norm
        # price_weight, time_to_peak_norm, high price flag
        # hour sin/cos
        # Total dimension = 15 + 14 = 29
        low = np.array(
            [15.0] * 15
            + [
                -20.0,       # outdoor dry-bulb
                0.0,         # solar
                SAT_MIN_C,   # current SAT
                CHW_MIN_C,   # current CHW
                0.0,         # total power kW
                0.0,         # occupied flag
                0.0,         # current price norm
                0.0,         # mean price 24h norm
                0.0,         # max price 24h norm
                0.0,         # price weight
                0.0,         # time to next high price norm
                0.0,         # high price flag
                -1.0,        # sin hour
                -1.0,        # cos hour
            ],
            dtype=np.float32,
        )

        high = np.array(
            [35.0] * 15
            + [
                45.0,        # outdoor dry-bulb
                1200.0,      # solar
                SAT_MAX_C,   # current SAT
                CHW_MAX_C,   # current CHW
                10000.0,     # total power kW
                1.0,         # occupied flag
                1.0,         # current price norm
                1.0,         # mean price 24h norm
                1.0,         # max price 24h norm
                3.0,         # price weight
                1.0,         # time to next high price norm
                1.0,         # high price flag
                1.0,         # sin hour
                1.0,         # cos hour
            ],
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self._setup_boptest()

    def _setup_boptest(self):
        self.testid = select_testcase(max_retries=2)
        set_step(self.testid)
        set_scenario(self.testid)

        print("\nQuerying measurements metadata...")
        meas_meta = get_measurements_metadata(self.testid)

        print("\nInitializing once for key detection and price forecast...")
        first_payload = initialize_case(self.testid)

        self.zone_temp_keys = detect_zone_temperature_keys(meas_meta, first_payload)
        self.power_keys = detect_power_keys(meas_meta, first_payload)

        (
            self.cold_source_power_keys,
            self.fan_power_keys,
            self.pump_power_keys,
            other_power_keys,
        ) = classify_power_keys(self.power_keys)

        self.chw_supply_temp_keys, self.chw_return_temp_keys = detect_chw_temp_keys(meas_meta)

        print("\nPower key classification:")
        print("Cold source keys:", self.cold_source_power_keys)
        print("Fan keys:", self.fan_power_keys)
        print("Pump keys:", self.pump_power_keys)
        print("CHW supply temp keys:", self.chw_supply_temp_keys)
        print("CHW return temp keys:", self.chw_return_temp_keys)

        (
            self.price_times,
            self.price_values,
            self.use_boptest_price,
            self.price_point_name,
        ) = prepare_price_series(
            testid=self.testid,
            start_time_s=first_payload["time"],
        )

    def _build_control_payload(self, sat_c, chw_c):
        payload = {}

        for floor in FLOORS:
            act_key, u_key = AHU_SAT_KEYS[floor]
            payload[act_key] = 1
            payload[u_key] = c_to_k(sat_c)

        payload[CHW_SET_ACTIVATE] = 1
        payload[CHW_SET_U] = c_to_k(chw_c)

        return payload

    def _extract_zone_temps(self, payload):
        return [k_to_c(payload[k]) for k in self.zone_temp_keys if k in payload]

    def _extract_power(self, payload, keys):
        return sum(float(safe_get(payload, k, 0.0)) for k in keys)

    def _extract_total_power_w(self, payload):
        return self._extract_power(payload, self.power_keys)

    def _apply_shield(self, proposed_sat, proposed_chw):
        shield_applied = 0
        shield_reason = "none"

        sat_before = proposed_sat
        chw_before = proposed_chw

        sat_after = clip(proposed_sat, SAT_MIN_C, SAT_MAX_C)
        chw_after = clip(proposed_chw, CHW_MIN_C, CHW_MAX_C)

        if self.last_payload is None:
            return sat_after, chw_after, shield_applied, shield_reason, sat_before, chw_before

        time_s = self.last_payload["time"]
        occupied = is_occupied_complex_air(time_s)

        if not occupied:
            return sat_after, chw_after, shield_applied, shield_reason, sat_before, chw_before

        zone_temps = self._extract_zone_temps(self.last_payload)
        zone_max = max(zone_temps)
        zone_min = min(zone_temps)

        if zone_max > HOT_STRONG_C:
            sat_after = min(sat_after, self.current_sat_c - 1.0)
            chw_after = min(chw_after, self.current_chw_c - 1.0)
            shield_applied = 1
            shield_reason = "strong_hot_protection"

        elif zone_max > HOT_MODERATE_C:
            sat_after = min(sat_after, self.current_sat_c - 0.5)
            chw_after = min(chw_after, self.current_chw_c - 0.5)
            shield_applied = 1
            shield_reason = "moderate_hot_protection"

        elif zone_max > HOT_BLOCK_C:
            sat_after = min(sat_after, self.current_sat_c)
            chw_after = min(chw_after, self.current_chw_c)
            shield_applied = 1
            shield_reason = "block_warmer_action"

        if zone_min < COLD_STRONG_C:
            sat_after = max(sat_after, self.current_sat_c + 1.0)
            chw_after = max(chw_after, self.current_chw_c + 1.0)
            shield_applied = 1
            shield_reason = "strong_cold_protection"

        elif zone_min < COLD_BLOCK_C:
            sat_after = max(sat_after, self.current_sat_c)
            chw_after = max(chw_after, self.current_chw_c)
            shield_applied = 1
            shield_reason = "block_colder_action"

        sat_after = clip(sat_after, SAT_MIN_C, SAT_MAX_C)
        chw_after = clip(chw_after, CHW_MIN_C, CHW_MAX_C)

        return sat_after, chw_after, shield_applied, shield_reason, sat_before, chw_before

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_sat_c = SAT_INITIAL_C
        self.current_chw_c = CHW_INITIAL_C
        self.current_step = 0

        payload = initialize_case(self.testid)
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

        proposed_sat = clip(proposed_sat, SAT_MIN_C, SAT_MAX_C)
        proposed_chw = clip(proposed_chw, CHW_MIN_C, CHW_MAX_C)

        (
            next_sat,
            next_chw,
            shield_applied,
            shield_reason,
            sat_before_shield,
            chw_before_shield,
        ) = self._apply_shield(proposed_sat, proposed_chw)

        control_payload = self._build_control_payload(next_sat, next_chw)
        payload = advance_case(self.testid, control_payload)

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
        truncated = self.current_step >= MAX_STEPS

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

    def _get_obs(self, payload):
        zone_temps = self._extract_zone_temps(payload)

        if len(zone_temps) < 15:
            zone_temps = zone_temps + [np.mean(zone_temps)] * (15 - len(zone_temps))

        zone_temps = zone_temps[:15]

        outdoor_temp_c = k_to_c(safe_get(payload, "weaSta_reaWeaTDryBul_y", 293.15))
        solar = safe_get(payload, "weaSta_reaWeaHGloHor_y", 0.0)

        total_power_kw = self._extract_total_power_w(payload) / 1000.0

        time_s = payload["time"]
        hour = get_hour_of_day(time_s)
        hour_angle = 2 * math.pi * hour / 24.0

        occupied = 1.0 if is_occupied_complex_air(time_s) else 0.0

        price_features = get_price_features(time_s, self.price_times, self.price_values)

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

    def _calculate_reward(self, payload, sat_prev, sat_next, chw_prev, chw_next):
        time_s = payload["time"]
        occupied = is_occupied_complex_air(time_s)
        lower_c, upper_c = get_comfort_bounds(time_s)

        zone_temps = self._extract_zone_temps(payload)
        discomfort, zone_discomforts = calc_discomfort(zone_temps, lower_c, upper_c)

        total_power_w = self._extract_total_power_w(payload)
        cold_source_power_w = self._extract_power(payload, self.cold_source_power_keys)
        fan_power_w = self._extract_power(payload, self.fan_power_keys)
        pump_power_w = self._extract_power(payload, self.pump_power_keys)

        energy_kwh = total_power_w * STEP / 3600.0 / 1000.0
        cold_source_energy_kwh = cold_source_power_w * STEP / 3600.0 / 1000.0
        fan_energy_kwh = fan_power_w * STEP / 3600.0 / 1000.0
        pump_energy_kwh = pump_power_w * STEP / 3600.0 / 1000.0

        price_features = get_price_features(time_s, self.price_times, self.price_values)

        electricity_price = price_features["electricity_price"]
        electricity_cost = energy_kwh * electricity_price

        price_weight = price_features["price_weight"]
        high_price_flag = price_features["high_price_flag"]

        price_weighted_energy_penalty = energy_kwh * price_weight
        high_price_energy_penalty = high_price_flag * energy_kwh * price_weight

        discomfort_weight = W_OCC_DISCOMFORT if occupied else W_UNOCC_DISCOMFORT

        action_change = (sat_next - sat_prev) ** 2 + (chw_next - chw_prev) ** 2

        reward = -(
            W_PRICE_ENERGY * price_weighted_energy_penalty
            + W_HIGH_PRICE_ENERGY * high_price_energy_penalty
            + discomfort_weight * discomfort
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
            "temp_discomfort_K2": discomfort,
            "comfort_violation": int(discomfort > 0),
            "action_change": action_change,
            "occupied": int(occupied),
            "comfort_lower_C": lower_c,
            "comfort_upper_C": upper_c,
        }

        for idx, d in enumerate(zone_discomforts):
            reward_terms[f"zone_{idx+1}_discomfort"] = d
            reward_terms[f"zone_{idx+1}_violation"] = int(d > 0)

        return reward, reward_terms

    def _get_info(self, payload, reward_terms):
        time_s = payload["time"]
        zone_temps = self._extract_zone_temps(payload)

        if len(zone_temps) < 15:
            zone_temps = zone_temps + [np.mean(zone_temps)] * (15 - len(zone_temps))

        zone_temps = zone_temps[:15]

        chw_sup_temps = [
            k_to_c(payload[k]) for k in self.chw_supply_temp_keys if k in payload
        ]
        chw_ret_temps = [
            k_to_c(payload[k]) for k in self.chw_return_temp_keys if k in payload
        ]

        info = {
            "time_s": time_s,
            "day_of_week": get_day_of_week(time_s),
            "hour_of_day": get_hour_of_day(time_s),
            "occupied": int(is_occupied_complex_air(time_s)),
            "zone_temp_avg_C": float(np.mean(zone_temps)),
            "zone_temp_max_C": float(np.max(zone_temps)),
            "zone_temp_min_C": float(np.min(zone_temps)),
            "current_sat_C": self.current_sat_c,
            "current_chw_supply_setpoint_C": self.current_chw_c,
            "measured_chw_supply_temp_C": np.nan if len(chw_sup_temps) == 0 else float(np.mean(chw_sup_temps)),
            "measured_chw_return_temp_C": np.nan if len(chw_ret_temps) == 0 else float(np.mean(chw_ret_temps)),
            "use_boptest_price": int(self.use_boptest_price),
            "price_point_name": self.price_point_name,
        }

        for idx, t in enumerate(zone_temps):
            info[f"zone_{idx+1}_temp_C"] = t

        if reward_terms:
            info.update(reward_terms)

        return info


# ============================================================
# Training and evaluation
# ============================================================
def make_env():
    def _init():
        env = ComplexAirSatChwEnv()
        return Monitor(env)

    return _init


def train_ppo():
    print("\n====================================================")
    print("Training 6-3 PPO: Complex Air SAT + CHW")
    print("====================================================")

    vec_env = DummyVecEnv([make_env()])

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=MAX_STEPS,
        batch_size=96,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=42,
        device="cpu",
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model.save(str(MODEL_NAME))
    print(f"Saved model to {MODEL_NAME}.zip")

    return model, vec_env


def summarize_eval(df):
    high = df[df["high_price_flag"] == 1]
    low = df[df["high_price_flag"] == 0]
    occ = df[df["occupied"] == 1]
    unocc = df[df["occupied"] == 0]

    summary = {
        "case": "ppo_complex_air_sat_chw",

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

        "occupied_violation_hours": (occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600,
        "unoccupied_violation_hours": (unocc["temp_discomfort_K2"] > 0).sum() * STEP / 3600,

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

        "mean_total_hvac_power_W": df["total_hvac_power_W"].mean(),
        "max_total_hvac_power_W": df["total_hvac_power_W"].max(),

        "avg_electricity_price": df["electricity_price"].mean(),
        "max_electricity_price": df["electricity_price"].max(),
        "min_electricity_price": df["electricity_price"].min(),

        "shield_applied_count": df["shield_applied"].sum(),
        "shield_applied_hours": df["shield_applied"].sum() * STEP / 3600,

        "use_boptest_price": df["use_boptest_price"].max(),
        "price_point_name": df["price_point_name"].iloc[0],
    }

    shield_counts = df["shield_reason"].value_counts().to_dict()
    for reason, count in shield_counts.items():
        summary[f"shield_count_{reason}"] = count

    return pd.DataFrame([summary])


def evaluate_model(model, vec_env):
    print("\n====================================================")
    print("Evaluating 6-3 PPO")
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
    summary = summarize_eval(df)

    df.to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(EVAL_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("6-3 PPO evaluation finished.")
    print("Saved files:")
    print(EVAL_CSV)
    print(EVAL_SUMMARY_CSV)
    print(MEAS_META_JSON)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 280)
    print(summary.T)


def main():
    if RESET_BOPTEST_BEFORE_SELECT:
        reset_boptest_services()

    if not wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    model, vec_env = train_ppo()
    evaluate_model(model, vec_env)


if __name__ == "__main__":
    main()