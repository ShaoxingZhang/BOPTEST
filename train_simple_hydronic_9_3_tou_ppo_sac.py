from pathlib import Path
import time
import requests
import numpy as np
import pandas as pd

import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO, SAC


# ============================================================
# 9-3: simple_hydronic + strong TOU price + PPO/SAC
#
# Reward only has TWO terms:
#   reward = - electricity_cost - COMFORT_WEIGHT * comfort_violation
#
# Algorithms:
#   PPO: 10 episodes
#   SAC: 10 episodes
#
# Period:
#   Jun 1 - Aug 31, 92 days
#
# BOPTEST step:
#   15 min
#
# RL decision step:
#   1 hour = 4 BOPTEST steps
#
# Output:
#   - PPO training episode summary
#   - SAC training episode summary
#   - PPO deterministic evaluation detail
#   - SAC deterministic evaluation detail
#   - comparison summary
#
# Important:
#   The cost column uses the custom strong TOU price:
#       Super Peak: 14:00-19:00, 0.12727 $/kWh
#       Peak:       06:00-14:00 and 19:00-22:00, 0.02868 $/kWh
#       Off Peak:   22:00-06:00, 0.01584 $/kWh
# ============================================================


# ============================================================
# Optional old helper import
# ============================================================
try:
    import train_complex_air_ppo_sat_chw as base
except Exception:
    base = None


# ============================================================
# Paths and BOPTEST setting
# ============================================================
SCRIPT_DIR = Path("/home/asus/rl_project")

API_URL = "http://127.0.0.1:8000"
TESTCASE_NAME = "multizone_office_simple_hydronic"

# Jun 1 00:00 to Sep 1 00:00 in non-leap year
START_TIME_S = 151 * 86400
END_TIME_S = 243 * 86400
WARMUP_PERIOD_S = 0

BOPTEST_STEP = 900
ACTION_REPEAT = 4                  # RL action interval = 4 × 15 min = 1 h
N_DAYS = int((END_TIME_S - START_TIME_S) / 86400)
N_BOPTEST_STEPS = N_DAYS * 24 * 4
N_RL_STEPS_PER_EPISODE = N_BOPTEST_STEPS // ACTION_REPEAT

N_TRAIN_EPISODES = 10
TOTAL_TRAIN_TIMESTEPS = N_TRAIN_EPISODES * N_RL_STEPS_PER_EPISODE

COMFORT_WEIGHT = 5.0

SEED = 42


# ============================================================
# Output files
# ============================================================
OUT_PPO_EPISODES = SCRIPT_DIR / "simple_hydronic_9_3_tou_ppo_train_episodes.csv"
OUT_SAC_EPISODES = SCRIPT_DIR / "simple_hydronic_9_3_tou_sac_train_episodes.csv"

OUT_PPO_EVAL_DETAIL = SCRIPT_DIR / "simple_hydronic_9_3_tou_ppo_eval_detail.csv"
OUT_SAC_EVAL_DETAIL = SCRIPT_DIR / "simple_hydronic_9_3_tou_sac_eval_detail.csv"

OUT_COMPARISON = SCRIPT_DIR / "simple_hydronic_9_3_tou_ppo_sac_comparison.csv"

MODEL_PPO = SCRIPT_DIR / "simple_hydronic_9_3_tou_ppo_model.zip"
MODEL_SAC = SCRIPT_DIR / "simple_hydronic_9_3_tou_sac_model.zip"


# ============================================================
# Comfort bounds
# ============================================================
OCC_LOWER_C = 20.0
OCC_UPPER_C = 26.0

UNOCC_LOWER_C = 18.0
UNOCC_UPPER_C = 30.0


# ============================================================
# Official simple_hydronic output keys
# ============================================================
ZONE_NZ_KEY = "structure_reaTZonNz_y"
ZONE_SZ_KEY = "structure_reaTZonSz_y"

COOLING_POWER_KEYS = [
    "heating_cooling_reaPProCoo_y",
    "heating_cooling_reaPPumProCoo_y",
    "heating_cooling_reaPFcuNz_y",
    "heating_cooling_reaPFcuSz_y",
    "heating_cooling_reaPPumAhuCooNz_y",
    "heating_cooling_reaPPumAhuCooSz_y",
    "heating_cooling_reaPPumEmiCooNz_y",
    "heating_cooling_reaPPumEmiCooSz_y",
]

HEATING_POWER_KEYS = [
    "heating_cooling_reaPProHea_y",
    "heating_cooling_reaPPumProHea_y",
    "heating_cooling_reaPPumAhuHeaNz_y",
    "heating_cooling_reaPPumAhuHeaSz_y",
    "heating_cooling_reaPPumEmiHeaNz_y",
    "heating_cooling_reaPPumEmiHeaSz_y",
]

FAN_POWER_KEYS = [
    "ventilation_reaPAhuSupNz_y",
    "ventilation_reaPAhuSupSz_y",
    "ventilation_reaPAhuRetNz_y",
    "ventilation_reaPAhuRetSz_y",
]

ALL_POWER_KEYS = COOLING_POWER_KEYS + HEATING_POWER_KEYS + FAN_POWER_KEYS


# ============================================================
# simple_hydronic input keys
# ============================================================
TZMAX_NZ = "bms_oveTZonSetMaxNz_u"
TZMAX_SZ = "bms_oveTZonSetMaxSz_u"
TZMIN_NZ = "bms_oveTZonSetMinNz_u"
TZMIN_SZ = "bms_oveTZonSetMinSz_u"

TPRO_COO = "bms_oveTProCoo_u"
TPRO_HEA = "bms_oveTProHea_u"

TSUP_AHU_COO_NZ = "bms_oveTSupAhuCooNz_u"
TSUP_AHU_COO_SZ = "bms_oveTSupAhuCooSz_u"
TSUP_EMI_COO_NZ = "bms_oveTSupEmiCooNz_u"
TSUP_EMI_COO_SZ = "bms_oveTSupEmiCooSz_u"

TSUP_AHU_HEA_NZ = "bms_oveTSupAhuHeaNz_u"
TSUP_AHU_HEA_SZ = "bms_oveTSupAhuHeaSz_u"
TSUP_EMI_HEA_NZ = "bms_oveTSupEmiHeaNz_u"
TSUP_EMI_HEA_SZ = "bms_oveTSupEmiHeaSz_u"

TSUP_AHU_NZ = "bms_oveTSupAhuNz_u"
TSUP_AHU_SZ = "bms_oveTSupAhuSz_u"

BYPASS_NZ = "bms_oveByPassNz_u"
BYPASS_SZ = "bms_oveByPassSz_u"

AHU_FAN_KEYS = [
    "bms_ovePrfAhuSupNz_u",
    "bms_ovePrfAhuSupSz_u",
    "bms_ovePrfAhuRetNz_u",
    "bms_ovePrfAhuRetSz_u",
]

COOLING_OPERATION_KEYS = [
    "bms_ovePrfProCoo_u",
    "bms_ovePrfAhuCooNz_u",
    "bms_ovePrfAhuCooSz_u",
    "bms_ovePrfEmiCooNz_u",
    "bms_ovePrfEmiCooSz_u",

    "bms_oveValPosAhuCooNz_u",
    "bms_oveValPosAhuCooSz_u",
    "bms_oveValPosEmiCooNz_u",
    "bms_oveValPosEmiCooSz_u",
]

HEATING_OFF_KEYS = [
    "bms_ovePrfProHea_u",
    "bms_ovePrfAhuHeaNz_u",
    "bms_ovePrfAhuHeaSz_u",
    "bms_ovePrfEmiHeaNz_u",
    "bms_ovePrfEmiHeaSz_u",

    "bms_oveValPosAhuHeaNz_u",
    "bms_oveValPosAhuHeaSz_u",
    "bms_oveValPosEmiHeaNz_u",
    "bms_oveValPosEmiHeaSz_u",
]


# ============================================================
# Basic helpers
# ============================================================
def get_hour_of_day(time_s):
    if base is not None and hasattr(base, "get_hour_of_day"):
        return base.get_hour_of_day(time_s)
    return (float(time_s) % 86400.0) / 3600.0


def get_day_of_week(time_s):
    if base is not None and hasattr(base, "get_day_of_week"):
        return base.get_day_of_week(time_s)
    return int(float(time_s) // 86400.0) % 7


def is_occupied(time_s):
    """
    simple_hydronic approximate schedule:
    weekday 07:00-19:00 occupied.
    """
    hour = get_hour_of_day(time_s)
    dow = get_day_of_week(time_s)
    return bool(dow in [0, 1, 2, 3, 4] and 7.0 <= hour < 19.0)


def get_comfort_bounds(time_s):
    if is_occupied(time_s):
        return OCC_LOWER_C, OCC_UPPER_C
    return UNOCC_LOWER_C, UNOCC_UPPER_C


def c_to_k(c):
    return float(c) + 273.15


def k_to_c(k):
    if k is None or pd.isna(k):
        return np.nan
    return float(k) - 273.15


def safe_get(payload, key, default=np.nan):
    try:
        return payload.get(key, default)
    except Exception:
        return default


def get_power_sum(payload, keys):
    return sum(float(safe_get(payload, k, 0.0)) for k in keys)


def activate_key(u_key):
    if not u_key.endswith("_u"):
        raise ValueError(f"Input key does not end with _u: {u_key}")
    return u_key[:-2] + "_activate"


def add_override(payload, u_key, value):
    payload[activate_key(u_key)] = 1
    payload[u_key] = float(value)


def add_temp_override(payload, u_key, temp_c):
    add_override(payload, u_key, c_to_k(temp_c))


# ============================================================
# Strong TOU price
# ============================================================
def get_tou_period_and_price(hour):
    """
    Super Peak:
        14:00-19:00, 0.12727 $/kWh
    Peak:
        06:00-14:00 and 19:00-22:00, 0.02868 $/kWh
    Off Peak:
        22:00-06:00, 0.01584 $/kWh
    """
    if 14.0 <= hour < 19.0:
        return "super_peak", 0.12727

    if (6.0 <= hour < 14.0) or (19.0 <= hour < 22.0):
        return "peak", 0.02868

    return "off_peak", 0.01584


def get_tou_price_from_time(time_s):
    hour = get_hour_of_day(time_s)
    return get_tou_period_and_price(hour)


def future_price_features(time_s):
    """
    Simple deterministic TOU look-ahead features.
    """
    horizons_h = [1, 3, 6]
    out = []

    for h in horizons_h:
        prices = []
        n = int(h * 4)
        for i in range(1, n + 1):
            t = time_s + i * BOPTEST_STEP
            _, p = get_tou_price_from_time(t)
            prices.append(p)

        out.append(float(np.mean(prices)))
        out.append(float(np.max(prices)))

    return out


def time_to_next_occupied_h(time_s, max_search_h=168):
    if is_occupied(time_s):
        return 0.0

    n = int(max_search_h * 4)
    for i in range(1, n + 1):
        t = time_s + i * BOPTEST_STEP
        if is_occupied(t):
            return i * BOPTEST_STEP / 3600.0

    return float(max_search_h)


# ============================================================
# BOPTEST API helpers
# ============================================================
def unwrap_payload(resp_json):
    if isinstance(resp_json, dict):
        if "payload" in resp_json:
            return resp_json["payload"]
        if "result" in resp_json:
            return resp_json["result"]
    return resp_json


def request_json(method, path, json_body=None, timeout=300):
    url = f"{API_URL}{path}"

    if method.lower() == "get":
        r = requests.get(url, timeout=timeout)
    elif method.lower() == "post":
        r = requests.post(url, json=json_body, timeout=timeout)
    elif method.lower() == "put":
        r = requests.put(url, json=json_body, timeout=timeout)
    else:
        raise ValueError(method)

    r.raise_for_status()

    try:
        return r.json()
    except Exception:
        return {}


def wait_api_ready(timeout_s=60):
    if base is not None and hasattr(base, "wait_api_ready"):
        return base.wait_api_ready(timeout_s=timeout_s)

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            requests.get(API_URL, timeout=5)
            return True
        except Exception:
            time.sleep(2)

    return False


def select_testcase(max_retries=1):
    for i in range(1, max_retries + 1):
        try:
            print(f"Selecting testcase {TESTCASE_NAME}, attempt {i}/{max_retries}")
            data = request_json("post", f"/testcases/{TESTCASE_NAME}/select", timeout=900)
            payload = unwrap_payload(data)

            if isinstance(payload, dict) and "testid" in payload:
                return payload["testid"]
            if isinstance(data, dict) and "testid" in data:
                return data["testid"]
            if isinstance(payload, str):
                return payload

            raise RuntimeError(f"Cannot parse testid: {data}")

        except Exception as e:
            print("[WARN] select failed:", e)
            time.sleep(5)

    raise RuntimeError("Failed to select testcase.")


def set_step(testid):
    for method in ["put", "post"]:
        try:
            request_json(method, f"/step/{testid}", {"step": BOPTEST_STEP}, timeout=120)
            print("Step set to", BOPTEST_STEP)
            return
        except Exception as e:
            print(f"[WARN] {method.upper()} /step failed:", e)

    raise RuntimeError("Failed to set step.")


def initialize_case(testid):
    body = {
        "start_time": START_TIME_S,
        "warmup_period": WARMUP_PERIOD_S,
    }

    for method in ["put", "post"]:
        try:
            data = request_json(method, f"/initialize/{testid}", body, timeout=300)
            payload = unwrap_payload(data)

            if isinstance(payload, dict) and "time" in payload:
                return payload
            if isinstance(data, dict) and "time" in data:
                return data

        except Exception as e:
            last_error = e
            print(f"[WARN] initialize {method} failed:", e)

    raise RuntimeError(f"Failed to initialize: {last_error}")


def advance_case(testid, control_payload):
    data = request_json("post", f"/advance/{testid}", control_payload, timeout=300)
    payload = unwrap_payload(data)

    if not isinstance(payload, dict):
        raise RuntimeError(f"Cannot parse advance payload: {data}")

    return payload


def get_inputs_metadata(testid):
    for path in [f"/inputs/{testid}", f"/inputs/{testid}/"]:
        try:
            data = request_json("get", path, timeout=120)
            payload = unwrap_payload(data)
            if isinstance(payload, dict):
                return payload
        except Exception as e:
            print("[WARN] input metadata query failed:", path, e)
    return {}


def filter_payload_by_inputs(control_payload, inputs_meta):
    if not inputs_meta:
        return control_payload

    return {k: v for k, v in control_payload.items() if k in inputs_meta}


# ============================================================
# Action mapping
# ============================================================
def map_action(action):
    """
    action is Box(-1, 1), shape=(4,)

    a0 -> mechanical cooling signal, 0-1, then threshold to on/off
    a1 -> AHU fan signal, 0-1
    a2 -> zone cooling upper setpoint, 24-30 C
    a3 -> cooling supply temperature, 8-20 C
    """
    a = np.clip(np.array(action, dtype=float), -1.0, 1.0)

    mech_raw = (a[0] + 1.0) / 2.0
    fan_ratio = (a[1] + 1.0) / 2.0
    tzmax_c = 24.0 + (a[2] + 1.0) / 2.0 * 6.0
    tprocoo_c = 8.0 + (a[3] + 1.0) / 2.0 * 12.0

    mechanical_cooling_on = 1.0 if mech_raw >= 0.5 else 0.0

    if fan_ratio < 0.05:
        fan_ratio = 0.0

    return {
        "mechanical_cooling_on": mechanical_cooling_on,
        "fan_ratio": float(fan_ratio),
        "tzmax_c": float(tzmax_c),
        "tprocoo_c": float(tprocoo_c),
        "raw_action_0_mech": float(a[0]),
        "raw_action_1_fan": float(a[1]),
        "raw_action_2_tzmax": float(a[2]),
        "raw_action_3_tprocoo": float(a[3]),
    }


def build_control_payload(mapped_action):
    """
    High-level action:
        - mechanical_cooling_on controls production/cooling pumps/cooling valves
        - fan_ratio controls AHU supply/return fans
        - tzmax_c controls zone cooling upper setpoint
        - tprocoo_c controls cooling supply temperature setpoints

    Heating is disabled for summer cooling-focused experiment.
    """
    payload = {}

    mech = mapped_action["mechanical_cooling_on"]
    fan = mapped_action["fan_ratio"]
    tzmax = mapped_action["tzmax_c"]
    tcoo = mapped_action["tprocoo_c"]

    # Zone cooling upper setpoint
    add_temp_override(payload, TZMAX_NZ, tzmax)
    add_temp_override(payload, TZMAX_SZ, tzmax)

    # Relax heating lower setpoint
    add_temp_override(payload, TZMIN_NZ, 15.0)
    add_temp_override(payload, TZMIN_SZ, 10.0)

    # Cooling production and distribution temperature setpoints
    add_temp_override(payload, TPRO_COO, tcoo)
    add_temp_override(payload, TSUP_AHU_COO_NZ, tcoo)
    add_temp_override(payload, TSUP_AHU_COO_SZ, tcoo)
    add_temp_override(payload, TSUP_EMI_COO_NZ, tcoo)
    add_temp_override(payload, TSUP_EMI_COO_SZ, tcoo)

    # Heating setpoints kept low/off
    add_temp_override(payload, TPRO_HEA, 20.0)
    add_temp_override(payload, TSUP_AHU_HEA_NZ, 20.0)
    add_temp_override(payload, TSUP_AHU_HEA_SZ, 20.0)
    add_temp_override(payload, TSUP_EMI_HEA_NZ, 20.0)
    add_temp_override(payload, TSUP_EMI_HEA_SZ, 20.0)

    # AHU air supply temperature setpoint
    # In mechanical cooling, use relatively cool supply air.
    # In free-cooling / fan-only mode, use neutral supply setpoint.
    if mech >= 0.5:
        add_temp_override(payload, TSUP_AHU_NZ, 16.0)
        add_temp_override(payload, TSUP_AHU_SZ, 16.0)
    else:
        add_temp_override(payload, TSUP_AHU_NZ, 25.0)
        add_temp_override(payload, TSUP_AHU_SZ, 25.0)

    # Cooling operation
    for k in COOLING_OPERATION_KEYS:
        add_override(payload, k, mech)

    # Heating off
    for k in HEATING_OFF_KEYS:
        add_override(payload, k, 0.0)

    # AHU fans
    for k in AHU_FAN_KEYS:
        add_override(payload, k, fan)

    # Bypass: allow ventilation/free-cooling path when fan is used without mechanical cooling.
    bypass = fan if mech < 0.5 else 0.0
    add_override(payload, BYPASS_NZ, bypass)
    add_override(payload, BYPASS_SZ, bypass)

    return payload


# ============================================================
# State extraction and reward terms
# ============================================================
def extract_state(payload):
    time_s = float(payload["time"])
    hour = get_hour_of_day(time_s)
    dow = get_day_of_week(time_s)
    occupied = is_occupied(time_s)

    tn_c = k_to_c(safe_get(payload, ZONE_NZ_KEY, np.nan))
    ts_c = k_to_c(safe_get(payload, ZONE_SZ_KEY, np.nan))
    tout_c = k_to_c(safe_get(payload, "weaSta_reaWeaTDryBul_y", np.nan))
    solar = safe_get(payload, "weaSta_reaWeaHGloHor_y", 0.0)

    zone_values = [tn_c, ts_c]
    zone_avg = float(np.nanmean(zone_values))
    zone_max = float(np.nanmax(zone_values))
    zone_min = float(np.nanmin(zone_values))

    lower_c, upper_c = get_comfort_bounds(time_s)

    hot_discomfort = sum(max(0.0, t - upper_c) ** 2 for t in zone_values if not np.isnan(t))
    cold_discomfort = sum(max(0.0, lower_c - t) ** 2 for t in zone_values if not np.isnan(t))
    comfort_violation = hot_discomfort + cold_discomfort

    cooling_power_w = get_power_sum(payload, COOLING_POWER_KEYS)
    heating_power_w = get_power_sum(payload, HEATING_POWER_KEYS)
    fan_power_w = get_power_sum(payload, FAN_POWER_KEYS)
    total_power_w = get_power_sum(payload, ALL_POWER_KEYS)

    energy_kwh = total_power_w * BOPTEST_STEP / 3600.0 / 1000.0

    tou_period, tou_price = get_tou_price_from_time(time_s)
    tou_cost = energy_kwh * tou_price

    return {
        "time_s": time_s,
        "hour_of_day": hour,
        "day_of_week": dow,
        "occupied": int(occupied),

        "TZon_North_C": tn_c,
        "TZon_South_C": ts_c,
        "zone_temp_avg_C": zone_avg,
        "zone_temp_max_C": zone_max,
        "zone_temp_min_C": zone_min,

        "comfort_lower_C": lower_c,
        "comfort_upper_C": upper_c,
        "comfort_violation_K2": comfort_violation,
        "hot_discomfort_K2": hot_discomfort,
        "cold_discomfort_K2": cold_discomfort,
        "comfort_violation_flag": int(comfort_violation > 0.0),

        "outdoor_temp_C": tout_c,
        "solar_global_W_m2": solar,

        "cooling_power_W": cooling_power_w,
        "heating_power_W": heating_power_w,
        "fan_power_W": fan_power_w,
        "total_hvac_power_W": total_power_w,

        "energy_kWh": energy_kwh,
        "tou_period": tou_period,
        "tou_price_$_per_kWh": tou_price,
        "step_electricity_cost_$": tou_cost,
    }


def make_observation(payload):
    st = extract_state(payload)

    time_s = st["time_s"]
    hour = st["hour_of_day"]
    dow = st["day_of_week"]

    _, price_now = get_tou_price_from_time(time_s)
    f_prices = future_price_features(time_s)

    t_next_occ = time_to_next_occupied_h(time_s)

    obs = np.array([
        (st["TZon_North_C"] - 24.0) / 10.0,
        (st["TZon_South_C"] - 24.0) / 10.0,
        (st["outdoor_temp_C"] - 20.0) / 20.0,
        st["solar_global_W_m2"] / 1000.0,

        np.sin(2.0 * np.pi * hour / 24.0),
        np.cos(2.0 * np.pi * hour / 24.0),
        np.sin(2.0 * np.pi * dow / 7.0),
        np.cos(2.0 * np.pi * dow / 7.0),

        float(st["occupied"]),
        price_now / 0.12727,

        f_prices[0] / 0.12727,   # next 1h mean price
        f_prices[1] / 0.12727,   # next 1h max price
        f_prices[2] / 0.12727,   # next 3h mean price
        f_prices[3] / 0.12727,   # next 3h max price
        f_prices[4] / 0.12727,   # next 6h mean price
        f_prices[5] / 0.12727,   # next 6h max price

        min(t_next_occ, 24.0) / 24.0,
    ], dtype=np.float32)

    obs = np.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=-5.0)
    obs = np.clip(obs, -5.0, 5.0)

    return obs


# ============================================================
# Gym environment
# ============================================================
class SimpleHydronicTOUEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, algo_name="rl", training=True):
        super().__init__()

        self.algo_name = algo_name
        self.training = training

        self.testid = select_testcase(max_retries=1)
        print(f"[{self.algo_name}] testid = {self.testid}")

        set_step(self.testid)

        self.inputs_meta = get_inputs_metadata(self.testid)

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(17,),
            dtype=np.float32,
        )

        self.payload = None
        self.rl_step = 0
        self.episode_index = 0

        self.ep_reward = 0.0
        self.ep_cost = 0.0
        self.ep_comfort = 0.0
        self.ep_energy = 0.0
        self.ep_comfort_violation_steps = 0
        self.ep_super_peak_cost = 0.0
        self.ep_super_peak_energy = 0.0

        self.completed_episodes = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.payload = initialize_case(self.testid)
        self.rl_step = 0
        self.episode_index += 1

        self.ep_reward = 0.0
        self.ep_cost = 0.0
        self.ep_comfort = 0.0
        self.ep_energy = 0.0
        self.ep_comfort_violation_steps = 0
        self.ep_super_peak_cost = 0.0
        self.ep_super_peak_energy = 0.0

        obs = make_observation(self.payload)
        info = {}

        return obs, info

    def step(self, action):
        mapped = map_action(action)
        control_payload = build_control_payload(mapped)
        control_payload = filter_payload_by_inputs(control_payload, self.inputs_meta)

        total_reward = 0.0
        total_cost = 0.0
        total_comfort = 0.0
        total_energy = 0.0
        comfort_violation_steps = 0
        super_peak_cost = 0.0
        super_peak_energy = 0.0

        last_state = None

        for _ in range(ACTION_REPEAT):
            self.payload = advance_case(self.testid, control_payload)
            st = extract_state(self.payload)

            step_cost = st["step_electricity_cost_$"]
            step_comfort = st["comfort_violation_K2"]

            step_reward = - step_cost - COMFORT_WEIGHT * step_comfort

            total_reward += step_reward
            total_cost += step_cost
            total_comfort += step_comfort
            total_energy += st["energy_kWh"]

            if step_comfort > 0:
                comfort_violation_steps += 1

            if st["tou_period"] == "super_peak":
                super_peak_cost += step_cost
                super_peak_energy += st["energy_kWh"]

            last_state = st

        self.rl_step += 1

        self.ep_reward += total_reward
        self.ep_cost += total_cost
        self.ep_comfort += total_comfort
        self.ep_energy += total_energy
        self.ep_comfort_violation_steps += comfort_violation_steps
        self.ep_super_peak_cost += super_peak_cost
        self.ep_super_peak_energy += super_peak_energy

        terminated = self.rl_step >= N_RL_STEPS_PER_EPISODE
        truncated = False

        obs = make_observation(self.payload)

        info = {
            "rl_step": self.rl_step,
            "cost": total_cost,
            "comfort": total_comfort,
            "energy_kWh": total_energy,
            "comfort_violation_steps": comfort_violation_steps,
            "mechanical_cooling_on": mapped["mechanical_cooling_on"],
            "fan_ratio": mapped["fan_ratio"],
            "tzmax_c": mapped["tzmax_c"],
            "tprocoo_c": mapped["tprocoo_c"],
        }

        if terminated:
            ep_summary = {
                "algo": self.algo_name,
                "episode": len(self.completed_episodes) + 1,
                "episode_reward": self.ep_reward,
                "tou_total_cost": self.ep_cost,
                "total_energy_kWh": self.ep_energy,
                "total_comfort_violation_K2": self.ep_comfort,
                "comfort_violation_hours": self.ep_comfort_violation_steps * BOPTEST_STEP / 3600.0,
                "super_peak_cost": self.ep_super_peak_cost,
                "super_peak_energy_kWh": self.ep_super_peak_energy,
                "avg_effective_price": self.ep_cost / self.ep_energy if self.ep_energy > 0 else np.nan,
            }

            self.completed_episodes.append(ep_summary)

            print(
                f"[{self.algo_name}] episode {ep_summary['episode']:02d} finished | "
                f"cost={ep_summary['tou_total_cost']:.2f}, "
                f"energy={ep_summary['total_energy_kWh']:.2f}, "
                f"comfort={ep_summary['total_comfort_violation_K2']:.2f}, "
                f"vio_h={ep_summary['comfort_violation_hours']:.2f}, "
                f"reward={ep_summary['episode_reward']:.2f}"
            )

        return obs, float(total_reward), terminated, truncated, info


# ============================================================
# Evaluation
# ============================================================
def evaluate_model(model, algo_name, out_detail_path):
    print(f"\n====================================================")
    print(f"Evaluating {algo_name}")
    print("====================================================")

    env = SimpleHydronicTOUEnv(algo_name=f"{algo_name}_eval", training=False)
    obs, _ = env.reset()

    rows = []

    for rl_i in range(N_RL_STEPS_PER_EPISODE):
        action, _ = model.predict(obs, deterministic=True)

        mapped = map_action(action)
        control_payload = build_control_payload(mapped)
        control_payload = filter_payload_by_inputs(control_payload, env.inputs_meta)

        for sub_i in range(ACTION_REPEAT):
            env.payload = advance_case(env.testid, control_payload)
            st = extract_state(env.payload)

            row = {
                "algo": algo_name,
                "rl_step": rl_i,
                "sub_step": sub_i,
                "boptest_step": rl_i * ACTION_REPEAT + sub_i,

                "mechanical_cooling_on": mapped["mechanical_cooling_on"],
                "fan_ratio": mapped["fan_ratio"],
                "tzmax_c": mapped["tzmax_c"],
                "tprocoo_c": mapped["tprocoo_c"],

                "raw_action_0_mech": mapped["raw_action_0_mech"],
                "raw_action_1_fan": mapped["raw_action_1_fan"],
                "raw_action_2_tzmax": mapped["raw_action_2_tzmax"],
                "raw_action_3_tprocoo": mapped["raw_action_3_tprocoo"],
            }
            row.update(st)
            rows.append(row)

        obs = make_observation(env.payload)

        if rl_i % 240 == 0:
            last = rows[-1]
            print(
                f"{algo_name} eval | "
                f"rl_step={rl_i:04d}, "
                f"time={last['time_s']:.0f}, "
                f"hour={last['hour_of_day']:.1f}, "
                f"price={last['tou_price_$_per_kWh']:.5f}, "
                f"period={last['tou_period']}, "
                f"TN={last['TZon_North_C']:.2f}, "
                f"TS={last['TZon_South_C']:.2f}, "
                f"P={last['total_hvac_power_W']:.1f}, "
                f"cost={last['step_electricity_cost_$']:.4f}"
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_detail_path, index=False, encoding="utf-8-sig")

    summary = summarize_eval_detail(df, algo_name)

    print(f"\n{algo_name} evaluation summary:")
    print(pd.DataFrame([summary]).T)

    return df, summary


def summarize_eval_detail(df, algo_name):
    occ = df[df["occupied"] == 1]
    unocc = df[df["occupied"] == 0]
    super_peak = df[df["tou_period"] == "super_peak"]
    peak = df[df["tou_period"] == "peak"]
    off_peak = df[df["tou_period"] == "off_peak"]

    def s(frame, col):
        return frame[col].sum() if len(frame) else 0.0

    def m(frame, col):
        return frame[col].mean() if len(frame) else np.nan

    def mx(frame, col):
        return frame[col].max() if len(frame) else np.nan

    return {
        "algo": algo_name,
        "duration_days": N_DAYS,
        "total_steps_15min": len(df),

        "tou_total_cost": s(df, "step_electricity_cost_$"),
        "total_energy_kWh": s(df, "energy_kWh"),
        "avg_effective_price": s(df, "step_electricity_cost_$") / s(df, "energy_kWh") if s(df, "energy_kWh") > 0 else np.nan,

        "off_peak_energy_kWh": s(off_peak, "energy_kWh"),
        "peak_energy_kWh": s(peak, "energy_kWh"),
        "super_peak_energy_kWh": s(super_peak, "energy_kWh"),

        "off_peak_cost": s(off_peak, "step_electricity_cost_$"),
        "peak_cost": s(peak, "step_electricity_cost_$"),
        "super_peak_cost": s(super_peak, "step_electricity_cost_$"),

        "total_comfort_violation_K2": s(df, "comfort_violation_K2"),
        "comfort_violation_hours": (df["comfort_violation_K2"] > 0).sum() * BOPTEST_STEP / 3600.0,

        "occupied_comfort_violation_K2": s(occ, "comfort_violation_K2"),
        "occupied_violation_hours": (occ["comfort_violation_K2"] > 0).sum() * BOPTEST_STEP / 3600.0 if len(occ) else 0.0,
        "occupied_mean_zone_temp_C": m(occ, "zone_temp_avg_C"),
        "occupied_max_zone_temp_C": mx(occ, "zone_temp_max_C"),

        "unoccupied_comfort_violation_K2": s(unocc, "comfort_violation_K2"),
        "unoccupied_violation_hours": (unocc["comfort_violation_K2"] > 0).sum() * BOPTEST_STEP / 3600.0 if len(unocc) else 0.0,
        "unoccupied_mean_zone_temp_C": m(unocc, "zone_temp_avg_C"),
        "unoccupied_max_zone_temp_C": mx(unocc, "zone_temp_max_C"),

        "mean_mechanical_cooling_on": m(df, "mechanical_cooling_on"),
        "mean_fan_ratio": m(df, "fan_ratio"),
        "mean_tzmax_c": m(df, "tzmax_c"),
        "mean_tprocoo_c": m(df, "tprocoo_c"),

        "mean_total_power_W": m(df, "total_hvac_power_W"),
        "max_total_power_W": mx(df, "total_hvac_power_W"),
        "cooling_energy_kWh": s(df, "energy_kWh"),  # total already includes all official power outputs
    }


# ============================================================
# Main training pipeline
# ============================================================
def train_ppo():
    print("\n====================================================")
    print("Training PPO")
    print("====================================================")

    env = SimpleHydronicTOUEnv(algo_name="PPO_train", training=True)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=128,
        batch_size=64,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        seed=SEED,
    )

    model.learn(total_timesteps=TOTAL_TRAIN_TIMESTEPS)
    model.save(MODEL_PPO)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(OUT_PPO_EPISODES, index=False, encoding="utf-8-sig")

    print("Saved PPO model:", MODEL_PPO)
    print("Saved PPO episode log:", OUT_PPO_EPISODES)

    return model, ep


def train_sac():
    print("\n====================================================")
    print("Training SAC")
    print("====================================================")

    env = SimpleHydronicTOUEnv(algo_name="SAC_train", training=True)

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=50000,
        learning_starts=200,
        batch_size=64,
        tau=0.005,
        gamma=0.995,
        train_freq=(1, "step"),
        gradient_steps=1,
        ent_coef="auto",
        verbose=1,
        seed=SEED,
    )

    model.learn(total_timesteps=TOTAL_TRAIN_TIMESTEPS)
    model.save(MODEL_SAC)

    ep = pd.DataFrame(env.completed_episodes)
    ep.to_csv(OUT_SAC_EPISODES, index=False, encoding="utf-8-sig")

    print("Saved SAC model:", MODEL_SAC)
    print("Saved SAC episode log:", OUT_SAC_EPISODES)

    return model, ep


def main():
    print("\n====================================================")
    print("9-3 simple_hydronic TOU RL training: PPO + SAC")
    print("TESTCASE:", TESTCASE_NAME)
    print("START_TIME_S:", START_TIME_S)
    print("N_DAYS:", N_DAYS)
    print("BOPTEST_STEP:", BOPTEST_STEP)
    print("ACTION_REPEAT:", ACTION_REPEAT)
    print("N_RL_STEPS_PER_EPISODE:", N_RL_STEPS_PER_EPISODE)
    print("N_TRAIN_EPISODES:", N_TRAIN_EPISODES)
    print("TOTAL_TRAIN_TIMESTEPS per algorithm:", TOTAL_TRAIN_TIMESTEPS)
    print("Reward = -cost - COMFORT_WEIGHT * comfort")
    print("COMFORT_WEIGHT:", COMFORT_WEIGHT)
    print("====================================================")

    if not wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    ppo_model, ppo_ep = train_ppo()
    sac_model, sac_ep = train_sac()

    ppo_detail, ppo_summary = evaluate_model(
        ppo_model,
        "PPO",
        OUT_PPO_EVAL_DETAIL,
    )

    sac_detail, sac_summary = evaluate_model(
        sac_model,
        "SAC",
        OUT_SAC_EVAL_DETAIL,
    )

    comparison = pd.DataFrame([ppo_summary, sac_summary])
    comparison.to_csv(OUT_COMPARISON, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("9-3 finished.")
    print("Saved files:")
    print(OUT_PPO_EPISODES)
    print(OUT_SAC_EPISODES)
    print(OUT_PPO_EVAL_DETAIL)
    print(OUT_SAC_EVAL_DETAIL)
    print(OUT_COMPARISON)
    print(MODEL_PPO)
    print(MODEL_SAC)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 360)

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

    print("\nFinal comparison:")
    print(comparison[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()