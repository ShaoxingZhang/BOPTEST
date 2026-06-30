import time
import json
import subprocess
from pathlib import Path

import requests
import numpy as np
import pandas as pd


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

# 与 6-1 保持一致，先跑 3 天；后续正式可改成 5 或 7 天
N_DAYS = 3
N_STEPS = N_DAYS * 24 * 4

# 是否启用动态电价场景
USE_DYNAMIC_PRICE = True
PRICE_SCENARIO = "dynamic"
FALLBACK_CONSTANT_PRICE = 0.094

# 未来电价窗口
FUTURE_PRICE_HOURS = 24
FUTURE_PRICE_STEPS = int(FUTURE_PRICE_HOURS * 3600 / STEP)

# complex_air 官方占用时段：
# 工作日 6:00-22:00，周六 6:00-18:00，周日非占用
OCC_COMFORT_LOWER_C = 20.0
OCC_COMFORT_UPPER_C = 26.0
UNOCC_COMFORT_LOWER_C = 18.0
UNOCC_COMFORT_UPPER_C = 30.0

# 控制范围
SAT_MIN_C = 12.0
SAT_MAX_C = 18.0
SAT_INITIAL_C = 18.0

CHW_MIN_C = 6.0
CHW_MAX_C = 12.0
CHW_INITIAL_C = 12.0

MAX_SAT_DELTA_C = 0.5
MAX_CHW_DELTA_C = 0.5

# 控制点
FLOORS = ["floor1", "floor2", "floor3"]

AHU_SAT_KEYS = {
    "floor1": ("floor1_TSupAirSet_activate", "floor1_TSupAirSet_u"),
    "floor2": ("floor2_TSupAirSet_activate", "floor2_TSupAirSet_u"),
    "floor3": ("floor3_TSupAirSet_activate", "floor3_TSupAirSet_u"),
}

CHW_SET_ACTIVATE = "oveChiWatSys_TWSet_activate"
CHW_SET_U = "oveChiWatSys_TWSet_u"

OUT_DETAIL = SCRIPT_DIR / "complex_air_rule_sat_chw_tests.csv"
OUT_SUMMARY = SCRIPT_DIR / "complex_air_rule_sat_chw_summary.csv"
OUT_MEAS_META = SCRIPT_DIR / "measurements_complex_air_rule.json"

SESSION = requests.Session()
SESSION.trust_env = False


# ============================================================
# Command helpers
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
            print(f"{TESTCASE} not found in /testcases. Running provision...")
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
    # 假设 time=0 为周一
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
# BOPTEST API
# ============================================================
def select_testcase(max_retries=2):
    for attempt in range(1, max_retries + 1):
        try:
            print(f"\nSelecting testcase: {TESTCASE}, attempt {attempt}/{max_retries}")

            r = SESSION.post(
                f"{BASE_URL}/testcases/{TESTCASE}/select",
                timeout=150,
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

    for p in payloads:
        try:
            r = SESSION.put(
                f"{BASE_URL}/scenario/{testid}",
                json=p,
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


def advance(testid, payload):
    r = SESSION.post(
        f"{BASE_URL}/advance/{testid}",
        json=payload,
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

    OUT_MEAS_META.write_text(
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
    horizon = N_STEPS * STEP + FUTURE_PRICE_HOURS * 3600 + 3600
    interval = STEP

    times = np.arange(
        start_time_s,
        start_time_s + horizon + interval,
        interval,
        dtype=float,
    )

    price_values = np.array([synthetic_tou_price(t) for t in times], dtype=float)
    use_boptest_price = False
    price_point = None

    if USE_DYNAMIC_PRICE:
        price_point = get_forecast_points(testid)

    if price_point is None:
        print("Using fallback TOU price.")
        return times, price_values, use_boptest_price, "fallback"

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

            use_boptest_price = True
            print(
                f"Using BOPTEST price. "
                f"min={values.min():.4f}, max={values.max():.4f}, mean={values.mean():.4f}"
            )
            return forecast_times, values, use_boptest_price, price_point

        except Exception as e:
            print(f"Could not parse forecast response: {e}")

    print("Using fallback TOU price.")
    return times, price_values, use_boptest_price, "fallback"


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
    low_price_flag = int(current_price <= mean_24h)

    return {
        "electricity_price": current_price,
        "mean_price_24h": mean_24h,
        "max_price_24h": max_24h,
        "high_price_threshold": high_threshold,
        "high_price_flag": high_price_flag,
        "low_price_flag": low_price_flag,
        "time_to_next_high_price_h": time_to_next_high_h,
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
# Control and rule logic
# ============================================================
def build_control_payload(ahu_sat_c, chw_supply_c):
    payload = {}

    for floor in FLOORS:
        act_key, u_key = AHU_SAT_KEYS[floor]
        payload[act_key] = 1
        payload[u_key] = c_to_k(ahu_sat_c)

    payload[CHW_SET_ACTIVATE] = 1
    payload[CHW_SET_U] = c_to_k(chw_supply_c)

    return payload


def limit_rate(target, current, max_delta):
    if target > current + max_delta:
        return current + max_delta
    if target < current - max_delta:
        return current - max_delta
    return target


def decide_next_setpoints(
    time_s,
    zone_max_c,
    zone_min_c,
    zone_avg_c,
    current_sat_c,
    current_chw_c,
    price_features,
):
    occupied = is_occupied_complex_air(time_s)
    high_price = price_features["high_price_flag"] == 1
    low_price = price_features["low_price_flag"] == 1
    time_to_peak_h = price_features["time_to_next_high_price_h"]

    target_sat = current_sat_c
    target_chw = current_chw_c
    reason = "hold"

    # --------------------------------------------------------
    # Safety first: occupied comfort protection
    # --------------------------------------------------------
    if occupied and zone_max_c > 26.6:
        target_sat = 12.0
        target_chw = 6.0
        reason = "occupied_hot_strong_cooling"

    elif occupied and zone_max_c > 26.2:
        target_sat = max(SAT_MIN_C, current_sat_c - 1.0)
        target_chw = max(CHW_MIN_C, current_chw_c - 1.0)
        reason = "occupied_hot_moderate_cooling"

    elif occupied and zone_min_c < 19.8:
        target_sat = min(SAT_MAX_C, current_sat_c + 1.0)
        target_chw = min(CHW_MAX_C, current_chw_c + 1.0)
        reason = "occupied_overcooling_relief"

    # --------------------------------------------------------
    # Price-aware operation
    # --------------------------------------------------------
    elif high_price and zone_max_c < 25.8:
        # 高价且舒适安全：提高 SAT 和 CHW，减少冷源负荷
        target_sat = SAT_MAX_C
        target_chw = CHW_MAX_C
        reason = "high_price_save_energy"

    elif low_price and time_to_peak_h <= 4.0 and occupied and 22.0 < zone_avg_c < 25.0:
        # 高价前低价窗口：适度预冷，但不激进
        target_sat = 16.0
        target_chw = 10.0
        reason = "low_price_pre_cooling_before_peak"

    elif low_price and time_to_peak_h <= 4.0 and (not occupied) and zone_avg_c > 23.5:
        # 非占用低价预冷，更保守一点
        target_sat = 16.0
        target_chw = 10.0
        reason = "unoccupied_pre_cooling_before_peak"

    # --------------------------------------------------------
    # Normal energy-saving operation
    # --------------------------------------------------------
    elif zone_max_c < 25.2 and zone_min_c > 20.3:
        target_sat = SAT_MAX_C
        target_chw = CHW_MAX_C
        reason = "comfort_safe_high_sat_high_chw"

    elif zone_max_c < 25.8 and zone_min_c > 20.0:
        target_sat = min(SAT_MAX_C, current_sat_c + 0.5)
        target_chw = min(CHW_MAX_C, current_chw_c + 0.5)
        reason = "comfort_margin_small_energy_saving"

    else:
        reason = "hold_balance"

    # 物理范围
    target_sat = clip(target_sat, SAT_MIN_C, SAT_MAX_C)
    target_chw = clip(target_chw, CHW_MIN_C, CHW_MAX_C)

    # 每步变化限制
    next_sat = limit_rate(target_sat, current_sat_c, MAX_SAT_DELTA_C)
    next_chw = limit_rate(target_chw, current_chw_c, MAX_CHW_DELTA_C)

    next_sat = clip(next_sat, SAT_MIN_C, SAT_MAX_C)
    next_chw = clip(next_chw, CHW_MIN_C, CHW_MAX_C)

    return next_sat, next_chw, reason, target_sat, target_chw


# ============================================================
# Data extraction
# ============================================================
def extract_row(
    payload,
    step_index,
    current_sat_c,
    current_chw_c,
    next_sat_c,
    next_chw_c,
    rule_reason,
    target_sat_c,
    target_chw_c,
    zone_temp_keys,
    power_keys,
    cold_source_power_keys,
    fan_power_keys,
    pump_power_keys,
    chw_supply_temp_keys,
    chw_return_temp_keys,
    price_times,
    price_values,
    use_boptest_price,
    price_point_name,
):
    time_s = payload["time"]
    hour = get_hour_of_day(time_s)
    dow = get_day_of_week(time_s)
    occupied = is_occupied_complex_air(time_s)
    lower_c, upper_c = get_comfort_bounds(time_s)

    zone_temps_c = [k_to_c(payload[k]) for k in zone_temp_keys if k in payload]
    total_discomfort, zone_discomforts = calc_discomfort(zone_temps_c, lower_c, upper_c)

    total_power_w = sum(float(safe_get(payload, k, 0.0)) for k in power_keys)
    cold_source_power_w = sum(float(safe_get(payload, k, 0.0)) for k in cold_source_power_keys)
    fan_power_w = sum(float(safe_get(payload, k, 0.0)) for k in fan_power_keys)
    pump_power_w = sum(float(safe_get(payload, k, 0.0)) for k in pump_power_keys)

    energy_kwh = total_power_w * STEP / 3600 / 1000
    cold_source_energy_kwh = cold_source_power_w * STEP / 3600 / 1000
    fan_energy_kwh = fan_power_w * STEP / 3600 / 1000
    pump_energy_kwh = pump_power_w * STEP / 3600 / 1000

    price_features = get_price_features(time_s, price_times, price_values)
    electricity_price = price_features["electricity_price"]
    electricity_cost = energy_kwh * electricity_price

    chw_sup_temps_c = [k_to_c(payload[k]) for k in chw_supply_temp_keys if k in payload]
    chw_ret_temps_c = [k_to_c(payload[k]) for k in chw_return_temp_keys if k in payload]

    row = {
        "case": "rule_sat_chw_price",
        "step": step_index,
        "time_s": time_s,
        "day_of_week": dow,
        "hour_of_day": hour,
        "occupied": int(occupied),

        "current_sat_C": current_sat_c,
        "current_chw_supply_setpoint_C": current_chw_c,
        "target_sat_C": target_sat_c,
        "target_chw_supply_setpoint_C": target_chw_c,
        "next_sat_C": next_sat_c,
        "next_chw_supply_setpoint_C": next_chw_c,
        "rule_reason": rule_reason,

        "num_zone_temps": len(zone_temps_c),
        "zone_temp_avg_C": float(np.mean(zone_temps_c)),
        "zone_temp_max_C": float(np.max(zone_temps_c)),
        "zone_temp_min_C": float(np.min(zone_temps_c)),

        "comfort_lower_C": lower_c,
        "comfort_upper_C": upper_c,
        "temp_discomfort_K2": total_discomfort,
        "comfort_violation": int(total_discomfort > 0),

        "total_hvac_power_W": total_power_w,
        "cold_source_power_W_sum": cold_source_power_w,
        "fan_power_W_sum": fan_power_w,
        "pump_power_W_sum": pump_power_w,

        "energy_kWh": energy_kwh,
        "cold_source_energy_kWh": cold_source_energy_kwh,
        "fan_energy_kWh": fan_energy_kwh,
        "pump_energy_kWh": pump_energy_kwh,

        "electricity_price": electricity_price,
        "electricity_cost": electricity_cost,
        "high_price_flag": price_features["high_price_flag"],
        "low_price_flag": price_features["low_price_flag"],
        "high_price_threshold": price_features["high_price_threshold"],
        "time_to_next_high_price_h": price_features["time_to_next_high_price_h"],
        "mean_price_24h": price_features["mean_price_24h"],
        "max_price_24h": price_features["max_price_24h"],
        "use_boptest_price": int(use_boptest_price),
        "price_point_name": price_point_name,

        "measured_chw_supply_temp_C": np.nan if len(chw_sup_temps_c) == 0 else float(np.mean(chw_sup_temps_c)),
        "measured_chw_return_temp_C": np.nan if len(chw_ret_temps_c) == 0 else float(np.mean(chw_ret_temps_c)),
    }

    for idx, k in enumerate(zone_temp_keys):
        if k in payload:
            row[f"zone_{idx+1}_key"] = k
            row[f"zone_{idx+1}_temp_C"] = k_to_c(payload[k])
            row[f"zone_{idx+1}_discomfort"] = zone_discomforts[idx]
            row[f"zone_{idx+1}_violation"] = int(zone_discomforts[idx] > 0)

    return row


# ============================================================
# Summary
# ============================================================
def make_summary(df):
    high = df[df["high_price_flag"] == 1]
    low = df[df["high_price_flag"] == 0]
    occ = df[df["occupied"] == 1]
    unocc = df[df["occupied"] == 0]

    summary = {
        "case": "rule_sat_chw_price",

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

        "mean_sat_C": df["current_sat_C"].mean(),
        "min_sat_C": df["current_sat_C"].min(),
        "max_sat_C": df["current_sat_C"].max(),

        "mean_chw_supply_setpoint_C": df["current_chw_supply_setpoint_C"].mean(),
        "min_chw_supply_setpoint_C": df["current_chw_supply_setpoint_C"].min(),
        "max_chw_supply_setpoint_C": df["current_chw_supply_setpoint_C"].max(),

        "mean_sat_high_price_C": high["current_sat_C"].mean() if len(high) else np.nan,
        "mean_sat_non_high_price_C": low["current_sat_C"].mean() if len(low) else np.nan,

        "mean_chw_high_price_C": high["current_chw_supply_setpoint_C"].mean() if len(high) else np.nan,
        "mean_chw_non_high_price_C": low["current_chw_supply_setpoint_C"].mean() if len(low) else np.nan,

        "mean_power_high_price_W": high["total_hvac_power_W"].mean() if len(high) else np.nan,
        "mean_power_non_high_price_W": low["total_hvac_power_W"].mean() if len(low) else np.nan,

        "mean_total_hvac_power_W": df["total_hvac_power_W"].mean(),
        "max_total_hvac_power_W": df["total_hvac_power_W"].max(),

        "avg_electricity_price": df["electricity_price"].mean(),
        "max_electricity_price": df["electricity_price"].max(),
        "min_electricity_price": df["electricity_price"].min(),

        "use_boptest_price": df["use_boptest_price"].max(),
        "price_point_name": df["price_point_name"].iloc[0],
    }

    reason_counts = df["rule_reason"].value_counts().to_dict()
    for reason, count in reason_counts.items():
        summary[f"rule_count_{reason}"] = count

    return pd.DataFrame([summary])


# ============================================================
# Main runner
# ============================================================
def main():
    if RESET_BOPTEST_BEFORE_SELECT:
        reset_boptest_services()

    if not wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    testid = select_testcase(max_retries=2)
    set_step(testid)
    set_scenario(testid)

    print("\nQuerying measurements metadata...")
    meas_meta = get_measurements_metadata(testid)

    print("\nInitializing once for key detection and price forecast...")
    first_payload = initialize_case(testid)

    zone_temp_keys = detect_zone_temperature_keys(meas_meta, first_payload)
    power_keys = detect_power_keys(meas_meta, first_payload)

    cold_source_power_keys, fan_power_keys, pump_power_keys, other_power_keys = classify_power_keys(power_keys)
    chw_supply_temp_keys, chw_return_temp_keys = detect_chw_temp_keys(meas_meta)

    print("\nPower key classification:")
    print("Cold source keys:", cold_source_power_keys)
    print("Fan keys:", fan_power_keys)
    print("Pump keys:", pump_power_keys)
    print("Other power keys:", other_power_keys)
    print("CHW supply temp keys:", chw_supply_temp_keys)
    print("CHW return temp keys:", chw_return_temp_keys)

    price_times, price_values, use_boptest_price, price_point_name = prepare_price_series(
        testid=testid,
        start_time_s=first_payload["time"],
    )

    print("\n====================================================")
    print("Running 6-2 rule-based SAT + CHW control")
    print("====================================================")

    payload = initialize_case(testid)

    current_sat = SAT_INITIAL_C
    current_chw = CHW_INITIAL_C

    rows = []

    for i in range(N_STEPS):
        control_payload = build_control_payload(
            ahu_sat_c=current_sat,
            chw_supply_c=current_chw,
        )

        payload = advance(testid, control_payload)

        zone_temps_c = [k_to_c(payload[k]) for k in zone_temp_keys if k in payload]
        zone_max = float(np.max(zone_temps_c))
        zone_min = float(np.min(zone_temps_c))
        zone_avg = float(np.mean(zone_temps_c))

        price_features = get_price_features(
            payload["time"],
            price_times,
            price_values,
        )

        next_sat, next_chw, reason, target_sat, target_chw = decide_next_setpoints(
            time_s=payload["time"],
            zone_max_c=zone_max,
            zone_min_c=zone_min,
            zone_avg_c=zone_avg,
            current_sat_c=current_sat,
            current_chw_c=current_chw,
            price_features=price_features,
        )

        row = extract_row(
            payload=payload,
            step_index=i,
            current_sat_c=current_sat,
            current_chw_c=current_chw,
            next_sat_c=next_sat,
            next_chw_c=next_chw,
            rule_reason=reason,
            target_sat_c=target_sat,
            target_chw_c=target_chw,
            zone_temp_keys=zone_temp_keys,
            power_keys=power_keys,
            cold_source_power_keys=cold_source_power_keys,
            fan_power_keys=fan_power_keys,
            pump_power_keys=pump_power_keys,
            chw_supply_temp_keys=chw_supply_temp_keys,
            chw_return_temp_keys=chw_return_temp_keys,
            price_times=price_times,
            price_values=price_values,
            use_boptest_price=use_boptest_price,
            price_point_name=price_point_name,
        )

        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"dow={row['day_of_week']}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"occ={row['occupied']}, "
                f"price={row['electricity_price']:.4f}, "
                f"high={row['high_price_flag']}, "
                f"SAT={current_sat:.1f}, "
                f"CHW={current_chw:.1f}, "
                f"Tz_max={row['zone_temp_max_C']:.2f}°C, "
                f"Tz_min={row['zone_temp_min_C']:.2f}°C, "
                f"Ptot={row['total_hvac_power_W']:.1f} W, "
                f"reason={reason}"
            )

        current_sat = next_sat
        current_chw = next_chw

        if i > 0 and i % 96 == 0:
            pd.DataFrame(rows).to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

    df = pd.DataFrame(rows)
    summary = make_summary(df)

    df.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("6-2 rule-based SAT + CHW control finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print(OUT_MEAS_META)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 280)
    print(summary.T)


if __name__ == "__main__":
    main()