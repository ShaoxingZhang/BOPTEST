from pathlib import Path
import time
import requests
import numpy as np
import pandas as pd

import train_complex_air_ppo_sat_chw as base


# ============================================================
# 9-1D: Input effectiveness test for multizone_office_simple_hydronic
#
# Purpose:
#   Diagnose whether the selected control inputs actually affect:
#     - zone temperatures
#     - HVAC power
#     - cooling/heating/pump/fan operation
#
# Cases:
#   1. default_empty_control
#   2. setpoint_only_aggressive_cooling
#   3. force_on_aggressive_cooling
#   4. force_on_relaxed_cooling
#   5. force_off_no_hvac
#
# No warmup, consistent with previous runs.
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

API_URL = "http://127.0.0.1:8000"
TESTCASE_NAME = "multizone_office_simple_hydronic"

START_TIME_S = 18338400
WARMUP_PERIOD_S = 0

STEP = 900

# 先用2天验证输入是否生效，确认后再改成14天
N_DAYS = 2
N_STEPS = N_DAYS * 24 * 4

OUT_DETAIL = SCRIPT_DIR / "simple_hydronic_9_1D_input_effect_detail.csv"
OUT_SUMMARY = SCRIPT_DIR / "simple_hydronic_9_1D_input_effect_summary.csv"
OUT_DAILY = SCRIPT_DIR / "simple_hydronic_9_1D_input_effect_daily.csv"


# ============================================================
# Comfort bounds for evaluation
# ============================================================
OCC_LOWER_C = 20.0
OCC_UPPER_C = 26.0

UNOCC_LOWER_C = 18.0
UNOCC_UPPER_C = 30.0


# ============================================================
# Input names from BOPTEST docs
# ============================================================
INPUT_TZMAX_NZ = "bms_oveTZonSetMaxNz_u"
INPUT_TZMAX_SZ = "bms_oveTZonSetMaxSz_u"
INPUT_TZMIN_NZ = "bms_oveTZonSetMinNz_u"
INPUT_TZMIN_SZ = "bms_oveTZonSetMinSz_u"

INPUT_TPRO_COO = "bms_oveTProCoo_u"
INPUT_TPRO_HEA = "bms_oveTProHea_u"

INPUT_TSUP_AHU_COO_NZ = "bms_oveTSupAhuCooNz_u"
INPUT_TSUP_AHU_COO_SZ = "bms_oveTSupAhuCooSz_u"
INPUT_TSUP_AHU_HEA_NZ = "bms_oveTSupAhuHeaNz_u"
INPUT_TSUP_AHU_HEA_SZ = "bms_oveTSupAhuHeaSz_u"

INPUT_TSUP_AHU_NZ = "bms_oveTSupAhuNz_u"
INPUT_TSUP_AHU_SZ = "bms_oveTSupAhuSz_u"

INPUT_TSUP_EMI_COO_NZ = "bms_oveTSupEmiCooNz_u"
INPUT_TSUP_EMI_COO_SZ = "bms_oveTSupEmiCooSz_u"
INPUT_TSUP_EMI_HEA_NZ = "bms_oveTSupEmiHeaNz_u"
INPUT_TSUP_EMI_HEA_SZ = "bms_oveTSupEmiHeaSz_u"

PUMP_FAN_INPUTS = [
    # AHU cooling / heating pump activation
    "bms_ovePrfAhuCooNz_u",
    "bms_ovePrfAhuCooSz_u",
    "bms_ovePrfAhuHeaNz_u",
    "bms_ovePrfAhuHeaSz_u",

    # AHU fans
    "bms_ovePrfAhuRetNz_u",
    "bms_ovePrfAhuRetSz_u",
    "bms_ovePrfAhuSupNz_u",
    "bms_ovePrfAhuSupSz_u",

    # Emission cooling / heating pump activation
    "bms_ovePrfEmiCooNz_u",
    "bms_ovePrfEmiCooSz_u",
    "bms_ovePrfEmiHeaNz_u",
    "bms_ovePrfEmiHeaSz_u",

    # Production system pump activation
    "bms_ovePrfProCoo_u",
    "bms_ovePrfProHea_u",
]

VALVE_INPUTS = [
    "bms_oveValPosAhuCooNz_u",
    "bms_oveValPosAhuCooSz_u",
    "bms_oveValPosAhuHeaNz_u",
    "bms_oveValPosAhuHeaSz_u",

    "bms_oveValPosEmiCooNz_u",
    "bms_oveValPosEmiCooSz_u",
    "bms_oveValPosEmiHeaNz_u",
    "bms_oveValPosEmiHeaSz_u",
]

BYPASS_INPUTS = [
    "bms_oveByPassNz_u",
    "bms_oveByPassSz_u",
]


# ============================================================
# Helpers
# ============================================================
def c_to_k(c):
    return float(c) + 273.15


def k_to_c(k):
    return float(k) - 273.15


def safe_get(payload, key, default=np.nan):
    try:
        return payload.get(key, default)
    except Exception:
        return default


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
        raise ValueError(f"Unsupported method: {method}")

    r.raise_for_status()

    try:
        return r.json()
    except Exception:
        return {}


def select_testcase(max_retries=1):
    for i in range(1, max_retries + 1):
        try:
            print(f"Selecting testcase {TESTCASE_NAME}, attempt {i}/{max_retries}")
            data = request_json(
                "post",
                f"/testcases/{TESTCASE_NAME}/select",
                timeout=900,
            )
            payload = unwrap_payload(data)

            if isinstance(payload, dict) and "testid" in payload:
                testid = payload["testid"]
            elif isinstance(data, dict) and "testid" in data:
                testid = data["testid"]
            elif isinstance(payload, str):
                testid = payload
            else:
                raise RuntimeError(f"Cannot parse testid from response: {data}")

            print("Selected testid:", testid)
            return testid

        except Exception as e:
            print("[WARN] select failed:", e)
            time.sleep(5)

    raise RuntimeError("Failed to select testcase.")


def set_step(testid, step=STEP):
    for method in ["put", "post"]:
        try:
            request_json(method, f"/step/{testid}", {"step": step}, timeout=120)
            print("Step set to", step, "s")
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
            data = request_json(
                method,
                f"/initialize/{testid}",
                body,
                timeout=300,
            )
            payload = unwrap_payload(data)

            if isinstance(payload, dict) and "time" in payload:
                return payload
            if isinstance(data, dict) and "time" in data:
                return data

        except Exception as e:
            last_error = e
            print(f"[WARN] {method.upper()} /initialize failed:", e)

    raise RuntimeError(f"Failed to initialize case: {last_error}")


def advance_case(testid, control_payload):
    data = request_json(
        "post",
        f"/advance/{testid}",
        control_payload,
        timeout=300,
    )
    payload = unwrap_payload(data)

    if not isinstance(payload, dict):
        raise RuntimeError(f"Cannot parse advance payload: {data}")

    return payload


# ============================================================
# Schedule and comfort
# ============================================================
def is_occupied_simple_hydronic(time_s):
    """
    Official-like schedule:
    weekday occupied 07:00-19:00.
    Assumes base.get_day_of_week: 0=Mon, ..., 6=Sun.
    """
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)
    is_weekday = dow in [0, 1, 2, 3, 4]
    return bool(is_weekday and (7.0 <= hour < 19.0))


def get_comfort_bounds(time_s):
    if is_occupied_simple_hydronic(time_s):
        return OCC_LOWER_C, OCC_UPPER_C
    return UNOCC_LOWER_C, UNOCC_UPPER_C


# ============================================================
# Metadata / key detection
# ============================================================
def try_get_inputs_metadata(testid):
    print("\nTrying to query inputs metadata...")
    for path in [f"/inputs/{testid}", f"/inputs/{testid}/"]:
        try:
            data = request_json("get", path, timeout=120)
            payload = unwrap_payload(data)
            print("Inputs metadata query succeeded:", path)

            if isinstance(payload, dict):
                print("Number of input points:", len(payload))
                print("First 20 input keys:")
                for k in list(payload.keys())[:20]:
                    print(" ", k)
            else:
                print("Inputs payload:", type(payload), payload)

            return payload
        except Exception as e:
            print("[WARN] inputs query failed:", path, e)

    return None


def detect_keys(testid):
    print("\nQuerying metadata and detecting keys...")

    inputs_meta = try_get_inputs_metadata(testid)

    meas_meta = base.get_measurements_metadata(testid)
    first_payload = initialize_case(testid)

    zone_temp_keys = base.detect_zone_temperature_keys(meas_meta, first_payload)
    power_keys = base.detect_power_keys(meas_meta, first_payload)

    cold_source_power_keys, fan_power_keys, pump_power_keys, other_power_keys = base.classify_power_keys(power_keys)

    # Add broad power key diagnostics for simple_hydronic.
    raw_power_like_keys = [
        k for k in first_payload.keys()
        if ("P" in k or "Pow" in k or "power" in k.lower() or "ele" in k.lower())
    ]

    try:
        price_times, price_values, use_boptest_price, price_point_name = base.prepare_price_series(
            testid=testid,
            start_time_s=first_payload["time"],
        )
    except Exception as e:
        print("[WARN] prepare_price_series failed, using flat fallback price:", e)
        price_times = np.arange(first_payload["time"], first_payload["time"] + 365 * 24 * 3600, STEP)
        price_values = np.ones_like(price_times, dtype=float) * 0.1
        price_point_name = "fallback_flat_price"

    print("zone_temp_keys:", len(zone_temp_keys), zone_temp_keys[:20])
    print("power_keys:", len(power_keys), power_keys[:20])
    print("cold_source_power_keys:", cold_source_power_keys)
    print("fan_power_keys:", fan_power_keys)
    print("pump_power_keys:", pump_power_keys)
    print("other power-like keys in payload:", raw_power_like_keys[:50])
    print("price_point_name:", price_point_name)

    return {
        "inputs_meta": inputs_meta,
        "meas_meta": meas_meta,
        "zone_temp_keys": zone_temp_keys,
        "power_keys": power_keys,
        "cold_source_power_keys": cold_source_power_keys,
        "fan_power_keys": fan_power_keys,
        "pump_power_keys": pump_power_keys,
        "raw_power_like_keys": raw_power_like_keys,
        "price_times": price_times,
        "price_values": price_values,
        "price_point_name": price_point_name,
    }


def get_zone_temps(payload, keys):
    vals = []
    for k in keys["zone_temp_keys"]:
        if k in payload:
            try:
                vals.append(k_to_c(payload[k]))
            except Exception:
                pass

    if len(vals) == 0:
        vals = [np.nan]

    return vals


# ============================================================
# Control payloads for diagnostic cases
# ============================================================
def payload_default_empty():
    return {}


def payload_setpoint_only_aggressive_cooling():
    """
    Only override high-level setpoints:
      - TzMax = 24 C
      - cooling production supply temperature = 8 C
    No forced fans/pumps/valves.
    """
    return {
        INPUT_TZMAX_NZ: c_to_k(24.0),
        INPUT_TZMAX_SZ: c_to_k(24.0),

        INPUT_TZMIN_NZ: c_to_k(15.0),
        INPUT_TZMIN_SZ: c_to_k(10.0),

        INPUT_TPRO_COO: c_to_k(8.0),

        INPUT_TSUP_AHU_COO_NZ: c_to_k(8.0),
        INPUT_TSUP_AHU_COO_SZ: c_to_k(8.0),
        INPUT_TSUP_EMI_COO_NZ: c_to_k(8.0),
        INPUT_TSUP_EMI_COO_SZ: c_to_k(8.0),

        INPUT_TSUP_AHU_NZ: c_to_k(16.0),
        INPUT_TSUP_AHU_SZ: c_to_k(16.0),
    }


def payload_force_on_aggressive_cooling():
    """
    Aggressive cooling plus forced fans, cooling pumps and cooling valves.
    Heating devices are forced off.
    """
    payload = payload_setpoint_only_aggressive_cooling()

    # Cooling side on
    payload.update({
        "bms_ovePrfAhuCooNz_u": 1.0,
        "bms_ovePrfAhuCooSz_u": 1.0,
        "bms_ovePrfEmiCooNz_u": 1.0,
        "bms_ovePrfEmiCooSz_u": 1.0,
        "bms_ovePrfProCoo_u": 1.0,

        "bms_ovePrfAhuSupNz_u": 1.0,
        "bms_ovePrfAhuSupSz_u": 1.0,
        "bms_ovePrfAhuRetNz_u": 1.0,
        "bms_ovePrfAhuRetSz_u": 1.0,

        "bms_oveValPosAhuCooNz_u": 1.0,
        "bms_oveValPosAhuCooSz_u": 1.0,
        "bms_oveValPosEmiCooNz_u": 1.0,
        "bms_oveValPosEmiCooSz_u": 1.0,
    })

    # Heating side off
    payload.update({
        "bms_ovePrfAhuHeaNz_u": 0.0,
        "bms_ovePrfAhuHeaSz_u": 0.0,
        "bms_ovePrfEmiHeaNz_u": 0.0,
        "bms_ovePrfEmiHeaSz_u": 0.0,
        "bms_ovePrfProHea_u": 0.0,

        "bms_oveValPosAhuHeaNz_u": 0.0,
        "bms_oveValPosAhuHeaSz_u": 0.0,
        "bms_oveValPosEmiHeaNz_u": 0.0,
        "bms_oveValPosEmiHeaSz_u": 0.0,
    })

    payload["bms_oveByPassNz_u"] = 0.0
    payload["bms_oveByPassSz_u"] = 0.0

    return payload


def payload_force_on_relaxed_cooling():
    """
    Relaxed cooling with system forced on:
      - TzMax = 30 C
      - cooling production supply temperature = 20 C
      - fans/pumps on
    """
    payload = {
        INPUT_TZMAX_NZ: c_to_k(30.0),
        INPUT_TZMAX_SZ: c_to_k(30.0),

        INPUT_TZMIN_NZ: c_to_k(15.0),
        INPUT_TZMIN_SZ: c_to_k(10.0),

        INPUT_TPRO_COO: c_to_k(20.0),

        INPUT_TSUP_AHU_COO_NZ: c_to_k(20.0),
        INPUT_TSUP_AHU_COO_SZ: c_to_k(20.0),
        INPUT_TSUP_EMI_COO_NZ: c_to_k(20.0),
        INPUT_TSUP_EMI_COO_SZ: c_to_k(20.0),

        INPUT_TSUP_AHU_NZ: c_to_k(25.0),
        INPUT_TSUP_AHU_SZ: c_to_k(25.0),

        "bms_ovePrfAhuCooNz_u": 1.0,
        "bms_ovePrfAhuCooSz_u": 1.0,
        "bms_ovePrfEmiCooNz_u": 1.0,
        "bms_ovePrfEmiCooSz_u": 1.0,
        "bms_ovePrfProCoo_u": 1.0,

        "bms_ovePrfAhuSupNz_u": 1.0,
        "bms_ovePrfAhuSupSz_u": 1.0,
        "bms_ovePrfAhuRetNz_u": 1.0,
        "bms_ovePrfAhuRetSz_u": 1.0,

        "bms_oveValPosAhuCooNz_u": 1.0,
        "bms_oveValPosAhuCooSz_u": 1.0,
        "bms_oveValPosEmiCooNz_u": 1.0,
        "bms_oveValPosEmiCooSz_u": 1.0,

        "bms_ovePrfAhuHeaNz_u": 0.0,
        "bms_ovePrfAhuHeaSz_u": 0.0,
        "bms_ovePrfEmiHeaNz_u": 0.0,
        "bms_ovePrfEmiHeaSz_u": 0.0,
        "bms_ovePrfProHea_u": 0.0,

        "bms_oveValPosAhuHeaNz_u": 0.0,
        "bms_oveValPosAhuHeaSz_u": 0.0,
        "bms_oveValPosEmiHeaNz_u": 0.0,
        "bms_oveValPosEmiHeaSz_u": 0.0,

        "bms_oveByPassNz_u": 0.0,
        "bms_oveByPassSz_u": 0.0,
    }

    return payload


def payload_force_off_no_hvac():
    """
    Force fans, pumps and valves off.
    Set cooling upper limit to 30 C and heating lower limits to minimum.
    """
    payload = {}

    for k in PUMP_FAN_INPUTS:
        payload[k] = 0.0

    for k in VALVE_INPUTS:
        payload[k] = 0.0

    for k in BYPASS_INPUTS:
        payload[k] = 0.0

    payload[INPUT_TZMAX_NZ] = c_to_k(30.0)
    payload[INPUT_TZMAX_SZ] = c_to_k(30.0)

    payload[INPUT_TZMIN_NZ] = c_to_k(15.0)
    payload[INPUT_TZMIN_SZ] = c_to_k(10.0)

    payload[INPUT_TPRO_COO] = c_to_k(20.0)
    payload[INPUT_TPRO_HEA] = c_to_k(20.0)

    payload[INPUT_TSUP_AHU_COO_NZ] = c_to_k(20.0)
    payload[INPUT_TSUP_AHU_COO_SZ] = c_to_k(20.0)
    payload[INPUT_TSUP_EMI_COO_NZ] = c_to_k(20.0)
    payload[INPUT_TSUP_EMI_COO_SZ] = c_to_k(20.0)

    payload[INPUT_TSUP_AHU_NZ] = c_to_k(25.0)
    payload[INPUT_TSUP_AHU_SZ] = c_to_k(25.0)

    return payload


DIAGNOSTIC_CASES = [
    {
        "case": "default_empty_control",
        "description": "No override payload. Official default BOPTEST control.",
        "payload_func": payload_default_empty,
    },
    {
        "case": "setpoint_only_aggressive_cooling",
        "description": "Only TzMax=24C, TProCoo=8C, no forced pumps/fans.",
        "payload_func": payload_setpoint_only_aggressive_cooling,
    },
    {
        "case": "force_on_aggressive_cooling",
        "description": "TzMax=24C, TProCoo=8C, cooling pumps/fans/valves forced on.",
        "payload_func": payload_force_on_aggressive_cooling,
    },
    {
        "case": "force_on_relaxed_cooling",
        "description": "TzMax=30C, TProCoo=20C, cooling pumps/fans/valves forced on.",
        "payload_func": payload_force_on_relaxed_cooling,
    },
    {
        "case": "force_off_no_hvac",
        "description": "Fans/pumps/valves forced off. Approximate free-floating.",
        "payload_func": payload_force_off_no_hvac,
    },
]


# ============================================================
# Row extraction
# ============================================================
def extract_row(payload, step_i, case_name, keys):
    time_s = float(payload["time"])
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)

    occupied = is_occupied_simple_hydronic(time_s)
    lower_c, upper_c = get_comfort_bounds(time_s)

    zone_temps = get_zone_temps(payload, keys)
    zone_avg = float(np.nanmean(zone_temps))
    zone_max = float(np.nanmax(zone_temps))
    zone_min = float(np.nanmin(zone_temps))

    hot_discomfort = sum(max(0.0, t - upper_c) ** 2 for t in zone_temps if not np.isnan(t))
    cold_discomfort = sum(max(0.0, lower_c - t) ** 2 for t in zone_temps if not np.isnan(t))
    total_discomfort = hot_discomfort + cold_discomfort

    total_power_w = sum(float(safe_get(payload, k, 0.0)) for k in keys["power_keys"])
    cold_source_power_w = sum(float(safe_get(payload, k, 0.0)) for k in keys["cold_source_power_keys"])
    fan_power_w = sum(float(safe_get(payload, k, 0.0)) for k in keys["fan_power_keys"])
    pump_power_w = sum(float(safe_get(payload, k, 0.0)) for k in keys["pump_power_keys"])

    energy_kwh = total_power_w * STEP / 3600.0 / 1000.0
    cold_source_energy_kwh = cold_source_power_w * STEP / 3600.0 / 1000.0
    fan_energy_kwh = fan_power_w * STEP / 3600.0 / 1000.0
    pump_energy_kwh = pump_power_w * STEP / 3600.0 / 1000.0

    # Raw power-like sum for diagnostics
    raw_power_like_sum_w = sum(
        float(safe_get(payload, k, 0.0))
        for k in keys.get("raw_power_like_keys", [])
        if isinstance(safe_get(payload, k, 0.0), (int, float))
    )

    price_features = base.get_price_features(
        time_s,
        keys["price_times"],
        keys["price_values"],
    )

    electricity_price = price_features["electricity_price"]
    electricity_cost = energy_kwh * electricity_price

    row = {
        "case": case_name,
        "step": step_i,
        "elapsed_day": step_i // 96 + 1,
        "elapsed_hour": step_i * STEP / 3600.0,

        "time_s": time_s,
        "day_of_week": dow,
        "hour_of_day": hour,
        "occupied": int(occupied),

        "zone_temp_avg_C": zone_avg,
        "zone_temp_max_C": zone_max,
        "zone_temp_min_C": zone_min,

        "comfort_lower_C": lower_c,
        "comfort_upper_C": upper_c,
        "temp_discomfort_K2": total_discomfort,
        "hot_discomfort_K2": hot_discomfort,
        "cold_discomfort_K2": cold_discomfort,
        "comfort_violation": int(total_discomfort > 0),

        "total_hvac_power_W": total_power_w,
        "cold_source_power_W_sum": cold_source_power_w,
        "fan_power_W_sum": fan_power_w,
        "pump_power_W_sum": pump_power_w,
        "raw_power_like_sum_W": raw_power_like_sum_w,

        "energy_kWh": energy_kwh,
        "cold_source_energy_kWh": cold_source_energy_kwh,
        "fan_energy_kWh": fan_energy_kwh,
        "pump_energy_kWh": pump_energy_kwh,

        "electricity_price": electricity_price,
        "electricity_cost": electricity_cost,
        "high_price_flag": price_features["high_price_flag"],

        "outdoor_temp_C": k_to_c(safe_get(payload, "weaSta_reaWeaTDryBul_y", np.nan)),
        "solar_global_W_m2": safe_get(payload, "weaSta_reaWeaHGloHor_y", np.nan),
    }

    for idx, t in enumerate(zone_temps[:10]):
        row[f"zone_{idx+1}_temp_C"] = t

    # Export selected raw power-like keys for later inspection
    for k in keys.get("raw_power_like_keys", [])[:40]:
        val = safe_get(payload, k, np.nan)
        if isinstance(val, (int, float)):
            row[f"raw__{k}"] = val

    return row


# ============================================================
# Running one diagnostic case
# ============================================================
def run_case(testid, case_spec, keys):
    case_name = case_spec["case"]
    payload_func = case_spec["payload_func"]

    print("\n====================================================")
    print("Running diagnostic case:", case_name)
    print(case_spec["description"])
    print("====================================================")

    payload = initialize_case(testid)

    rows = []

    for i in range(N_STEPS):
        control_payload = payload_func()
        payload = advance_case(testid, control_payload)

        row = extract_row(payload, i, case_name, keys)
        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"day={row['elapsed_day']:02d}, "
                f"dow={row['day_of_week']}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"occ={row['occupied']}, "
                f"Tout={row['outdoor_temp_C']:.2f}C, "
                f"Tz_avg={row['zone_temp_avg_C']:.2f}C, "
                f"Tz_max={row['zone_temp_max_C']:.2f}C, "
                f"Tz_min={row['zone_temp_min_C']:.2f}C, "
                f"P={row['total_hvac_power_W']:.1f}W, "
                f"rawPsum={row['raw_power_like_sum_W']:.1f}W, "
                f"dis={row['temp_discomfort_K2']:.2f}"
            )

    return pd.DataFrame(rows)


# ============================================================
# Summary
# ============================================================
def summarize_case(df_case):
    g = df_case.copy()
    occ = g[g["occupied"] == 1]
    unocc = g[g["occupied"] == 0]
    high = g[g["high_price_flag"] == 1]

    def s(frame, col):
        return frame[col].sum() if len(frame) and col in frame.columns else 0.0

    def m(frame, col):
        return frame[col].mean() if len(frame) and col in frame.columns else np.nan

    def mx(frame, col):
        return frame[col].max() if len(frame) and col in frame.columns else np.nan

    def mn(frame, col):
        return frame[col].min() if len(frame) and col in frame.columns else np.nan

    return {
        "case": g["case"].iloc[0],
        "duration_days": N_DAYS,
        "total_steps": len(g),

        "total_energy_kWh": s(g, "energy_kWh"),
        "total_electricity_cost": s(g, "electricity_cost"),

        "occupied_energy_kWh": s(occ, "energy_kWh"),
        "unoccupied_energy_kWh": s(unocc, "energy_kWh"),
        "high_price_energy_kWh": s(high, "energy_kWh"),
        "high_price_electricity_cost": s(high, "electricity_cost"),

        "total_cold_source_energy_kWh": s(g, "cold_source_energy_kWh"),
        "total_fan_energy_kWh": s(g, "fan_energy_kWh"),
        "total_pump_energy_kWh": s(g, "pump_energy_kWh"),

        "mean_total_hvac_power_W": m(g, "total_hvac_power_W"),
        "max_total_hvac_power_W": mx(g, "total_hvac_power_W"),
        "mean_raw_power_like_sum_W": m(g, "raw_power_like_sum_W"),
        "max_raw_power_like_sum_W": mx(g, "raw_power_like_sum_W"),

        "total_discomfort": s(g, "temp_discomfort_K2"),
        "occupied_discomfort": s(occ, "temp_discomfort_K2"),
        "occupied_hot_discomfort": s(occ, "hot_discomfort_K2"),
        "occupied_cold_discomfort": s(occ, "cold_discomfort_K2"),
        "occupied_violation_hours": ((occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(occ) else 0.0,

        "unoccupied_discomfort": s(unocc, "temp_discomfort_K2"),
        "unoccupied_violation_hours": ((unocc["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(unocc) else 0.0,

        "occupied_mean_zone_temp_C": m(occ, "zone_temp_avg_C"),
        "occupied_max_zone_temp_C": mx(occ, "zone_temp_max_C"),
        "occupied_min_zone_temp_C": mn(occ, "zone_temp_min_C"),

        "unoccupied_mean_zone_temp_C": m(unocc, "zone_temp_avg_C"),
        "unoccupied_max_zone_temp_C": mx(unocc, "zone_temp_max_C"),
        "unoccupied_min_zone_temp_C": mn(unocc, "zone_temp_min_C"),

        "all_day_mean_zone_temp_C": m(g, "zone_temp_avg_C"),
        "all_day_max_zone_temp_C": mx(g, "zone_temp_max_C"),
        "all_day_min_zone_temp_C": mn(g, "zone_temp_min_C"),

        "outdoor_temp_mean_C": m(g, "outdoor_temp_C"),
        "outdoor_temp_max_C": mx(g, "outdoor_temp_C"),
        "outdoor_temp_min_C": mn(g, "outdoor_temp_C"),
        "solar_global_max_W_m2": mx(g, "solar_global_W_m2"),
    }


def summarize_daily(df):
    rows = []
    for (case, day), g in df.groupby(["case", "elapsed_day"]):
        occ = g[g["occupied"] == 1]
        unocc = g[g["occupied"] == 0]

        rows.append({
            "case": case,
            "elapsed_day": day,

            "total_energy_kWh": g["energy_kWh"].sum(),
            "total_electricity_cost": g["electricity_cost"].sum(),

            "occupied_energy_kWh": occ["energy_kWh"].sum() if len(occ) else 0.0,
            "unoccupied_energy_kWh": unocc["energy_kWh"].sum() if len(unocc) else 0.0,

            "occupied_discomfort": occ["temp_discomfort_K2"].sum() if len(occ) else 0.0,
            "occupied_violation_hours": ((occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(occ) else 0.0,

            "occupied_max_zone_temp_C": occ["zone_temp_max_C"].max() if len(occ) else np.nan,
            "occupied_min_zone_temp_C": occ["zone_temp_min_C"].min() if len(occ) else np.nan,

            "unoccupied_max_zone_temp_C": unocc["zone_temp_max_C"].max() if len(unocc) else np.nan,
            "unoccupied_min_zone_temp_C": unocc["zone_temp_min_C"].min() if len(unocc) else np.nan,

            "mean_total_hvac_power_W": g["total_hvac_power_W"].mean(),
            "max_total_hvac_power_W": g["total_hvac_power_W"].max(),
            "mean_raw_power_like_sum_W": g["raw_power_like_sum_W"].mean(),
            "max_raw_power_like_sum_W": g["raw_power_like_sum_W"].max(),
        })
    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("9-1D input effectiveness test")
    print("Testcase:", TESTCASE_NAME)
    print("Start time:", START_TIME_S)
    print("Warmup:", WARMUP_PERIOD_S)
    print("Days:", N_DAYS)
    print("Steps:", N_STEPS)
    print("====================================================")

    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    testid = select_testcase(max_retries=1)
    set_step(testid, STEP)

    keys = detect_keys(testid)

    all_detail = []
    summary_rows = []

    for spec in DIAGNOSTIC_CASES:
        df_case = run_case(testid, spec, keys)
        all_detail.append(df_case)

        summary = summarize_case(df_case)
        summary_rows.append(summary)

        # Save incrementally
        df_all_tmp = pd.concat(all_detail, ignore_index=True)
        df_all_tmp.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

        summary_tmp = pd.DataFrame(summary_rows)
        summary_tmp.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

        daily_tmp = summarize_daily(df_all_tmp)
        daily_tmp.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")

        print("\nCase summary:")
        print(pd.DataFrame([summary]).T)

    df_all = pd.concat(all_detail, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)
    daily_df = summarize_daily(df_all)

    df_all.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    summary_df.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    daily_df.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("9-1D input effectiveness test finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print(OUT_DAILY)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 360)

    keep_cols = [
        "case",
        "total_energy_kWh",
        "total_electricity_cost",
        "mean_total_hvac_power_W",
        "max_total_hvac_power_W",
        "mean_raw_power_like_sum_W",
        "max_raw_power_like_sum_W",
        "total_cold_source_energy_kWh",
        "total_fan_energy_kWh",
        "total_pump_energy_kWh",
        "occupied_discomfort",
        "occupied_violation_hours",
        "occupied_mean_zone_temp_C",
        "occupied_max_zone_temp_C",
        "occupied_min_zone_temp_C",
        "unoccupied_mean_zone_temp_C",
        "unoccupied_max_zone_temp_C",
    ]

    print("\nFinal comparison:")
    print(summary_df[keep_cols].to_string(index=False))


if __name__ == "__main__":
    main()