from pathlib import Path
from itertools import product
import json
import time
import requests

import numpy as np
import pandas as pd

import train_complex_air_ppo_sat_chw as base


# ============================================================
# 9-1F: fixed baseline scan with activate + real zone temp detection
#
# Testcase:
#   multizone_office_simple_hydronic
#
# Main corrections:
#   1) Every override input uses:
#          xxx_activate = 1
#          xxx_u        = value
#   2) Real zone air temperature keys are detected separately,
#      excluding setpoints, supply temperatures, weather temperatures, etc.
#
# Scan phases:
#   9-1A: all-day fixed TzMax x TProCoo
#   9-1B: occupied/unoccupied segmented fixed scan
#   9-1C: north/south TzMax offset tuning based on top 9-1B cases
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

API_URL = "http://127.0.0.1:8000"
TESTCASE_NAME = "multizone_office_simple_hydronic"

START_TIME_S = 18338400
WARMUP_PERIOD_S = 0

STEP = 900
N_DAYS = 14
N_STEPS = N_DAYS * 24 * 4

OVERWRITE_OUTPUTS = True

OUT_DETAIL = SCRIPT_DIR / "simple_hydronic_9_1F_fixed_activate_realzone_detail.csv"
OUT_SUMMARY = SCRIPT_DIR / "simple_hydronic_9_1F_fixed_activate_realzone_summary.csv"
OUT_RANKING = SCRIPT_DIR / "simple_hydronic_9_1F_fixed_activate_realzone_ranking.csv"
OUT_DAILY = SCRIPT_DIR / "simple_hydronic_9_1F_fixed_activate_realzone_daily.csv"
OUT_ZONE_KEY_CANDIDATES = SCRIPT_DIR / "simple_hydronic_9_1F_room_temp_key_candidates.csv"


# ============================================================
# If auto detection is wrong, fill this list manually after checking
# simple_hydronic_9_1F_room_temp_key_candidates.csv
#
# Example:
# REAL_ZONE_TEMP_KEYS_MANUAL = ["zonNor_TAir_y", "zonSou_TAir_y"]
# ============================================================
REAL_ZONE_TEMP_KEYS_MANUAL = []


# ============================================================
# Scan grids
# ============================================================
ALL_DAY_TZMAX_LIST = [24.0, 25.0, 26.0, 27.0]
ALL_DAY_TPROCOO_LIST = [8.0, 10.0, 12.0, 14.0, 16.0]

TZMAX_OCC_LIST = [24.0, 25.0, 26.0]
TPROCOO_OCC_LIST = [8.0, 10.0, 12.0, 14.0]

TZMAX_UNOCC_LIST = [27.0, 28.0, 29.0, 30.0]
TPROCOO_UNOCC_LIST = [14.0, 16.0, 18.0, 20.0]

RECOVERY_HOURS = 2.5
TZMAX_REC_C = 25.0
TPROCOO_REC_C = 12.0

TOP_N_FOR_NS_OFFSET = 5

NS_OFFSET_VARIANTS = [
    ("base", 0.0, 0.0, 0.0, 0.0),
    ("occ_N_1C_lower", -1.0, 0.0, 0.0, 0.0),
    ("occ_S_1C_lower", 0.0, -1.0, 0.0, 0.0),
    ("occ_N_1C_higher", 1.0, 0.0, 0.0, 0.0),
    ("occ_S_1C_higher", 0.0, 1.0, 0.0, 0.0),
    ("unocc_N_1C_lower", 0.0, 0.0, -1.0, 0.0),
    ("unocc_S_1C_lower", 0.0, 0.0, 0.0, -1.0),
    ("unocc_N_1C_higher", 0.0, 0.0, 1.0, 0.0),
    ("unocc_S_1C_higher", 0.0, 0.0, 0.0, 1.0),
    ("occ_NS_offset_Nlower_Shigher", -0.5, 0.5, 0.0, 0.0),
    ("occ_NS_offset_Nhigher_Slower", 0.5, -0.5, 0.0, 0.0),
    ("unocc_NS_offset_Nlower_Shigher", 0.0, 0.0, -0.5, 0.5),
    ("unocc_NS_offset_Nhigher_Slower", 0.0, 0.0, 0.5, -0.5),
]


# ============================================================
# Comfort bounds
# ============================================================
OCC_LOWER_C = 20.0
OCC_UPPER_C = 26.0

UNOCC_LOWER_C = 18.0
UNOCC_UPPER_C = 30.0

RECOVERY_GUARD_C = 25.5


# ============================================================
# Control options
# ============================================================
# True:
#   TProCoo also applied to AHU cooling water and emission cooling water supply temperature.
# This is more likely to make the high-level cooling supply temperature package effective.
#
# False:
#   Only override production cooling supply temperature.
SET_RELATED_COO_SUPPLY = True


# ============================================================
# Input names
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


# ============================================================
# Basic helpers
# ============================================================
def c_to_k(c):
    return float(c) + 273.15


def k_to_c(k):
    return float(k) - 273.15


def safe_case_name(x):
    return str(x).replace(".", "p").replace("-", "m")


def clip(x, lo, hi):
    return float(np.clip(x, lo, hi))


def activate_key(u_key):
    if not u_key.endswith("_u"):
        raise ValueError(f"Input key does not end with _u: {u_key}")
    return u_key[:-2] + "_activate"


def add_override(payload, u_key, value):
    payload[activate_key(u_key)] = 1
    payload[u_key] = value
    return payload


def add_temperature_override(payload, u_key, temp_c):
    return add_override(payload, u_key, c_to_k(temp_c))


def safe_get(payload, key, default=np.nan):
    try:
        return payload.get(key, default)
    except Exception:
        return default


# ============================================================
# API helpers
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
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)
    is_weekday = dow in [0, 1, 2, 3, 4]
    return bool(is_weekday and (7.0 <= hour < 19.0))


def get_comfort_bounds(time_s):
    if is_occupied_simple_hydronic(time_s):
        return OCC_LOWER_C, OCC_UPPER_C
    return UNOCC_LOWER_C, UNOCC_UPPER_C


def get_time_to_next_occupied_h(time_s, max_search_days=7):
    if is_occupied_simple_hydronic(time_s):
        return 0.0

    max_steps = max_search_days * 24 * 4
    for i in range(1, max_steps + 1):
        t = time_s + i * STEP
        if is_occupied_simple_hydronic(t):
            return i * STEP / 3600.0

    return 999.0


def get_operation_mode(time_s, recovery_hours=RECOVERY_HOURS):
    if is_occupied_simple_hydronic(time_s):
        return "occupied", 0.0

    t_next_occ_h = get_time_to_next_occupied_h(time_s)

    if t_next_occ_h <= recovery_hours:
        return "recovery", t_next_occ_h

    return "unoccupied_far", t_next_occ_h


# ============================================================
# Real room temperature key detection
# ============================================================
def try_get_inputs_metadata(testid):
    for path in [f"/inputs/{testid}", f"/inputs/{testid}/"]:
        try:
            data = request_json("get", path, timeout=120)
            return unwrap_payload(data)
        except Exception:
            pass
    return {}


def metadata_text(meta, key):
    try:
        value = meta.get(key, "")
        return json.dumps(value, ensure_ascii=False).lower()
    except Exception:
        return ""


def is_numeric_temperature_like(value):
    if not isinstance(value, (int, float, np.floating)):
        return False

    # BOPTEST temperatures are usually Kelvin.
    if 250.0 <= float(value) <= 330.0:
        return True

    return False


def detect_real_zone_temperature_keys(testid, meas_meta, initial_payload):
    if len(REAL_ZONE_TEMP_KEYS_MANUAL) > 0:
        print("\nUsing manual real zone temperature keys:")
        for k in REAL_ZONE_TEMP_KEYS_MANUAL:
            print(" ", k)
        return REAL_ZONE_TEMP_KEYS_MANUAL

    # Probe a short default trajectory to get value statistics.
    payload = initialize_case(testid)
    probe_rows = []

    for i in range(16):
        probe_rows.append(payload)
        payload = advance_case(testid, {})

    all_keys = sorted(set().union(*[set(p.keys()) for p in probe_rows]))

    candidates = []

    exclude_tokens = [
        "set", "setp", "setpoint", "sup", "supply", "ret", "return",
        "pro", "ahu", "emi", "hea", "coo", "cool", "heat",
        "wea", "dry", "wet", "sol", "rad", "hum", "win",
        "val", "prf", "bypass", "activate", "_u",
        "price", "cost", "power", "ele", "pump", "fan",
        "max", "min",
    ]

    include_tokens = [
        "zon", "zone", "room", "air", "tair", "troo"
    ]

    for key in all_keys:
        values = []
        for p in probe_rows:
            v = safe_get(p, key, np.nan)
            if is_numeric_temperature_like(v):
                values.append(k_to_c(v))

        if len(values) == 0:
            continue

        name_lower = key.lower()
        meta_lower = metadata_text(meas_meta, key)
        combined = name_lower + " " + meta_lower

        has_include = any(tok in combined for tok in include_tokens)
        has_exclude = any(tok in combined for tok in exclude_tokens)

        # Strong reject for known non-room-temperature labels.
        if has_exclude:
            score = 0
        else:
            score = 0
            if has_include:
                score += 5
            if "zon" in combined or "zone" in combined:
                score += 4
            if "room" in combined or "roo" in combined:
                score += 3
            if "air" in combined:
                score += 1
            if "temperature" in combined or "temp" in combined or "t" in name_lower:
                score += 1

        values = np.array(values, dtype=float)

        candidates.append({
            "key": key,
            "score": score,
            "selected_by_filter": int(score >= 5),
            "mean_C": float(np.nanmean(values)),
            "min_C": float(np.nanmin(values)),
            "max_C": float(np.nanmax(values)),
            "std_C": float(np.nanstd(values)),
            "metadata_text": meta_lower[:500],
        })

    cand_df = pd.DataFrame(candidates).sort_values(
        ["selected_by_filter", "score", "std_C"],
        ascending=[False, False, False],
    )

    cand_df.to_csv(OUT_ZONE_KEY_CANDIDATES, index=False, encoding="utf-8-sig")

    selected = cand_df[cand_df["selected_by_filter"] == 1]["key"].tolist()

    # If too many keys are selected, prefer names with zone/zonal and air/room but not set/supply.
    if len(selected) > 4:
        preferred = []
        for key in selected:
            name = key.lower()
            meta = metadata_text(meas_meta, key)
            combined = name + " " + meta

            if ("zon" in combined or "zone" in combined or "room" in combined or "roo" in combined) and not any(
                tok in combined for tok in exclude_tokens
            ):
                preferred.append(key)

        if 1 <= len(preferred) <= 4:
            selected = preferred

    print("\n====================================================")
    print("Room temperature key detection")
    print("Candidate file:", OUT_ZONE_KEY_CANDIDATES)
    print("Selected real zone temperature keys:")
    for k in selected:
        print(" ", k)
    print("Number of selected keys:", len(selected))
    print("====================================================")

    if len(selected) == 0:
        print("\n[WARN] No real zone temperature keys selected.")
        print("Please open the candidate CSV and fill REAL_ZONE_TEMP_KEYS_MANUAL.")
        print("Fallback: using base.detect_zone_temperature_keys, but comfort metrics may be polluted.")
        selected = base.detect_zone_temperature_keys(meas_meta, initial_payload)

    return selected


# ============================================================
# Metadata / key detection
# ============================================================
def detect_keys(testid):
    print("\nQuerying metadata and detecting keys...")

    inputs_meta = try_get_inputs_metadata(testid)
    meas_meta = base.get_measurements_metadata(testid)
    first_payload = initialize_case(testid)

    zone_temp_keys = detect_real_zone_temperature_keys(testid, meas_meta, first_payload)

    power_keys = base.detect_power_keys(meas_meta, first_payload)
    cold_source_power_keys, fan_power_keys, pump_power_keys, other_power_keys = base.classify_power_keys(power_keys)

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

    print("\nFinal detected keys:")
    print("real zone_temp_keys:", len(zone_temp_keys), zone_temp_keys)
    print("power_keys:", len(power_keys), power_keys[:20])
    print("cold_source_power_keys:", cold_source_power_keys)
    print("fan_power_keys:", fan_power_keys)
    print("pump_power_keys:", pump_power_keys)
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


# ============================================================
# Control payload
# ============================================================
def build_setpoint_payload(tzmax_nz_c, tzmax_sz_c, tprocoo_c):
    payload = {}

    add_temperature_override(payload, TZMAX_NZ, tzmax_nz_c)
    add_temperature_override(payload, TZMAX_SZ, tzmax_sz_c)

    # Relax heating lower limits during cooling-focused evaluation.
    add_temperature_override(payload, TZMIN_NZ, 15.0)
    add_temperature_override(payload, TZMIN_SZ, 10.0)

    add_temperature_override(payload, TPRO_COO, tprocoo_c)
    add_temperature_override(payload, TPRO_HEA, 20.0)

    if SET_RELATED_COO_SUPPLY:
        add_temperature_override(payload, TSUP_AHU_COO_NZ, tprocoo_c)
        add_temperature_override(payload, TSUP_AHU_COO_SZ, tprocoo_c)
        add_temperature_override(payload, TSUP_EMI_COO_NZ, tprocoo_c)
        add_temperature_override(payload, TSUP_EMI_COO_SZ, tprocoo_c)

        add_temperature_override(payload, TSUP_AHU_HEA_NZ, 20.0)
        add_temperature_override(payload, TSUP_AHU_HEA_SZ, 20.0)
        add_temperature_override(payload, TSUP_EMI_HEA_NZ, 20.0)
        add_temperature_override(payload, TSUP_EMI_HEA_SZ, 20.0)

    return payload


# ============================================================
# Case builders
# ============================================================
def all_day_case(tzmax, tprocoo):
    case_name = f"9_1F_A_all_TzMax{safe_case_name(tzmax)}_TProCoo{safe_case_name(tprocoo)}"

    params = {
        "phase": "9-1A_all_day_fixed_activate_realzone",
        "policy_type": "all_day_fixed",
        "tzmax_occ_nz_C": tzmax,
        "tzmax_occ_sz_C": tzmax,
        "tprocoo_occ_C": tprocoo,
        "tzmax_unocc_nz_C": tzmax,
        "tzmax_unocc_sz_C": tzmax,
        "tprocoo_unocc_C": tprocoo,
        "tzmax_rec_nz_C": tzmax,
        "tzmax_rec_sz_C": tzmax,
        "tprocoo_rec_C": tprocoo,
        "recovery_hours": 0.0,
        "ns_offset_tag": "none",
    }

    def policy(payload):
        time_s = payload["time"]
        mode, t_next_occ_h = get_operation_mode(time_s, recovery_hours=0.0)
        return tzmax, tzmax, tprocoo, mode, t_next_occ_h

    return case_name, policy, params


def segmented_case(
    tzmax_occ,
    tprocoo_occ,
    tzmax_unocc,
    tprocoo_unocc,
    tzmax_rec=TZMAX_REC_C,
    tprocoo_rec=TPROCOO_REC_C,
    recovery_hours=RECOVERY_HOURS,
    phase="9-1B_segmented_fixed_activate_realzone",
):
    case_name = (
        f"{phase}_occTz{safe_case_name(tzmax_occ)}_occTCoo{safe_case_name(tprocoo_occ)}"
        f"_unoccTz{safe_case_name(tzmax_unocc)}_unoccTCoo{safe_case_name(tprocoo_unocc)}"
        f"_recTz{safe_case_name(tzmax_rec)}_recTCoo{safe_case_name(tprocoo_rec)}"
        f"_rech{safe_case_name(recovery_hours)}"
    )

    params = {
        "phase": phase,
        "policy_type": "segmented_fixed",
        "tzmax_occ_nz_C": tzmax_occ,
        "tzmax_occ_sz_C": tzmax_occ,
        "tprocoo_occ_C": tprocoo_occ,
        "tzmax_unocc_nz_C": tzmax_unocc,
        "tzmax_unocc_sz_C": tzmax_unocc,
        "tprocoo_unocc_C": tprocoo_unocc,
        "tzmax_rec_nz_C": tzmax_rec,
        "tzmax_rec_sz_C": tzmax_rec,
        "tprocoo_rec_C": tprocoo_rec,
        "recovery_hours": recovery_hours,
        "ns_offset_tag": "none",
    }

    def policy(payload):
        time_s = payload["time"]
        mode, t_next_occ_h = get_operation_mode(time_s, recovery_hours=recovery_hours)

        if mode == "occupied":
            return tzmax_occ, tzmax_occ, tprocoo_occ, mode, t_next_occ_h

        if mode == "recovery":
            return tzmax_rec, tzmax_rec, tprocoo_rec, mode, t_next_occ_h

        return tzmax_unocc, tzmax_unocc, tprocoo_unocc, mode, t_next_occ_h

    return case_name, policy, params


def ns_offset_case(base_summary_row, tag, occ_nz_off, occ_sz_off, unocc_nz_off, unocc_sz_off):
    tzmax_occ_base = float(base_summary_row["tzmax_occ_nz_C"])
    tprocoo_occ = float(base_summary_row["tprocoo_occ_C"])
    tzmax_unocc_base = float(base_summary_row["tzmax_unocc_nz_C"])
    tprocoo_unocc = float(base_summary_row["tprocoo_unocc_C"])

    tzmax_occ_nz = clip(tzmax_occ_base + occ_nz_off, 23.0, 27.0)
    tzmax_occ_sz = clip(tzmax_occ_base + occ_sz_off, 23.0, 27.0)

    tzmax_unocc_nz = clip(tzmax_unocc_base + unocc_nz_off, 26.0, 30.0)
    tzmax_unocc_sz = clip(tzmax_unocc_base + unocc_sz_off, 26.0, 30.0)

    case_name = (
        f"9_1F_C_NS_{tag}"
        f"_occNz{safe_case_name(tzmax_occ_nz)}_occSz{safe_case_name(tzmax_occ_sz)}_TCoo{safe_case_name(tprocoo_occ)}"
        f"_unoccNz{safe_case_name(tzmax_unocc_nz)}_unoccSz{safe_case_name(tzmax_unocc_sz)}_TCoo{safe_case_name(tprocoo_unocc)}"
    )

    params = {
        "phase": "9-1C_NS_offset_activate_realzone",
        "policy_type": "segmented_fixed_ns_offset",
        "tzmax_occ_nz_C": tzmax_occ_nz,
        "tzmax_occ_sz_C": tzmax_occ_sz,
        "tprocoo_occ_C": tprocoo_occ,
        "tzmax_unocc_nz_C": tzmax_unocc_nz,
        "tzmax_unocc_sz_C": tzmax_unocc_sz,
        "tprocoo_unocc_C": tprocoo_unocc,
        "tzmax_rec_nz_C": TZMAX_REC_C,
        "tzmax_rec_sz_C": TZMAX_REC_C,
        "tprocoo_rec_C": TPROCOO_REC_C,
        "recovery_hours": RECOVERY_HOURS,
        "ns_offset_tag": tag,
    }

    def policy(payload):
        time_s = payload["time"]
        mode, t_next_occ_h = get_operation_mode(time_s, recovery_hours=RECOVERY_HOURS)

        if mode == "occupied":
            return tzmax_occ_nz, tzmax_occ_sz, tprocoo_occ, mode, t_next_occ_h

        if mode == "recovery":
            return TZMAX_REC_C, TZMAX_REC_C, TPROCOO_REC_C, mode, t_next_occ_h

        return tzmax_unocc_nz, tzmax_unocc_sz, tprocoo_unocc, mode, t_next_occ_h

    return case_name, policy, params


# ============================================================
# Extraction and summary
# ============================================================
def get_zone_temps(payload, keys):
    vals = []

    for k in keys["zone_temp_keys"]:
        if k in payload:
            v = safe_get(payload, k, np.nan)
            if isinstance(v, (int, float, np.floating)):
                vals.append(k_to_c(v))

    if len(vals) == 0:
        vals = [np.nan]

    return vals


def extract_row(payload, case_name, step_i, tzmax_nz_c, tzmax_sz_c, tprocoo_c, mode_for_action, t_next_occ_h, params, keys):
    time_s = float(payload["time"])
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)

    occupied = is_occupied_simple_hydronic(time_s)
    lower_c, upper_c = get_comfort_bounds(time_s)

    mode_after, t_next_occ_after_h = get_operation_mode(
        time_s,
        recovery_hours=params.get("recovery_hours", RECOVERY_HOURS),
    )

    zone_temps_c = get_zone_temps(payload, keys)
    zone_avg = float(np.nanmean(zone_temps_c))
    zone_max = float(np.nanmax(zone_temps_c))
    zone_min = float(np.nanmin(zone_temps_c))

    hot_discomfort = sum(max(0.0, t - upper_c) ** 2 for t in zone_temps_c if not np.isnan(t))
    cold_discomfort = sum(max(0.0, lower_c - t) ** 2 for t in zone_temps_c if not np.isnan(t))
    total_discomfort = hot_discomfort + cold_discomfort

    total_power_w = sum(float(safe_get(payload, k, 0.0)) for k in keys["power_keys"])
    cold_source_power_w = sum(float(safe_get(payload, k, 0.0)) for k in keys["cold_source_power_keys"])
    fan_power_w = sum(float(safe_get(payload, k, 0.0)) for k in keys["fan_power_keys"])
    pump_power_w = sum(float(safe_get(payload, k, 0.0)) for k in keys["pump_power_keys"])

    energy_kwh = total_power_w * STEP / 3600.0 / 1000.0
    cold_source_energy_kwh = cold_source_power_w * STEP / 3600.0 / 1000.0
    fan_energy_kwh = fan_power_w * STEP / 3600.0 / 1000.0
    pump_energy_kwh = pump_power_w * STEP / 3600.0 / 1000.0

    raw_power_like_sum_w = sum(
        float(safe_get(payload, k, 0.0))
        for k in keys.get("raw_power_like_keys", [])
        if isinstance(safe_get(payload, k, 0.0), (int, float, np.floating))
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
        "phase": params["phase"],
        "policy_type": params["policy_type"],
        "ns_offset_tag": params.get("ns_offset_tag", "none"),

        "step": step_i,
        "elapsed_day": step_i // 96 + 1,
        "elapsed_hour": step_i * STEP / 3600.0,

        "time_s": time_s,
        "day_of_week": dow,
        "hour_of_day": hour,

        "mode_for_action": mode_for_action,
        "mode_after": mode_after,
        "occupied": int(occupied),
        "time_to_next_occupied_h": t_next_occ_h,
        "time_to_next_occupied_after_h": t_next_occ_after_h,

        "tzmax_nz_setpoint_C": tzmax_nz_c,
        "tzmax_sz_setpoint_C": tzmax_sz_c,
        "tprocoo_setpoint_C": tprocoo_c,

        "tzmax_occ_nz_C": params.get("tzmax_occ_nz_C", np.nan),
        "tzmax_occ_sz_C": params.get("tzmax_occ_sz_C", np.nan),
        "tprocoo_occ_C": params.get("tprocoo_occ_C", np.nan),
        "tzmax_unocc_nz_C": params.get("tzmax_unocc_nz_C", np.nan),
        "tzmax_unocc_sz_C": params.get("tzmax_unocc_sz_C", np.nan),
        "tprocoo_unocc_C": params.get("tprocoo_unocc_C", np.nan),
        "tzmax_rec_nz_C": params.get("tzmax_rec_nz_C", np.nan),
        "tzmax_rec_sz_C": params.get("tzmax_rec_sz_C", np.nan),
        "tprocoo_rec_C": params.get("tprocoo_rec_C", np.nan),
        "recovery_hours": params.get("recovery_hours", np.nan),

        "zone_temp_avg_C": zone_avg,
        "zone_temp_max_C": zone_max,
        "zone_temp_min_C": zone_min,

        "comfort_lower_C": lower_c,
        "comfort_upper_C": upper_c,
        "temp_discomfort_K2": total_discomfort,
        "hot_discomfort_K2": hot_discomfort,
        "cold_discomfort_K2": cold_discomfort,
        "comfort_violation": int(total_discomfort > 0),
        "recovery_guard_violation": int(mode_after == "recovery" and zone_max > RECOVERY_GUARD_C),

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
        "high_price_threshold": price_features["high_price_threshold"],
        "time_to_next_high_price_h": price_features["time_to_next_high_price_h"],

        "outdoor_temp_C": k_to_c(safe_get(payload, "weaSta_reaWeaTDryBul_y", np.nan)),
        "solar_global_W_m2": safe_get(payload, "weaSta_reaWeaHGloHor_y", np.nan),
    }

    for idx, t in enumerate(zone_temps_c[:6]):
        row[f"real_zone_{idx+1}_temp_C"] = t

    return row


def summarize_case(df_case):
    g = df_case.copy()

    occ = g[g["occupied"] == 1]
    unocc = g[g["occupied"] == 0]
    unocc_far = g[g["mode_after"] == "unoccupied_far"]
    recovery = g[g["mode_after"] == "recovery"]
    high = g[g["high_price_flag"] == 1]
    non_high = g[g["high_price_flag"] == 0]

    total_energy = g["energy_kWh"].sum()
    total_cost = g["electricity_cost"].sum()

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
        "phase": g["phase"].iloc[0],
        "policy_type": g["policy_type"].iloc[0],
        "ns_offset_tag": g["ns_offset_tag"].iloc[0],

        "tzmax_occ_nz_C": g["tzmax_occ_nz_C"].iloc[0],
        "tzmax_occ_sz_C": g["tzmax_occ_sz_C"].iloc[0],
        "tprocoo_occ_C": g["tprocoo_occ_C"].iloc[0],
        "tzmax_unocc_nz_C": g["tzmax_unocc_nz_C"].iloc[0],
        "tzmax_unocc_sz_C": g["tzmax_unocc_sz_C"].iloc[0],
        "tprocoo_unocc_C": g["tprocoo_unocc_C"].iloc[0],
        "tzmax_rec_nz_C": g["tzmax_rec_nz_C"].iloc[0],
        "tzmax_rec_sz_C": g["tzmax_rec_sz_C"].iloc[0],
        "tprocoo_rec_C": g["tprocoo_rec_C"].iloc[0],
        "recovery_hours": g["recovery_hours"].iloc[0],

        "total_steps": len(g),
        "duration_days": len(g) * STEP / 3600.0 / 24.0,

        "occupied_steps": len(occ),
        "unoccupied_steps": len(unocc),
        "unoccupied_far_steps": len(unocc_far),
        "recovery_steps": len(recovery),

        "total_energy_kWh": total_energy,
        "total_electricity_cost": total_cost,
        "avg_effective_price": total_cost / total_energy if total_energy > 0 else np.nan,

        "occupied_energy_kWh": s(occ, "energy_kWh"),
        "unoccupied_energy_kWh": s(unocc, "energy_kWh"),
        "unoccupied_far_energy_kWh": s(unocc_far, "energy_kWh"),
        "recovery_energy_kWh": s(recovery, "energy_kWh"),

        "occupied_electricity_cost": s(occ, "electricity_cost"),
        "unoccupied_electricity_cost": s(unocc, "electricity_cost"),
        "unoccupied_far_electricity_cost": s(unocc_far, "electricity_cost"),
        "recovery_electricity_cost": s(recovery, "electricity_cost"),

        "high_price_energy_kWh": s(high, "energy_kWh"),
        "high_price_electricity_cost": s(high, "electricity_cost"),
        "non_high_price_energy_kWh": s(non_high, "energy_kWh"),
        "non_high_price_electricity_cost": s(non_high, "electricity_cost"),

        "total_cold_source_energy_kWh": s(g, "cold_source_energy_kWh"),
        "total_fan_energy_kWh": s(g, "fan_energy_kWh"),
        "total_pump_energy_kWh": s(g, "pump_energy_kWh"),

        "mean_total_hvac_power_W": m(g, "total_hvac_power_W"),
        "max_total_hvac_power_W": mx(g, "total_hvac_power_W"),
        "mean_raw_power_like_sum_W": m(g, "raw_power_like_sum_W"),

        "occupied_discomfort": s(occ, "temp_discomfort_K2"),
        "occupied_hot_discomfort": s(occ, "hot_discomfort_K2"),
        "occupied_cold_discomfort": s(occ, "cold_discomfort_K2"),
        "occupied_violation_hours": ((occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(occ) else 0.0,

        "unoccupied_discomfort": s(unocc, "temp_discomfort_K2"),
        "unoccupied_violation_hours": ((unocc["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(unocc) else 0.0,

        "recovery_guard_violation_hours": s(g, "recovery_guard_violation") * STEP / 3600.0,

        "occupied_mean_zone_temp_C": m(occ, "zone_temp_avg_C"),
        "occupied_max_zone_temp_C": mx(occ, "zone_temp_max_C"),
        "occupied_min_zone_temp_C": mn(occ, "zone_temp_min_C"),

        "unoccupied_mean_zone_temp_C": m(unocc, "zone_temp_avg_C"),
        "unoccupied_max_zone_temp_C": mx(unocc, "zone_temp_max_C"),
        "unoccupied_min_zone_temp_C": mn(unocc, "zone_temp_min_C"),

        "unoccupied_far_mean_zone_temp_C": m(unocc_far, "zone_temp_avg_C"),
        "unoccupied_far_max_zone_temp_C": mx(unocc_far, "zone_temp_max_C"),

        "recovery_mean_zone_temp_C": m(recovery, "zone_temp_avg_C"),
        "recovery_max_zone_temp_C": mx(recovery, "zone_temp_max_C"),

        "mean_tzmax_nz_C": m(g, "tzmax_nz_setpoint_C"),
        "mean_tzmax_sz_C": m(g, "tzmax_sz_setpoint_C"),
        "mean_tprocoo_C": m(g, "tprocoo_setpoint_C"),

        "mean_tzmax_occupied_nz_C": m(occ, "tzmax_nz_setpoint_C"),
        "mean_tzmax_occupied_sz_C": m(occ, "tzmax_sz_setpoint_C"),
        "mean_tprocoo_occupied_C": m(occ, "tprocoo_setpoint_C"),

        "mean_tzmax_unoccupied_nz_C": m(unocc, "tzmax_nz_setpoint_C"),
        "mean_tzmax_unoccupied_sz_C": m(unocc, "tzmax_sz_setpoint_C"),
        "mean_tprocoo_unoccupied_C": m(unocc, "tprocoo_setpoint_C"),

        "max_outdoor_temp_C": mx(g, "outdoor_temp_C"),
        "mean_outdoor_temp_C": m(g, "outdoor_temp_C"),
        "max_solar_global_W_m2": mx(g, "solar_global_W_m2"),
    }


def summarize_daily(df_case):
    rows = []

    for day, g in df_case.groupby("elapsed_day"):
        occ = g[g["occupied"] == 1]
        unocc = g[g["occupied"] == 0]
        high = g[g["high_price_flag"] == 1]

        rows.append({
            "case": g["case"].iloc[0],
            "phase": g["phase"].iloc[0],
            "elapsed_day": day,

            "total_energy_kWh": g["energy_kWh"].sum(),
            "total_electricity_cost": g["electricity_cost"].sum(),

            "occupied_energy_kWh": occ["energy_kWh"].sum() if len(occ) else 0.0,
            "unoccupied_energy_kWh": unocc["energy_kWh"].sum() if len(unocc) else 0.0,

            "high_price_energy_kWh": high["energy_kWh"].sum() if len(high) else 0.0,
            "high_price_electricity_cost": high["electricity_cost"].sum() if len(high) else 0.0,

            "occupied_discomfort": occ["temp_discomfort_K2"].sum() if len(occ) else 0.0,
            "occupied_violation_hours": ((occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600.0) if len(occ) else 0.0,

            "occupied_max_zone_temp_C": occ["zone_temp_max_C"].max() if len(occ) else np.nan,
            "occupied_min_zone_temp_C": occ["zone_temp_min_C"].min() if len(occ) else np.nan,

            "unoccupied_max_zone_temp_C": unocc["zone_temp_max_C"].max() if len(unocc) else np.nan,
            "unoccupied_mean_zone_temp_C": unocc["zone_temp_avg_C"].mean() if len(unocc) else np.nan,

            "mean_tzmax_nz_C": g["tzmax_nz_setpoint_C"].mean(),
            "mean_tzmax_sz_C": g["tzmax_sz_setpoint_C"].mean(),
            "mean_tprocoo_C": g["tprocoo_setpoint_C"].mean(),
        })

    return pd.DataFrame(rows)


# ============================================================
# Running one case
# ============================================================
def run_case(testid, case_name, policy, params, keys):
    payload = initialize_case(testid)

    rows = []

    for i in range(N_STEPS):
        tzmax_nz_c, tzmax_sz_c, tprocoo_c, mode, t_next_occ_h = policy(payload)

        control_payload = build_setpoint_payload(
            tzmax_nz_c=tzmax_nz_c,
            tzmax_sz_c=tzmax_sz_c,
            tprocoo_c=tprocoo_c,
        )

        payload = advance_case(testid, control_payload)

        row = extract_row(
            payload=payload,
            case_name=case_name,
            step_i=i,
            tzmax_nz_c=tzmax_nz_c,
            tzmax_sz_c=tzmax_sz_c,
            tprocoo_c=tprocoo_c,
            mode_for_action=mode,
            t_next_occ_h=t_next_occ_h,
            params=params,
            keys=keys,
        )

        rows.append(row)

        if i > 0 and i % 336 == 0:
            pd.DataFrame(rows).to_csv(
                SCRIPT_DIR / f"tmp_{case_name[:80]}_partial.csv",
                index=False,
                encoding="utf-8-sig",
            )

    return pd.DataFrame(rows)


def write_outputs_incremental(df_case, summary_rows, daily_rows):
    if df_case is not None and len(df_case) > 0:
        write_header = not OUT_DETAIL.exists()
        df_case.to_csv(
            OUT_DETAIL,
            mode="a",
            header=write_header,
            index=False,
            encoding="utf-8-sig",
        )

    summary = pd.DataFrame(summary_rows)
    if len(summary) > 0:
        summary["rank_by_cost"] = summary["total_electricity_cost"].rank(method="min")
        summary["rank_by_energy"] = summary["total_energy_kWh"].rank(method="min")
        summary["rank_by_occupied_discomfort"] = summary["occupied_discomfort"].rank(method="min")
        summary["rank_by_occupied_violation_hours"] = summary["occupied_violation_hours"].rank(method="min")

        ranking = summary.sort_values("total_electricity_cost").reset_index(drop=True)

        summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
        ranking.to_csv(OUT_RANKING, index=False, encoding="utf-8-sig")

    if len(daily_rows) > 0:
        daily = pd.concat(daily_rows, ignore_index=True)
        daily.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")


# ============================================================
# Case list construction
# ============================================================
def build_9_1A_cases():
    cases = []
    for tzmax, tprocoo in product(ALL_DAY_TZMAX_LIST, ALL_DAY_TPROCOO_LIST):
        cases.append(all_day_case(tzmax, tprocoo))
    return cases


def build_9_1B_cases():
    cases = []
    for tzmax_occ, tprocoo_occ, tzmax_unocc, tprocoo_unocc in product(
        TZMAX_OCC_LIST,
        TPROCOO_OCC_LIST,
        TZMAX_UNOCC_LIST,
        TPROCOO_UNOCC_LIST,
    ):
        cases.append(
            segmented_case(
                tzmax_occ=tzmax_occ,
                tprocoo_occ=tprocoo_occ,
                tzmax_unocc=tzmax_unocc,
                tprocoo_unocc=tprocoo_unocc,
                tzmax_rec=TZMAX_REC_C,
                tprocoo_rec=TPROCOO_REC_C,
                recovery_hours=RECOVERY_HOURS,
                phase="9-1B_segmented_fixed_activate_realzone",
            )
        )
    return cases


def build_9_1C_cases_from_summary(summary_rows):
    summary = pd.DataFrame(summary_rows)

    if len(summary) == 0:
        return []

    b = summary[summary["phase"] == "9-1B_segmented_fixed_activate_realzone"].copy()
    if len(b) == 0:
        return []

    b["comfort_ok"] = (b["occupied_violation_hours"] <= 20.0).astype(int)
    b = b.sort_values(["comfort_ok", "total_electricity_cost"], ascending=[False, True])

    top = b.head(TOP_N_FOR_NS_OFFSET)

    cases = []
    for top_idx, (_, row) in enumerate(top.iterrows()):
        for tag, occ_nz_off, occ_sz_off, unocc_nz_off, unocc_sz_off in NS_OFFSET_VARIANTS:
            cases.append(
                ns_offset_case(
                    base_summary_row=row,
                    tag=f"top{top_idx}_{tag}",
                    occ_nz_off=occ_nz_off,
                    occ_sz_off=occ_sz_off,
                    unocc_nz_off=unocc_nz_off,
                    unocc_sz_off=unocc_sz_off,
                )
            )

    seen = set()
    unique = []
    for case_name, policy, params in cases:
        if case_name not in seen:
            seen.add(case_name)
            unique.append((case_name, policy, params))

    return unique


# ============================================================
# Main
# ============================================================
def main():
    if OVERWRITE_OUTPUTS:
        for p in [OUT_DETAIL, OUT_SUMMARY, OUT_RANKING, OUT_DAILY, OUT_ZONE_KEY_CANDIDATES]:
            if p.exists():
                p.unlink()

    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    print("\n====================================================")
    print("9-1F fixed scan with activate + real zone temperature detection")
    print("TESTCASE:", TESTCASE_NAME)
    print("START_TIME_S:", START_TIME_S)
    print("N_DAYS:", N_DAYS)
    print("N_STEPS per case:", N_STEPS)
    print("SET_RELATED_COO_SUPPLY:", SET_RELATED_COO_SUPPLY)
    print("====================================================")

    testid = select_testcase(max_retries=1)
    set_step(testid, STEP)

    keys = detect_keys(testid)

    summary_rows = []
    daily_rows = []

    # ------------------------------------------------------------
    # 9-1A
    # ------------------------------------------------------------
    cases_a = build_9_1A_cases()
    print("\n====================================================")
    print("Running 9-1A all-day fixed scan")
    print("Cases:", len(cases_a))
    print("====================================================")

    for idx, (case_name, policy, params) in enumerate(cases_a, start=1):
        print(f"\n[9-1A {idx}/{len(cases_a)}] {case_name}")

        try:
            df_case = run_case(testid, case_name, policy, params, keys)
            summary = summarize_case(df_case)
            summary_rows.append(summary)
            daily_rows.append(summarize_daily(df_case))
            write_outputs_incremental(df_case, summary_rows, daily_rows)

            print(
                f"Done A: cost={summary['total_electricity_cost']:.2f}, "
                f"energy={summary['total_energy_kWh']:.2f}, "
                f"occ_dis={summary['occupied_discomfort']:.2f}, "
                f"occ_vio={summary['occupied_violation_hours']:.2f}h, "
                f"occ_Tmax={summary['occupied_max_zone_temp_C']:.2f}C, "
                f"unocc_Tmean={summary['unoccupied_mean_zone_temp_C']:.2f}C"
            )

        except Exception as e:
            print("[ERROR] failed:", case_name)
            print(e)

    # ------------------------------------------------------------
    # 9-1B
    # ------------------------------------------------------------
    cases_b = build_9_1B_cases()
    print("\n====================================================")
    print("Running 9-1B segmented fixed scan")
    print("Cases:", len(cases_b))
    print("====================================================")

    for idx, (case_name, policy, params) in enumerate(cases_b, start=1):
        print(f"\n[9-1B {idx}/{len(cases_b)}] {case_name}")

        try:
            df_case = run_case(testid, case_name, policy, params, keys)
            summary = summarize_case(df_case)
            summary_rows.append(summary)
            daily_rows.append(summarize_daily(df_case))
            write_outputs_incremental(df_case, summary_rows, daily_rows)

            print(
                f"Done B: cost={summary['total_electricity_cost']:.2f}, "
                f"energy={summary['total_energy_kWh']:.2f}, "
                f"occ_dis={summary['occupied_discomfort']:.2f}, "
                f"occ_vio={summary['occupied_violation_hours']:.2f}h, "
                f"occ_Tmax={summary['occupied_max_zone_temp_C']:.2f}C, "
                f"unocc_Tmean={summary['unoccupied_mean_zone_temp_C']:.2f}C"
            )

            current = pd.DataFrame(summary_rows).sort_values("total_electricity_cost").head(10)
            show_cols = [
                "phase",
                "total_electricity_cost",
                "total_energy_kWh",
                "occupied_discomfort",
                "occupied_violation_hours",
                "occupied_max_zone_temp_C",
                "tzmax_occ_nz_C",
                "tprocoo_occ_C",
                "tzmax_unocc_nz_C",
                "tprocoo_unocc_C",
            ]
            print("\nCurrent top 10 by cost:")
            print(current[show_cols].to_string(index=False))

        except Exception as e:
            print("[ERROR] failed:", case_name)
            print(e)

    # ------------------------------------------------------------
    # 9-1C
    # ------------------------------------------------------------
    cases_c = build_9_1C_cases_from_summary(summary_rows)
    print("\n====================================================")
    print("Running 9-1C north/south offset tuning")
    print("Cases:", len(cases_c))
    print("====================================================")

    for idx, (case_name, policy, params) in enumerate(cases_c, start=1):
        print(f"\n[9-1C {idx}/{len(cases_c)}] {case_name}")

        try:
            df_case = run_case(testid, case_name, policy, params, keys)
            summary = summarize_case(df_case)
            summary_rows.append(summary)
            daily_rows.append(summarize_daily(df_case))
            write_outputs_incremental(df_case, summary_rows, daily_rows)

            print(
                f"Done C: cost={summary['total_electricity_cost']:.2f}, "
                f"energy={summary['total_energy_kWh']:.2f}, "
                f"occ_dis={summary['occupied_discomfort']:.2f}, "
                f"occ_vio={summary['occupied_violation_hours']:.2f}h, "
                f"occ_Tmax={summary['occupied_max_zone_temp_C']:.2f}C"
            )

        except Exception as e:
            print("[ERROR] failed:", case_name)
            print(e)

    # ------------------------------------------------------------
    # Final output
    # ------------------------------------------------------------
    write_outputs_incremental(None, summary_rows, daily_rows)

    print("\n====================================================")
    print("9-1F scan finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print(OUT_RANKING)
    print(OUT_DAILY)
    print(OUT_ZONE_KEY_CANDIDATES)
    print("====================================================")

    if OUT_RANKING.exists():
        ranking = pd.read_csv(OUT_RANKING)

        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 360)

        keep_cols = [
            "phase",
            "case",
            "total_electricity_cost",
            "total_energy_kWh",
            "high_price_electricity_cost",
            "total_cold_source_energy_kWh",
            "total_fan_energy_kWh",
            "total_pump_energy_kWh",
            "occupied_discomfort",
            "occupied_violation_hours",
            "occupied_max_zone_temp_C",
            "occupied_min_zone_temp_C",
            "unoccupied_energy_kWh",
            "unoccupied_mean_zone_temp_C",
            "unoccupied_max_zone_temp_C",
            "tzmax_occ_nz_C",
            "tzmax_occ_sz_C",
            "tprocoo_occ_C",
            "tzmax_unocc_nz_C",
            "tzmax_unocc_sz_C",
            "tprocoo_unocc_C",
            "tzmax_rec_nz_C",
            "tprocoo_rec_C",
        ]
        keep_cols = [c for c in keep_cols if c in ranking.columns]

        print("\nFinal top 30 by total electricity cost:")
        print(ranking[keep_cols].head(30).to_string(index=False))


if __name__ == "__main__":
    main()