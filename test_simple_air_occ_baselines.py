import time
import math
from pathlib import Path

import requests
import numpy as np
import pandas as pd


# ============================================================
# Basic settings
# ============================================================
BASE_URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_air"

START_TIME = 16887600

STEP = 900          # 15 min
WARMUP = 604800     # 7 days
N_DAYS = 5
N_STEPS = N_DAYS * 24 * 4

# Occupancy schedule
OCC_START_HOUR = 8
OCC_END_HOUR = 18

# Occupied comfort bounds
OCC_COMFORT_LOWER_C = 20.0
OCC_COMFORT_UPPER_C = 26.0

# Unoccupied relaxed bounds
UNOCC_COMFORT_LOWER_C = 18.0
UNOCC_COMFORT_UPPER_C = 30.0

# Zone setpoints
OCC_ZONE_COOLING_SETPOINT_C = 26.0
OCC_ZONE_HEATING_SETPOINT_C = 20.0
UNOCC_ZONE_COOLING_SETPOINT_C = 30.0
UNOCC_ZONE_HEATING_SETPOINT_C = 18.0

# Fixed SAT cases
FIXED_SAT_SETPOINTS_C = [12.0, 14.0, 16.0, 18.0, 20.0]

# Rule-based SAT control
SAT_MIN_C = 12.0
SAT_MAX_C = 18.0
SAT_INITIAL_C = 14.0
MAX_DELTA_C = 0.5

OUT_DETAIL = "simple_air_occ_baselines_tests.csv"
OUT_SUMMARY = "simple_air_occ_baselines_summary.csv"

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


def safe_get(payload, key, default=0.0):
    return payload[key] if key in payload else default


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


def get_hour_of_day(time_s):
    return (time_s % 86400) / 3600.0


def is_occupied(time_s):
    hour = get_hour_of_day(time_s)
    return OCC_START_HOUR <= hour < OCC_END_HOUR


def get_comfort_bounds(time_s):
    if is_occupied(time_s):
        return OCC_COMFORT_LOWER_C, OCC_COMFORT_UPPER_C
    return UNOCC_COMFORT_LOWER_C, UNOCC_COMFORT_UPPER_C


def get_zone_setpoints(time_s):
    if is_occupied(time_s):
        return OCC_ZONE_HEATING_SETPOINT_C, OCC_ZONE_COOLING_SETPOINT_C
    return UNOCC_ZONE_HEATING_SETPOINT_C, UNOCC_ZONE_COOLING_SETPOINT_C


def calc_discomfort(zone_temps_c, lower_c, upper_c):
    discomfort = 0.0

    for t in zone_temps_c:
        discomfort += max(0.0, t - upper_c) ** 2
        discomfort += max(0.0, lower_c - t) ** 2

    return discomfort


# ============================================================
# BOPTEST API functions
# ============================================================
def select_testcase(max_retries=2):
    for attempt in range(1, max_retries + 1):
        try:
            print(f"\nSelecting testcase: {TESTCASE}, attempt {attempt}/{max_retries}")

            r = SESSION.post(
                f"{BASE_URL}/testcases/{TESTCASE}/select",
                timeout=300,
            )

            print("Select response:", r.text[:300])
            r.raise_for_status()

            testid = r.json()["testid"]
            print("Selected testid:", testid)
            return testid

        except Exception as e:
            print(f"Select failed: {e}")

            if attempt < max_retries:
                print("Waiting 20 seconds before retry...")
                time.sleep(20)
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


# ============================================================
# Control payloads
# ============================================================
def build_zone_setpoint_payload(current_time_s):
    payload = {}

    heating_sp_c, cooling_sp_c = get_zone_setpoints(current_time_s)

    zones = ["Cor", "Eas", "Nor", "Sou", "Wes"]

    for z in zones:
        payload[f"hvac_oveZonSup{z}_TZonCooSet_activate"] = 1
        payload[f"hvac_oveZonSup{z}_TZonCooSet_u"] = c_to_k(cooling_sp_c)

        payload[f"hvac_oveZonSup{z}_TZonHeaSet_activate"] = 1
        payload[f"hvac_oveZonSup{z}_TZonHeaSet_u"] = c_to_k(heating_sp_c)

    return payload


def build_advance_payload(current_time_s, sat_setpoint_c=None):
    payload = build_zone_setpoint_payload(current_time_s)

    if sat_setpoint_c is None:
        payload["hvac_oveAhu_TSupSet_activate"] = 0
    else:
        payload["hvac_oveAhu_TSupSet_activate"] = 1
        payload["hvac_oveAhu_TSupSet_u"] = c_to_k(sat_setpoint_c)

    return payload


# ============================================================
# Rule-based SAT controller
# ============================================================
def apply_rate_limit(target_sat_c, current_sat_c):
    delta = target_sat_c - current_sat_c
    delta = clip(delta, -MAX_DELTA_C, MAX_DELTA_C)
    return current_sat_c + delta


def rule_sat_controller(current_sat_c, zone_temps_c, outdoor_temp_c, solar_global, current_time_s):
    """
    Rule-based baseline with occupancy-aware comfort.

    Occupied:
        more conservative, protect 20–26℃.
    Unoccupied:
        relaxed, allow higher SAT to reduce cooling.
    """

    occupied = is_occupied(current_time_s)
    lower_c, upper_c = get_comfort_bounds(current_time_s)

    zone_max = max(zone_temps_c)
    zone_avg = sum(zone_temps_c) / len(zone_temps_c)

    target_sat_c = current_sat_c

    if occupied:
        # Strong comfort protection
        if zone_max > upper_c:
            target_sat_c = current_sat_c - 1.0

        # Near occupied upper limit
        elif zone_max > upper_c - 0.3:
            target_sat_c = current_sat_c - 0.5

        # Hot weather and strong solar: be conservative
        elif outdoor_temp_c > 30.0 and solar_global > 500.0 and zone_max > upper_c - 0.8:
            target_sat_c = current_sat_c - 0.25

        # Safe cooling margin: raise SAT
        elif zone_max < upper_c - 1.0 and zone_avg < upper_c - 1.3:
            target_sat_c = current_sat_c + 0.5

        # Slightly safe condition: small raise
        elif zone_max < upper_c - 0.6:
            target_sat_c = current_sat_c + 0.25

        else:
            target_sat_c = current_sat_c

    else:
        # Unoccupied period: relaxed comfort, allow higher SAT
        if zone_max > upper_c:
            target_sat_c = current_sat_c - 0.5
        elif zone_max < upper_c - 1.0:
            target_sat_c = current_sat_c + 0.5
        else:
            target_sat_c = current_sat_c + 0.25

    target_sat_c = clip(target_sat_c, SAT_MIN_C, SAT_MAX_C)
    next_sat_c = apply_rate_limit(target_sat_c, current_sat_c)
    next_sat_c = clip(next_sat_c, SAT_MIN_C, SAT_MAX_C)

    return next_sat_c


# ============================================================
# Data extraction
# ============================================================
def extract_zone_temps(payload):
    return [
        k_to_c(payload["hvac_reaZonCor_TZon_y"]),
        k_to_c(payload["hvac_reaZonEas_TZon_y"]),
        k_to_c(payload["hvac_reaZonNor_TZon_y"]),
        k_to_c(payload["hvac_reaZonSou_TZon_y"]),
        k_to_c(payload["hvac_reaZonWes_TZon_y"]),
    ]


def extract_total_hvac_power_w(payload):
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


def extract_row(payload, case_name, step_index, sat_setpoint_c):
    time_s = payload["time"]
    hour = get_hour_of_day(time_s)
    occupied = is_occupied(time_s)

    lower_c, upper_c = get_comfort_bounds(time_s)
    heating_sp_c, cooling_sp_c = get_zone_setpoints(time_s)

    zone_temps = extract_zone_temps(payload)
    discomfort = calc_discomfort(zone_temps, lower_c, upper_c)

    chiller_power_w = safe_get(payload, "chi_reaPChi_y", 0.0)
    chw_pump_power_w = safe_get(payload, "chi_reaPPumDis_y", 0.0)

    heat_pump_power_w = safe_get(payload, "heaPum_reaPHeaPum_y", 0.0)
    hw_pump_power_w = safe_get(payload, "heaPum_reaPPumDis_y", 0.0)

    ahu_fan_power_w = safe_get(payload, "hvac_reaAhu_PFanSup_y", 0.0)
    ahu_cooling_pump_power_w = safe_get(payload, "hvac_reaAhu_PPumCoo_y", 0.0)
    ahu_heating_pump_power_w = safe_get(payload, "hvac_reaAhu_PPumHea_y", 0.0)

    total_hvac_power_w = (
        chiller_power_w
        + chw_pump_power_w
        + heat_pump_power_w
        + hw_pump_power_w
        + ahu_fan_power_w
        + ahu_cooling_pump_power_w
        + ahu_heating_pump_power_w
    )

    energy_kwh = total_hvac_power_w * STEP / 3600 / 1000

    row = {
        "case": case_name,
        "step": step_index,
        "time_s": time_s,
        "hour_of_day": hour,
        "occupied": int(occupied),

        "sat_setpoint_C": sat_setpoint_c,
        "actual_ahu_supply_air_temp_C": k_to_c(payload["hvac_reaAhu_TSup_y"]),
        "ahu_mixed_air_temp_C": k_to_c(payload["hvac_reaAhu_TMix_y"]),
        "ahu_return_air_temp_C": k_to_c(payload["hvac_reaAhu_TRet_y"]),
        "ahu_supply_air_flow_m3_s": safe_get(payload, "hvac_reaAhu_V_flow_sup_y", 0.0),

        "zone_temp_cor_C": zone_temps[0],
        "zone_temp_eas_C": zone_temps[1],
        "zone_temp_nor_C": zone_temps[2],
        "zone_temp_sou_C": zone_temps[3],
        "zone_temp_wes_C": zone_temps[4],
        "zone_temp_avg_C": sum(zone_temps) / len(zone_temps),
        "zone_temp_max_C": max(zone_temps),
        "zone_temp_min_C": min(zone_temps),

        "outdoor_temp_C": k_to_c(payload["weaSta_reaWeaTDryBul_y"]),
        "outdoor_wetbulb_C": k_to_c(payload["weaSta_reaWeaTWetBul_y"]),
        "relative_humidity": safe_get(payload, "weaSta_reaWeaRelHum_y", 0.0),
        "solar_global_W_m2": safe_get(payload, "weaSta_reaWeaHGloHor_y", 0.0),

        "chiller_supply_water_temp_C": k_to_c(safe_get(payload, "chi_reaTSup_y", 273.15)),
        "chiller_return_water_temp_C": k_to_c(safe_get(payload, "chi_reaTRet_y", 273.15)),
        "chiller_supply_flow_m3_s": safe_get(payload, "chi_reaFloSup_y", 0.0),

        "chiller_power_W": chiller_power_w,
        "chw_distribution_pump_power_W": chw_pump_power_w,
        "heat_pump_power_W": heat_pump_power_w,
        "hw_distribution_pump_power_W": hw_pump_power_w,
        "ahu_supply_fan_power_W": ahu_fan_power_w,
        "ahu_cooling_coil_pump_power_W": ahu_cooling_pump_power_w,
        "ahu_heating_coil_pump_power_W": ahu_heating_pump_power_w,
        "total_hvac_power_W": total_hvac_power_w,
        "energy_kWh": energy_kwh,

        "temp_discomfort_K2": discomfort,
        "comfort_violation": int(discomfort > 0),

        "zone_heating_setpoint_C": heating_sp_c,
        "zone_cooling_setpoint_C": cooling_sp_c,
        "comfort_lower_C": lower_c,
        "comfort_upper_C": upper_c,
    }

    return row


# ============================================================
# Case runners
# ============================================================
def run_baseline_default_sat(testid):
    case_name = "baseline_default_AHU_SAT_occ"
    print("\n====================================================")
    print(f"Running case: {case_name}")
    print("====================================================")

    payload = initialize_case(testid)
    rows = []

    for i in range(N_STEPS):
        current_time_s = payload["time"]

        control_payload = build_advance_payload(
            current_time_s=current_time_s,
            sat_setpoint_c=None,
        )

        payload = advance(testid, control_payload)

        row = extract_row(
            payload=payload,
            case_name=case_name,
            step_index=i,
            sat_setpoint_c=np.nan,
        )

        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"occ={row['occupied']}, "
                f"SAT_actual={row['actual_ahu_supply_air_temp_C']:.2f}°C, "
                f"Tz_max={row['zone_temp_max_C']:.2f}°C, "
                f"Ptot={row['total_hvac_power_W']:.1f} W"
            )

    return rows


def run_fixed_sat(testid, sat_c):
    case_name = f"fixed_SAT_{sat_c:.1f}C_occ"
    print("\n====================================================")
    print(f"Running case: {case_name}")
    print("====================================================")

    payload = initialize_case(testid)
    rows = []

    for i in range(N_STEPS):
        current_time_s = payload["time"]

        control_payload = build_advance_payload(
            current_time_s=current_time_s,
            sat_setpoint_c=sat_c,
        )

        payload = advance(testid, control_payload)

        row = extract_row(
            payload=payload,
            case_name=case_name,
            step_index=i,
            sat_setpoint_c=sat_c,
        )

        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"occ={row['occupied']}, "
                f"SAT={sat_c:.1f}°C, "
                f"Tz_max={row['zone_temp_max_C']:.2f}°C, "
                f"Ptot={row['total_hvac_power_W']:.1f} W"
            )

    return rows


def run_rule_sat(testid):
    case_name = "rule_based_SAT_occ"
    print("\n====================================================")
    print(f"Running case: {case_name}")
    print("====================================================")

    payload = initialize_case(testid)
    rows = []

    current_sat_c = SAT_INITIAL_C

    for i in range(N_STEPS):
        current_time_s = payload["time"]

        control_payload = build_advance_payload(
            current_time_s=current_time_s,
            sat_setpoint_c=current_sat_c,
        )

        payload = advance(testid, control_payload)

        zone_temps = extract_zone_temps(payload)
        outdoor_temp_c = k_to_c(payload["weaSta_reaWeaTDryBul_y"])
        solar_global = safe_get(payload, "weaSta_reaWeaHGloHor_y", 0.0)

        next_sat_c = rule_sat_controller(
            current_sat_c=current_sat_c,
            zone_temps_c=zone_temps,
            outdoor_temp_c=outdoor_temp_c,
            solar_global=solar_global,
            current_time_s=payload["time"],
        )

        row = extract_row(
            payload=payload,
            case_name=case_name,
            step_index=i,
            sat_setpoint_c=current_sat_c,
        )

        row["sat_next_C"] = next_sat_c

        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"occ={row['occupied']}, "
                f"SAT={current_sat_c:.2f}°C, "
                f"nextSAT={next_sat_c:.2f}°C, "
                f"Tz_max={row['zone_temp_max_C']:.2f}°C, "
                f"Ptot={row['total_hvac_power_W']:.1f} W"
            )

        current_sat_c = next_sat_c

    return rows


# ============================================================
# Summary
# ============================================================
def make_summary(df):
    grouped = df.groupby("case")

    summary = grouped.agg(
        total_energy_kWh=("energy_kWh", "sum"),
        occupied_energy_kWh=("energy_kWh", lambda x: x[df.loc[x.index, "occupied"] == 1].sum()),
        unoccupied_energy_kWh=("energy_kWh", lambda x: x[df.loc[x.index, "occupied"] == 0].sum()),

        total_discomfort=("temp_discomfort_K2", "sum"),
        occupied_discomfort=("temp_discomfort_K2", lambda x: x[df.loc[x.index, "occupied"] == 1].sum()),
        unoccupied_discomfort=("temp_discomfort_K2", lambda x: x[df.loc[x.index, "occupied"] == 0].sum()),

        comfort_violation_hours=("comfort_violation", lambda x: x.sum() * STEP / 3600),
        occupied_violation_hours=("comfort_violation", lambda x: ((x == 1) & (df.loc[x.index, "occupied"] == 1)).sum() * STEP / 3600),
        unoccupied_violation_hours=("comfort_violation", lambda x: ((x == 1) & (df.loc[x.index, "occupied"] == 0)).sum() * STEP / 3600),

        max_zone_temp_C=("zone_temp_max_C", "max"),
        mean_zone_temp_C=("zone_temp_avg_C", "mean"),

        mean_sat_setpoint_C=("sat_setpoint_C", "mean"),
        min_sat_setpoint_C=("sat_setpoint_C", "min"),
        max_sat_setpoint_C=("sat_setpoint_C", "max"),
        mean_actual_ahu_supply_air_temp_C=("actual_ahu_supply_air_temp_C", "mean"),

        mean_total_hvac_power_W=("total_hvac_power_W", "mean"),
        max_total_hvac_power_W=("total_hvac_power_W", "max"),

        mean_chiller_power_W=("chiller_power_W", "mean"),
        mean_fan_power_W=("ahu_supply_fan_power_W", "mean"),

        total_chiller_energy_kWh=("chiller_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
        total_fan_energy_kWh=("ahu_supply_fan_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
        total_chw_pump_energy_kWh=("chw_distribution_pump_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
        total_heat_pump_energy_kWh=("heat_pump_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
        total_hw_pump_energy_kWh=("hw_distribution_pump_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
        total_ahu_cooling_pump_energy_kWh=("ahu_cooling_coil_pump_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
        total_ahu_heating_pump_energy_kWh=("ahu_heating_coil_pump_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
    )

    return summary.reset_index()


# ============================================================
# Main
# ============================================================
def main():
    Path(".").mkdir(parents=True, exist_ok=True)

    if not wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready. Please start Docker/BOPTEST services first.")

    testid = select_testcase(max_retries=2)
    set_step(testid)

    all_rows = []

    # Baseline default AHU SAT
    all_rows.extend(run_baseline_default_sat(testid))
    pd.DataFrame(all_rows).to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

    # Fixed SAT cases
    for sat_c in FIXED_SAT_SETPOINTS_C:
        all_rows.extend(run_fixed_sat(testid, sat_c))
        pd.DataFrame(all_rows).to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

    # Rule-based SAT
    all_rows.extend(run_rule_sat(testid))

    df = pd.DataFrame(all_rows)
    summary = make_summary(df)

    df.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("Occupancy-aware baseline experiments finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print(summary)


if __name__ == "__main__":
    main()