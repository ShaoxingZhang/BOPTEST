import time
import subprocess
from pathlib import Path

import requests
import pandas as pd


# ============================================================
# User settings
# ============================================================
BASE_URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_air"
COMPOSE_DIR = "/mnt/c/boptest/project1-boptest-master"

# Hottest window selected from weather scan
START_TIME = 16887600

STEP = 900          # 15 min
WARMUP = 604800     # 7 days
N_DAYS = 5
N_STEPS = N_DAYS * 24 * 4

# Zone setpoints
ZONE_COOLING_SETPOINT_C = 26.0
ZONE_HEATING_SETPOINT_C = 20.0

# Comfort evaluation bounds
COMFORT_UPPER_C = 26.0
COMFORT_LOWER_C = 20.0

# Rule-based SAT control range
SAT_MIN_C = 12.0
SAT_MAX_C = 18.0
SAT_INITIAL_C = 14.0
MAX_DELTA_C = 0.5

# Whether to clear old BOPTEST jobs / test IDs before running
RESET_BOPTEST_BEFORE_RUN = True

# Output files
OUT_DETAIL = "simple_air_rule_sat_hot_tests.csv"
OUT_SUMMARY = "simple_air_rule_sat_hot_summary.csv"

# Do not use system proxy for localhost
SESSION = requests.Session()
SESSION.trust_env = False


# ============================================================
# BOPTEST helper functions
# ============================================================
def run_cmd(cmd, cwd=COMPOSE_DIR, timeout=180, check=True):
    print(f"\n>>> {cmd}")

    result = subprocess.run(
        cmd,
        shell=True,
        cwd=cwd,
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

    return result


def wait_api_ready(timeout_s=120):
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


def reset_boptest():
    print("\n==============================")
    print("Resetting BOPTEST services")
    print("==============================")

    api_ok = wait_api_ready(timeout_s=15)

    if not api_ok:
        print("BOPTEST API is not ready. Trying to start core services...")
        run_cmd(
            "docker compose up -d --no-build redis minio web worker",
            timeout=240,
            check=True,
        )

        if not wait_api_ready(timeout_s=120):
            raise RuntimeError("BOPTEST API is still not ready after starting services.")

    run_cmd("docker compose exec -T redis redis-cli FLUSHALL", timeout=60)
    run_cmd("docker compose restart web worker redis", timeout=180)

    print("Waiting after restart...")
    time.sleep(20)

    if not wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready after reset.")

    print("BOPTEST reset completed.")


def select_testcase(max_retries=2):
    for attempt in range(1, max_retries + 1):
        try:
            print(f"\nSelecting testcase, attempt {attempt}/{max_retries}...")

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
            print(f"Select testcase failed: {e}")

            if attempt < max_retries:
                print("Reset BOPTEST and retry...")
                reset_boptest()
            else:
                raise


def put_json(url, data, timeout=240):
    r = SESSION.put(url, json=data, timeout=timeout)
    print("PUT response:", r.text[:250])
    r.raise_for_status()
    return r.json()


def post_json(url, data, timeout=180):
    r = SESSION.post(url, json=data, timeout=timeout)
    r.raise_for_status()
    return r.json()


# ============================================================
# Calculation helper functions
# ============================================================
def k_to_c(x):
    return x - 273.15


def c_to_k(x):
    return x + 273.15


def safe_get(payload, key, default=0.0):
    return payload[key] if key in payload else default


def calc_discomfort(zone_temps_c):
    discomfort = 0.0

    for t in zone_temps_c:
        discomfort += max(0.0, t - COMFORT_UPPER_C) ** 2
        discomfort += max(0.0, COMFORT_LOWER_C - t) ** 2

    return discomfort


def clip(x, lower, upper):
    return max(lower, min(upper, x))


def apply_rate_limit(target_sat_c, current_sat_c):
    delta = target_sat_c - current_sat_c
    delta = clip(delta, -MAX_DELTA_C, MAX_DELTA_C)
    return current_sat_c + delta


# ============================================================
# Rule controller
# ============================================================
def rule_sat_controller(current_sat_c, zone_temps_c, outdoor_temp_c, solar_global):
    """
    Engineering rule-based controller for AHU supply air temperature.

    Logic:
    - If any zone is too hot, lower SAT.
    - If zones are safely below the upper bound, raise SAT to reduce cooling load.
    - If outdoor temperature and solar radiation are high, be more conservative.
    """

    zone_max = max(zone_temps_c)
    zone_avg = sum(zone_temps_c) / len(zone_temps_c)

    target_sat_c = current_sat_c

    # Strong comfort protection
    if zone_max > COMFORT_UPPER_C:
        target_sat_c = current_sat_c - 1.0

    # Near upper comfort limit
    elif zone_max > COMFORT_UPPER_C - 0.3:
        target_sat_c = current_sat_c - 0.5

    # Hot weather and high solar radiation: avoid increasing SAT too much
    elif outdoor_temp_c > 30.0 and solar_global > 500.0 and zone_max > COMFORT_UPPER_C - 0.8:
        target_sat_c = current_sat_c - 0.25

    # Safe and relatively cool zones: raise SAT to reduce cooling demand
    elif zone_max < COMFORT_UPPER_C - 1.0 and zone_avg < COMFORT_UPPER_C - 1.3:
        target_sat_c = current_sat_c + 0.5

    # Moderate safe condition: slightly raise SAT
    elif zone_max < COMFORT_UPPER_C - 0.6:
        target_sat_c = current_sat_c + 0.25

    # Otherwise keep current SAT
    else:
        target_sat_c = current_sat_c

    target_sat_c = clip(target_sat_c, SAT_MIN_C, SAT_MAX_C)
    next_sat_c = apply_rate_limit(target_sat_c, current_sat_c)
    next_sat_c = clip(next_sat_c, SAT_MIN_C, SAT_MAX_C)

    return next_sat_c


# ============================================================
# Payload builder
# ============================================================
def build_zone_setpoint_payload():
    payload = {}

    zones = ["Cor", "Eas", "Nor", "Sou", "Wes"]

    for z in zones:
        payload[f"hvac_oveZonSup{z}_TZonCooSet_activate"] = 1
        payload[f"hvac_oveZonSup{z}_TZonCooSet_u"] = c_to_k(ZONE_COOLING_SETPOINT_C)

        payload[f"hvac_oveZonSup{z}_TZonHeaSet_activate"] = 1
        payload[f"hvac_oveZonSup{z}_TZonHeaSet_u"] = c_to_k(ZONE_HEATING_SETPOINT_C)

    return payload


def build_advance_payload(supply_air_sp_c):
    payload = build_zone_setpoint_payload()

    payload.update({
        "hvac_oveAhu_TSupSet_activate": 1,
        "hvac_oveAhu_TSupSet_u": c_to_k(supply_air_sp_c),
    })

    return payload


# ============================================================
# Data extraction
# ============================================================
def extract_row(payload, step_index, sat_setpoint_c, sat_next_c):
    p = payload

    zone_temp_cor_c = k_to_c(p["hvac_reaZonCor_TZon_y"])
    zone_temp_eas_c = k_to_c(p["hvac_reaZonEas_TZon_y"])
    zone_temp_nor_c = k_to_c(p["hvac_reaZonNor_TZon_y"])
    zone_temp_sou_c = k_to_c(p["hvac_reaZonSou_TZon_y"])
    zone_temp_wes_c = k_to_c(p["hvac_reaZonWes_TZon_y"])

    zone_temps = [
        zone_temp_cor_c,
        zone_temp_eas_c,
        zone_temp_nor_c,
        zone_temp_sou_c,
        zone_temp_wes_c,
    ]

    chiller_power_w = safe_get(p, "chi_reaPChi_y", 0.0)
    chw_pump_power_w = safe_get(p, "chi_reaPPumDis_y", 0.0)

    heat_pump_power_w = safe_get(p, "heaPum_reaPHeaPum_y", 0.0)
    hw_pump_power_w = safe_get(p, "heaPum_reaPPumDis_y", 0.0)

    ahu_fan_power_w = safe_get(p, "hvac_reaAhu_PFanSup_y", 0.0)
    ahu_cooling_pump_power_w = safe_get(p, "hvac_reaAhu_PPumCoo_y", 0.0)
    ahu_heating_pump_power_w = safe_get(p, "hvac_reaAhu_PPumHea_y", 0.0)

    total_hvac_power_w = (
        chiller_power_w
        + chw_pump_power_w
        + heat_pump_power_w
        + hw_pump_power_w
        + ahu_fan_power_w
        + ahu_cooling_pump_power_w
        + ahu_heating_pump_power_w
    )

    discomfort = calc_discomfort(zone_temps)

    row = {
        "case": "rule_based_SAT",
        "step": step_index,
        "time_s": p["time"],

        "sat_setpoint_C": sat_setpoint_c,
        "sat_next_C": sat_next_c,
        "actual_ahu_supply_air_temp_C": k_to_c(p["hvac_reaAhu_TSup_y"]),
        "ahu_mixed_air_temp_C": k_to_c(p["hvac_reaAhu_TMix_y"]),
        "ahu_return_air_temp_C": k_to_c(p["hvac_reaAhu_TRet_y"]),
        "ahu_supply_air_flow_m3_s": safe_get(p, "hvac_reaAhu_V_flow_sup_y", 0.0),

        "zone_temp_cor_C": zone_temp_cor_c,
        "zone_temp_eas_C": zone_temp_eas_c,
        "zone_temp_nor_C": zone_temp_nor_c,
        "zone_temp_sou_C": zone_temp_sou_c,
        "zone_temp_wes_C": zone_temp_wes_c,
        "zone_temp_avg_C": sum(zone_temps) / len(zone_temps),
        "zone_temp_max_C": max(zone_temps),
        "zone_temp_min_C": min(zone_temps),

        "outdoor_temp_C": k_to_c(p["weaSta_reaWeaTDryBul_y"]),
        "outdoor_wetbulb_C": k_to_c(p["weaSta_reaWeaTWetBul_y"]),
        "relative_humidity": safe_get(p, "weaSta_reaWeaRelHum_y", 0.0),
        "solar_global_W_m2": safe_get(p, "weaSta_reaWeaHGloHor_y", 0.0),

        "chiller_supply_water_temp_C": k_to_c(safe_get(p, "chi_reaTSup_y", 273.15)),
        "chiller_return_water_temp_C": k_to_c(safe_get(p, "chi_reaTRet_y", 273.15)),
        "chiller_supply_flow_m3_s": safe_get(p, "chi_reaFloSup_y", 0.0),

        "chiller_power_W": chiller_power_w,
        "chw_distribution_pump_power_W": chw_pump_power_w,
        "heat_pump_power_W": heat_pump_power_w,
        "hw_distribution_pump_power_W": hw_pump_power_w,
        "ahu_supply_fan_power_W": ahu_fan_power_w,
        "ahu_cooling_coil_pump_power_W": ahu_cooling_pump_power_w,
        "ahu_heating_coil_pump_power_W": ahu_heating_pump_power_w,
        "total_hvac_power_W": total_hvac_power_w,

        "temp_discomfort_K2": discomfort,
        "comfort_violation": int(discomfort > 0),

        "zone_cooling_setpoint_C": ZONE_COOLING_SETPOINT_C,
        "zone_heating_setpoint_C": ZONE_HEATING_SETPOINT_C,
        "comfort_upper_C": COMFORT_UPPER_C,
        "comfort_lower_C": COMFORT_LOWER_C,
    }

    return row


def make_summary(df):
    summary = df.groupby("case").agg(
        avg_outdoor_temp_C=("outdoor_temp_C", "mean"),
        max_outdoor_temp_C=("outdoor_temp_C", "max"),
        min_outdoor_temp_C=("outdoor_temp_C", "min"),

        avg_zone_temp_C=("zone_temp_avg_C", "mean"),
        max_zone_temp_C=("zone_temp_max_C", "max"),
        min_zone_temp_C=("zone_temp_min_C", "min"),

        avg_sat_setpoint_C=("sat_setpoint_C", "mean"),
        min_sat_setpoint_C=("sat_setpoint_C", "min"),
        max_sat_setpoint_C=("sat_setpoint_C", "max"),
        avg_actual_ahu_supply_air_temp_C=("actual_ahu_supply_air_temp_C", "mean"),
        avg_supply_air_flow_m3_s=("ahu_supply_air_flow_m3_s", "mean"),

        avg_total_hvac_power_W=("total_hvac_power_W", "mean"),
        max_total_hvac_power_W=("total_hvac_power_W", "max"),

        avg_chiller_power_W=("chiller_power_W", "mean"),
        avg_fan_power_W=("ahu_supply_fan_power_W", "mean"),
        avg_chw_pump_power_W=("chw_distribution_pump_power_W", "mean"),

        total_temp_discomfort_K2=("temp_discomfort_K2", "sum"),
        comfort_violation_hours=("comfort_violation", lambda x: x.sum() * STEP / 3600),

        total_hvac_energy_kWh=("total_hvac_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
        chiller_energy_kWh=("chiller_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
        fan_energy_kWh=("ahu_supply_fan_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
        chw_pump_energy_kWh=("chw_distribution_pump_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
    )

    return summary


# ============================================================
# Main experiment
# ============================================================
def initialize_case(testid):
    put_json(
        f"{BASE_URL}/initialize/{testid}",
        {
            "start_time": START_TIME,
            "warmup_period": WARMUP,
        },
        timeout=300,
    )


def main():
    Path(".").mkdir(parents=True, exist_ok=True)

    if RESET_BOPTEST_BEFORE_RUN:
        reset_boptest()
    else:
        if not wait_api_ready(timeout_s=30):
            raise RuntimeError("BOPTEST API is not ready.")

    testid = select_testcase(max_retries=2)

    put_json(
        f"{BASE_URL}/step/{testid}",
        {"step": STEP},
        timeout=60,
    )

    initialize_case(testid)

    rows = []
    current_sat_c = SAT_INITIAL_C

    for i in range(N_STEPS):
        payload = build_advance_payload(current_sat_c)

        res = post_json(
            f"{BASE_URL}/advance/{testid}",
            payload,
            timeout=180,
        )

        if res.get("status") != 200:
            raise RuntimeError(f"Advance failed: {res}")

        p = res["payload"]

        zone_temps_c = [
            k_to_c(p["hvac_reaZonCor_TZon_y"]),
            k_to_c(p["hvac_reaZonEas_TZon_y"]),
            k_to_c(p["hvac_reaZonNor_TZon_y"]),
            k_to_c(p["hvac_reaZonSou_TZon_y"]),
            k_to_c(p["hvac_reaZonWes_TZon_y"]),
        ]

        outdoor_temp_c = k_to_c(p["weaSta_reaWeaTDryBul_y"])
        solar_global = safe_get(p, "weaSta_reaWeaHGloHor_y", 0.0)

        next_sat_c = rule_sat_controller(
            current_sat_c=current_sat_c,
            zone_temps_c=zone_temps_c,
            outdoor_temp_c=outdoor_temp_c,
            solar_global=solar_global,
        )

        row = extract_row(
            payload=p,
            step_index=i,
            sat_setpoint_c=current_sat_c,
            sat_next_c=next_sat_c,
        )

        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"time={row['time_s']:.0f}s, "
                f"Tout={row['outdoor_temp_C']:.2f}°C, "
                f"SAT={current_sat_c:.2f}°C, "
                f"nextSAT={next_sat_c:.2f}°C, "
                f"Tz_max={row['zone_temp_max_C']:.2f}°C, "
                f"Ptot={row['total_hvac_power_W']:.1f} W, "
                f"Pchi={row['chiller_power_W']:.1f} W, "
                f"Pfan={row['ahu_supply_fan_power_W']:.1f} W, "
                f"discomfort={row['temp_discomfort_K2']:.3f}"
            )

        current_sat_c = next_sat_c

        if i > 0 and i % 96 == 0:
            pd.DataFrame(rows).to_csv(
                OUT_DETAIL,
                index=False,
                encoding="utf-8-sig",
            )
            print(f"Intermediate data saved to {OUT_DETAIL}")

    df = pd.DataFrame(rows)
    summary = make_summary(df)

    df.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, encoding="utf-8-sig")

    print("\n====================================================")
    print("Rule-based SAT experiment finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print(summary)


if __name__ == "__main__":
    main()