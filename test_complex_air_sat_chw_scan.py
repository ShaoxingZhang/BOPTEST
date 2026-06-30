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

START_TIME = 16887600

STEP = 900
WARMUP = 604800

# 先用3天快速扫描；后续正式可以改成5天
N_DAYS = 3
N_STEPS = N_DAYS * 24 * 4

AHU_SAT_SETPOINTS_C = [12.0, 14.0, 16.0, 18.0]
CHW_SUPPLY_SETPOINTS_C = [6.0, 8.0, 10.0, 12.0]

RUN_DEFAULT_BASELINE = True

# complex_air 官方占用时段：
# 工作日 6:00-22:00，周六 6:00-18:00，周日非占用
OCC_COMFORT_LOWER_C = 20.0
OCC_COMFORT_UPPER_C = 26.0
UNOCC_COMFORT_LOWER_C = 18.0
UNOCC_COMFORT_UPPER_C = 30.0

FLOORS = ["floor1", "floor2", "floor3"]

AHU_SAT_KEYS = {
    "floor1": ("floor1_TSupAirSet_activate", "floor1_TSupAirSet_u"),
    "floor2": ("floor2_TSupAirSet_activate", "floor2_TSupAirSet_u"),
    "floor3": ("floor3_TSupAirSet_activate", "floor3_TSupAirSet_u"),
}

CHW_SET_ACTIVATE = "oveChiWatSys_TWSet_activate"
CHW_SET_U = "oveChiWatSys_TWSet_u"

OUT_DETAIL = "complex_air_sat_chw_scan_tests.csv"
OUT_SUMMARY = "complex_air_sat_chw_scan_summary.csv"
OUT_MEAS_META = "measurements_complex_air.json"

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

    # 先确认服务是否起来
    if not wait_api_ready(timeout_s=10):
        print("BOPTEST API not ready. Starting services in background...")
        run_cmd(
            "docker compose up -d --no-build redis minio web worker",
            timeout=240,
            check=False,
        )
        time.sleep(20)

    # 尝试清 Redis 队列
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

    # 如果 testcase 列表异常为空，可以重新 provision
    try:
        r = SESSION.get(f"{BASE_URL}/testcases", timeout=10)
        text = r.text
        if TESTCASE not in text:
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

    # Monday-Friday
    if 0 <= dow <= 4:
        return 6.0 <= hour < 22.0

    # Saturday
    if dow == 5:
        return 6.0 <= hour < 18.0

    # Sunday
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


# ============================================================
# BOPTEST API functions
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

    Path(OUT_MEAS_META).write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    payload = data.get("payload", data)
    return payload


# ============================================================
# Automatic measurement detection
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

    if len(keys) == 0:
        raise RuntimeError("No zone temperature measurement keys detected.")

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
    chiller_keys = []
    fan_keys = []
    pump_keys = []
    other_keys = []

    for k in power_keys:
        kl = k.lower()

        if "chi" in kl or "chiller" in kl:
            chiller_keys.append(k)
        elif "fan" in kl:
            fan_keys.append(k)
        elif "pum" in kl or "pump" in kl:
            pump_keys.append(k)
        else:
            other_keys.append(k)

    return chiller_keys, fan_keys, pump_keys, other_keys


def detect_chw_temp_keys(meas_meta, first_payload):
    keys = []

    for k, v in meas_meta.items():
        desc = str(v.get("Description", "")).lower()
        unit = str(v.get("Unit", "")).lower()
        kl = k.lower()

        if unit in ["k", "kelvin"] and (
            ("chilled" in desc and "water" in desc)
            or ("chw" in desc)
            or ("chiwat" in kl and "t" in kl)
            or ("chi" in kl and "sup" in kl)
            or ("tw" in kl and "chi" in kl)
        ):
            keys.append(k)

    keys = list(dict.fromkeys(keys))

    print("\nDetected possible chilled-water temperature keys:")
    for k in keys:
        print("  ", k)

    return keys


# ============================================================
# Control payloads
# ============================================================
def build_control_payload(ahu_sat_c=None, chw_supply_c=None):
    payload = {}

    if ahu_sat_c is None:
        for floor in FLOORS:
            act_key, _ = AHU_SAT_KEYS[floor]
            payload[act_key] = 0
    else:
        for floor in FLOORS:
            act_key, u_key = AHU_SAT_KEYS[floor]
            payload[act_key] = 1
            payload[u_key] = c_to_k(ahu_sat_c)

    if chw_supply_c is None:
        payload[CHW_SET_ACTIVATE] = 0
    else:
        payload[CHW_SET_ACTIVATE] = 1
        payload[CHW_SET_U] = c_to_k(chw_supply_c)

    return payload


# ============================================================
# Data extraction
# ============================================================
def extract_row(
    payload,
    case_name,
    step_index,
    ahu_sat_c,
    chw_supply_c,
    zone_temp_keys,
    power_keys,
    chiller_power_keys,
    fan_power_keys,
    pump_power_keys,
    chw_temp_keys,
):
    time_s = payload["time"]
    hour = get_hour_of_day(time_s)
    dow = get_day_of_week(time_s)
    occupied = is_occupied_complex_air(time_s)
    lower_c, upper_c = get_comfort_bounds(time_s)

    zone_temps_c = [k_to_c(payload[k]) for k in zone_temp_keys if k in payload]
    total_discomfort, zone_discomforts = calc_discomfort(zone_temps_c, lower_c, upper_c)

    total_power_w = sum(float(safe_get(payload, k, 0.0)) for k in power_keys)
    chiller_power_w = sum(float(safe_get(payload, k, 0.0)) for k in chiller_power_keys)
    fan_power_w = sum(float(safe_get(payload, k, 0.0)) for k in fan_power_keys)
    pump_power_w = sum(float(safe_get(payload, k, 0.0)) for k in pump_power_keys)

    energy_kwh = total_power_w * STEP / 3600 / 1000
    chiller_energy_kwh = chiller_power_w * STEP / 3600 / 1000
    fan_energy_kwh = fan_power_w * STEP / 3600 / 1000
    pump_energy_kwh = pump_power_w * STEP / 3600 / 1000

    chw_temps_c = [k_to_c(payload[k]) for k in chw_temp_keys if k in payload]
    mean_chw_temp_c = np.nan if len(chw_temps_c) == 0 else float(np.mean(chw_temps_c))

    row = {
        "case": case_name,
        "step": step_index,
        "time_s": time_s,
        "day_of_week": dow,
        "hour_of_day": hour,
        "occupied": int(occupied),

        "ahu_sat_setpoint_C": ahu_sat_c if ahu_sat_c is not None else np.nan,
        "chw_supply_setpoint_C": chw_supply_c if chw_supply_c is not None else np.nan,

        "num_zone_temps": len(zone_temps_c),
        "zone_temp_avg_C": float(np.mean(zone_temps_c)),
        "zone_temp_max_C": float(np.max(zone_temps_c)),
        "zone_temp_min_C": float(np.min(zone_temps_c)),

        "comfort_lower_C": lower_c,
        "comfort_upper_C": upper_c,
        "temp_discomfort_K2": total_discomfort,
        "comfort_violation": int(total_discomfort > 0),

        "total_hvac_power_W": total_power_w,
        "chiller_power_W_sum": chiller_power_w,
        "fan_power_W_sum": fan_power_w,
        "pump_power_W_sum": pump_power_w,

        "energy_kWh": energy_kwh,
        "chiller_energy_kWh": chiller_energy_kwh,
        "fan_energy_kWh": fan_energy_kwh,
        "pump_energy_kWh": pump_energy_kwh,

        "mean_detected_chw_temp_C": mean_chw_temp_c,
    }

    for idx, k in enumerate(zone_temp_keys):
        if k in payload:
            row[f"zone_{idx+1}_key"] = k
            row[f"zone_{idx+1}_temp_C"] = k_to_c(payload[k])
            row[f"zone_{idx+1}_discomfort"] = zone_discomforts[idx]
            row[f"zone_{idx+1}_violation"] = int(zone_discomforts[idx] > 0)

    return row


# ============================================================
# Case runner
# ============================================================
def run_case(
    testid,
    case_name,
    ahu_sat_c,
    chw_supply_c,
    zone_temp_keys,
    power_keys,
    chiller_power_keys,
    fan_power_keys,
    pump_power_keys,
    chw_temp_keys,
):
    print("\n====================================================")
    print(f"Running case: {case_name}")
    print("====================================================")

    payload = initialize_case(testid)
    rows = []

    control_payload = build_control_payload(
        ahu_sat_c=ahu_sat_c,
        chw_supply_c=chw_supply_c,
    )

    for i in range(N_STEPS):
        payload = advance(testid, control_payload)

        row = extract_row(
            payload=payload,
            case_name=case_name,
            step_index=i,
            ahu_sat_c=ahu_sat_c,
            chw_supply_c=chw_supply_c,
            zone_temp_keys=zone_temp_keys,
            power_keys=power_keys,
            chiller_power_keys=chiller_power_keys,
            fan_power_keys=fan_power_keys,
            pump_power_keys=pump_power_keys,
            chw_temp_keys=chw_temp_keys,
        )

        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"dow={row['day_of_week']}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"occ={row['occupied']}, "
                f"SAT={row['ahu_sat_setpoint_C']}, "
                f"CHW={row['chw_supply_setpoint_C']}, "
                f"Tz_max={row['zone_temp_max_C']:.2f}°C, "
                f"Ptot={row['total_hvac_power_W']:.1f} W"
            )

    return rows


# ============================================================
# Summary
# ============================================================
def make_summary(df):
    rows = []

    for case, g in df.groupby("case"):
        occ = g[g["occupied"] == 1]
        unocc = g[g["occupied"] == 0]

        row = {
            "case": case,

            "ahu_sat_setpoint_C": g["ahu_sat_setpoint_C"].mean(),
            "chw_supply_setpoint_C": g["chw_supply_setpoint_C"].mean(),

            "total_energy_kWh": g["energy_kWh"].sum(),
            "occupied_energy_kWh": occ["energy_kWh"].sum(),
            "unoccupied_energy_kWh": unocc["energy_kWh"].sum(),

            "total_chiller_energy_kWh": g["chiller_energy_kWh"].sum(),
            "total_fan_energy_kWh": g["fan_energy_kWh"].sum(),
            "total_pump_energy_kWh": g["pump_energy_kWh"].sum(),

            "total_discomfort": g["temp_discomfort_K2"].sum(),
            "occupied_discomfort": occ["temp_discomfort_K2"].sum(),
            "unoccupied_discomfort": unocc["temp_discomfort_K2"].sum(),

            "occupied_violation_hours": (occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600,
            "unoccupied_violation_hours": (unocc["temp_discomfort_K2"] > 0).sum() * STEP / 3600,

            "occupied_max_zone_temp_C": occ["zone_temp_max_C"].max(),
            "unoccupied_max_zone_temp_C": unocc["zone_temp_max_C"].max(),
            "all_day_max_zone_temp_C": g["zone_temp_max_C"].max(),

            "occupied_mean_zone_temp_C": occ["zone_temp_avg_C"].mean(),
            "unoccupied_mean_zone_temp_C": unocc["zone_temp_avg_C"].mean(),

            "mean_total_hvac_power_W": g["total_hvac_power_W"].mean(),
            "max_total_hvac_power_W": g["total_hvac_power_W"].max(),

            "mean_detected_chw_temp_C": g["mean_detected_chw_temp_C"].mean(),
        }

        rows.append(row)

    summary = pd.DataFrame(rows)
    summary = summary.sort_values("total_energy_kWh").reset_index(drop=True)

    return summary


# ============================================================
# Main
# ============================================================
def main():
    Path(".").mkdir(parents=True, exist_ok=True)

    if RESET_BOPTEST_BEFORE_SELECT:
        reset_boptest_services()

    if not wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready. Please start Docker/BOPTEST services first.")

    testid = select_testcase(max_retries=2)
    set_step(testid)

    print("\nQuerying measurements metadata...")
    meas_meta = get_measurements_metadata(testid)

    print("\nInitializing once for key detection...")
    first_payload = initialize_case(testid)

    zone_temp_keys = detect_zone_temperature_keys(meas_meta, first_payload)
    power_keys = detect_power_keys(meas_meta, first_payload)
    chiller_power_keys, fan_power_keys, pump_power_keys, other_power_keys = classify_power_keys(power_keys)
    chw_temp_keys = detect_chw_temp_keys(meas_meta, first_payload)

    print("\nPower key classification:")
    print("Chiller keys:", chiller_power_keys)
    print("Fan keys:", fan_power_keys)
    print("Pump keys:", pump_power_keys)
    print("Other power keys:", other_power_keys)

    all_rows = []

    if RUN_DEFAULT_BASELINE:
        all_rows.extend(
            run_case(
                testid=testid,
                case_name="default_control",
                ahu_sat_c=None,
                chw_supply_c=None,
                zone_temp_keys=zone_temp_keys,
                power_keys=power_keys,
                chiller_power_keys=chiller_power_keys,
                fan_power_keys=fan_power_keys,
                pump_power_keys=pump_power_keys,
                chw_temp_keys=chw_temp_keys,
            )
        )
        pd.DataFrame(all_rows).to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

    for sat_c in AHU_SAT_SETPOINTS_C:
        for chw_c in CHW_SUPPLY_SETPOINTS_C:
            case_name = f"SAT_{sat_c:.1f}C_CHW_{chw_c:.1f}C"

            all_rows.extend(
                run_case(
                    testid=testid,
                    case_name=case_name,
                    ahu_sat_c=sat_c,
                    chw_supply_c=chw_c,
                    zone_temp_keys=zone_temp_keys,
                    power_keys=power_keys,
                    chiller_power_keys=chiller_power_keys,
                    fan_power_keys=fan_power_keys,
                    pump_power_keys=pump_power_keys,
                    chw_temp_keys=chw_temp_keys,
                )
            )

            pd.DataFrame(all_rows).to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

    df = pd.DataFrame(all_rows)
    summary = make_summary(df)

    df.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("Complex air fixed AHU SAT + CHW scan finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print(OUT_MEAS_META)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 260)
    print(summary)


if __name__ == "__main__":
    main()