import os
import time
import subprocess
import requests
import pandas as pd


# ============================================================
# Basic settings
# ============================================================
BASE_URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_hydronic"
COMPOSE_DIR = "/mnt/c/boptest/project1-boptest-master"

# Whether to clear Redis and restart BOPTEST before running
RESET_BOPTEST_BEFORE_RUN = True

# Simulation settings
STEP = 900                 # 15 min
WARMUP = 604800            # 7 days

# Start time: summer period, around August daytime
# 19008000 s is around early/mid August; +8h avoids midnight
START_TIME = 19008000 + 8 * 3600

# Test duration for each fixed CHW supply temperature
N_DAYS = 2
N_STEPS = N_DAYS * 24 * 4

# Fixed cooling production supply temperature setpoints, °C
SETPOINTS_C = [7.0, 10.0, 13.0]

# Comfort settings for evaluation
# These are used as analysis thresholds and for fixed zone cooling setpoint override.
T_UPPER_C = 26.0
T_LOWER_C = 20.0

# Override zone cooling setpoint to create a consistent summer cooling control target
OVERRIDE_ZONE_COOLING_SETPOINT = True
ZONE_COOLING_SETPOINT_C = 26.0

# Output files
OUT_DETAIL = "fixed_chw_supply_tests.csv"
OUT_SUMMARY = "fixed_chw_supply_summary.csv"


# ============================================================
# Utility functions
# ============================================================
def run_cmd(cmd, cwd=COMPOSE_DIR, timeout=180, check=True):
    print(f"\n>>> {cmd}")
    result = subprocess.run(
        cmd,
        shell=True,
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=timeout
    )

    if result.stdout:
        print(result.stdout)

    if result.stderr:
        print(result.stderr)

    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")

    return result


def wait_api_ready(timeout_s=90):
    print("Waiting for BOPTEST API...")
    t0 = time.time()

    while time.time() - t0 < timeout_s:
        try:
            r = requests.get(f"{BASE_URL}/testcases", timeout=5)
            if r.status_code == 200:
                print("BOPTEST API is ready.")
                return True
        except Exception:
            pass

        time.sleep(3)

    raise RuntimeError("BOPTEST API is not ready after waiting.")


def reset_boptest():
    """
    Clear Redis queue / old testids and restart core BOPTEST services.
    This is useful after repeated Ctrl+C or stalled select requests.
    """
    print("\n==============================")
    print("Resetting BOPTEST services")
    print("==============================")

    # Ensure services are up
    run_cmd("docker compose up -d --no-build redis minio web worker", timeout=180)

    # Clear Redis queue and old test state
    # -T is important when running docker compose exec inside a Python script
    run_cmd("docker compose exec -T redis redis-cli FLUSHALL", timeout=60)

    # Restart core services
    run_cmd("docker compose restart web worker redis", timeout=180)

    print("Waiting for services to restart...")
    time.sleep(15)

    run_cmd("docker compose ps", timeout=60)
    wait_api_ready(timeout_s=90)

    print("BOPTEST reset completed.")


def select_testcase(max_retries=2):
    """
    Select a fresh BOPTEST testcase and return testid.
    """
    for attempt in range(1, max_retries + 1):
        try:
            print(f"\nSelecting testcase, attempt {attempt}/{max_retries}...")
            r = requests.post(
                f"{BASE_URL}/testcases/{TESTCASE}/select",
                timeout=180
            )
            print("Select response:", r.text[:300])
            r.raise_for_status()

            data = r.json()
            testid = data["testid"]
            print("Selected testid:", testid)
            return testid

        except Exception as e:
            print(f"Select testcase failed: {e}")

            if attempt < max_retries:
                print("Reset BOPTEST and retry...")
                reset_boptest()
            else:
                raise


def put_json(url, data, timeout=120):
    r = requests.put(url, json=data, timeout=timeout)
    print("PUT response:", r.text[:250])
    r.raise_for_status()
    return r.json()


def post_json(url, data, timeout=120):
    r = requests.post(url, json=data, timeout=timeout)
    r.raise_for_status()
    return r.json()


def k_to_c(x):
    return x - 273.15


def c_to_k(x):
    return x + 273.15


def calc_eer(t_supply_k, t_ambient_k):
    """
    Chiller EER model used in the BOPTEST simple hydronic office case.

    Original form:
        EER = -68.5 + 0.4*T_supply,K - (4/30)*T_ambient,K
    """
    return -68.5 + 0.4 * t_supply_k - (4 / 30) * t_ambient_k


def calc_temp_discomfort(t_north_c, t_south_c):
    """
    Simple squared temperature discomfort penalty.
    This is for post-processing and reward-design reference.
    """
    discomfort = 0.0

    for t in [t_north_c, t_south_c]:
        discomfort += max(0.0, t - T_UPPER_C) ** 2
        discomfort += max(0.0, T_LOWER_C - t) ** 2

    return discomfort


def build_advance_payload(chw_supply_sp_c):
    """
    Build BOPTEST advance payload.
    """
    payload = {
        # Cooling production system supply temperature override
        "bms_oveTProCoo_activate": 1,
        "bms_oveTProCoo_u": c_to_k(chw_supply_sp_c),
    }

    if OVERRIDE_ZONE_COOLING_SETPOINT:
        payload.update({
            # North and South zone cooling setpoint override
            "bms_oveTZonSetMaxNz_activate": 1,
            "bms_oveTZonSetMaxNz_u": c_to_k(ZONE_COOLING_SETPOINT_C),

            "bms_oveTZonSetMaxSz_activate": 1,
            "bms_oveTZonSetMaxSz_u": c_to_k(ZONE_COOLING_SETPOINT_C),
        })

    return payload


# ============================================================
# Main experiment
# ============================================================
def run_fixed_chw_test():
    if RESET_BOPTEST_BEFORE_RUN:
        reset_boptest()
    else:
        wait_api_ready(timeout_s=30)

    all_rows = []

    for sp_c in SETPOINTS_C:
        print("\n====================================================")
        print(f"Running fixed CHW supply temperature: {sp_c:.1f} °C")
        print("====================================================")

        testid = select_testcase(max_retries=2)

        # Set control step
        put_json(
            f"{BASE_URL}/step/{testid}",
            {"step": STEP},
            timeout=60
        )

        # Initialize summer period
        put_json(
            f"{BASE_URL}/initialize/{testid}",
            {
                "start_time": START_TIME,
                "warmup_period": WARMUP
            },
            timeout=180
        )

        for i in range(N_STEPS):
            payload = build_advance_payload(sp_c)

            res = post_json(
                f"{BASE_URL}/advance/{testid}",
                payload,
                timeout=120
            )

            if res.get("status") != 200:
                raise RuntimeError(f"Advance failed: {res}")

            p = res["payload"]

            # Temperatures
            t_north_c = k_to_c(p["structure_reaTZonNz_y"])
            t_south_c = k_to_c(p["structure_reaTZonSz_y"])
            t_out_c = k_to_c(p["weaSta_reaWeaTDryBul_y"])
            t_chw_supply_c = k_to_c(p["heating_cooling_reaTSupProCoo_y"])
            t_chw_return_c = k_to_c(p["heating_cooling_reaTRetProCoo_y"])

            # Power terms
            p_pro_cool = p["heating_cooling_reaPProCoo_y"]
            p_pump_pro_cool = p["heating_cooling_reaPPumProCoo_y"]
            p_fcu_north = p["heating_cooling_reaPFcuNz_y"]
            p_fcu_south = p["heating_cooling_reaPFcuSz_y"]
            p_ahu_sup_north = p["ventilation_reaPAhuSupNz_y"]
            p_ahu_sup_south = p["ventilation_reaPAhuSupSz_y"]
            p_ahu_ret_north = p["ventilation_reaPAhuRetNz_y"]
            p_ahu_ret_south = p["ventilation_reaPAhuRetSz_y"]

            total_power_w = (
                p_pro_cool
                + p_pump_pro_cool
                + p_fcu_north
                + p_fcu_south
                + p_ahu_sup_north
                + p_ahu_sup_south
                + p_ahu_ret_north
                + p_ahu_ret_south
            )

            eer = calc_eer(
                p["heating_cooling_reaTSupProCoo_y"],
                p["weaSta_reaWeaTDryBul_y"]
            )

            discomfort = calc_temp_discomfort(t_north_c, t_south_c)

            row = {
                "case": f"CHW_{sp_c:.1f}C",
                "step": i,
                "time_s": p["time"],

                "chw_supply_setpoint_C": sp_c,
                "actual_chw_supply_C": t_chw_supply_c,
                "chw_return_C": t_chw_return_c,

                "zone_temp_north_C": t_north_c,
                "zone_temp_south_C": t_south_c,
                "zone_temp_max_C": max(t_north_c, t_south_c),

                "outdoor_temp_C": t_out_c,
                "outdoor_wetbulb_C": k_to_c(p["weaSta_reaWeaTWetBul_y"]),
                "relative_humidity": p["weaSta_reaWeaRelHum_y"],
                "solar_global_W_m2": p["weaSta_reaWeaHGloHor_y"],

                "cooling_production_power_W": p_pro_cool,
                "cooling_production_pump_power_W": p_pump_pro_cool,
                "fcu_power_north_W": p_fcu_north,
                "fcu_power_south_W": p_fcu_south,
                "ahu_supply_fan_power_north_W": p_ahu_sup_north,
                "ahu_supply_fan_power_south_W": p_ahu_sup_south,
                "ahu_return_fan_power_north_W": p_ahu_ret_north,
                "ahu_return_fan_power_south_W": p_ahu_ret_south,
                "total_cooling_related_power_W": total_power_w,

                "eer": eer,
                "temp_discomfort_K2": discomfort,
                "comfort_violation": int(discomfort > 0),
                "zone_cooling_setpoint_C": ZONE_COOLING_SETPOINT_C
                if OVERRIDE_ZONE_COOLING_SETPOINT else None,
            }

            all_rows.append(row)

            if i % 24 == 0:
                print(
                    f"step {i:03d}, "
                    f"time={p['time']:.0f}s, "
                    f"Tn={t_north_c:.2f}°C, "
                    f"Ts={t_south_c:.2f}°C, "
                    f"Tout={t_out_c:.2f}°C, "
                    f"Tchw={t_chw_supply_c:.2f}°C, "
                    f"Ptot={total_power_w:.1f} W, "
                    f"Pchiller={p_pro_cool:.1f} W, "
                    f"EER={eer:.2f}, "
                    f"discomfort={discomfort:.3f}"
                )

        # Save intermediate result after each setpoint
        df_tmp = pd.DataFrame(all_rows)
        df_tmp.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
        print(f"Intermediate data saved to {OUT_DETAIL}")

    df = pd.DataFrame(all_rows)

    # Energy conversion
    # W * seconds -> Wh / 3600, then kWh / 1000
    summary = df.groupby("case").agg(
        avg_zone_temp_north_C=("zone_temp_north_C", "mean"),
        avg_zone_temp_south_C=("zone_temp_south_C", "mean"),
        max_zone_temp_north_C=("zone_temp_north_C", "max"),
        max_zone_temp_south_C=("zone_temp_south_C", "max"),
        avg_chw_supply_C=("actual_chw_supply_C", "mean"),
        avg_chw_return_C=("chw_return_C", "mean"),
        avg_outdoor_temp_C=("outdoor_temp_C", "mean"),
        avg_eer=("eer", "mean"),
        min_eer=("eer", "min"),
        max_eer=("eer", "max"),
        avg_total_power_W=("total_cooling_related_power_W", "mean"),
        avg_chiller_power_W=("cooling_production_power_W", "mean"),
        max_total_power_W=("total_cooling_related_power_W", "max"),
        total_temp_discomfort_K2=("temp_discomfort_K2", "sum"),
        comfort_violation_hours=("comfort_violation", lambda x: x.sum() * STEP / 3600),
        total_energy_kWh=("total_cooling_related_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
        cooling_production_energy_kWh=("cooling_production_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
        cooling_pump_energy_kWh=("cooling_production_pump_power_W", lambda x: x.sum() * STEP / 3600 / 1000),
    )

    df.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, encoding="utf-8-sig")

    print("\n====================================================")
    print("Experiment finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print("====================================================")
    print(summary)


if __name__ == "__main__":
    run_fixed_chw_test()
    