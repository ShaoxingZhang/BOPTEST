import time
import subprocess
from pathlib import Path

import requests
import pandas as pd


# ============================================================
# User settings
# ============================================================
BASE_URL = "http://127.0.0.1:8000"
TESTCASE = "multizone_office_simple_hydronic"
COMPOSE_DIR = "/mnt/c/boptest/project1-boptest-master"

# Run both rounds directly
RUN_CONFIGS = [
    {
        "tag": "hot_26C",
        "zone_cooling_setpoint_C": 26.0,
        "comfort_upper_C": 26.0,
        "comfort_lower_C": 20.0,
    },
    {
        "tag": "hot_25C",
        "zone_cooling_setpoint_C": 25.0,
        "comfort_upper_C": 25.0,
        "comfort_lower_C": 20.0,
    },
]

# Simulation settings
STEP = 900                  # 15 min
WARMUP = 604800             # 7 days
START_TIME = 22000000 + 8 * 3600
N_DAYS = 2
N_STEPS = N_DAYS * 24 * 4

# Fixed cooling production supply temperature setpoints
SETPOINTS_C = [7.0, 10.0, 13.0]

# Reset BOPTEST before the whole run
RESET_BOPTEST_BEFORE_RUN = True

# HTTP session: ignore system proxy for localhost
SESSION = requests.Session()
SESSION.trust_env = False


# ============================================================
# Basic functions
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
    """
    Clear old test IDs / queued jobs and restart core services.

    This version does NOT call:
        docker compose up -d --no-build redis minio web worker
    unless the API is not reachable.

    This avoids unnecessary hangs when the containers are already running.
    """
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
                timeout=240,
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


def k_to_c(x):
    return x - 273.15


def c_to_k(x):
    return x + 273.15


def calc_eer(t_supply_k, t_ambient_k):
    """
    EER model in BOPTEST multizone_office_simple_hydronic:
        EER = -68.5 + 0.4*T_supply,K - (4/30)*T_ambient,K
    """
    return -68.5 + 0.4 * t_supply_k - (4 / 30) * t_ambient_k


def calc_temp_discomfort(t_north_c, t_south_c, upper_c, lower_c):
    discomfort = 0.0

    for t in [t_north_c, t_south_c]:
        discomfort += max(0.0, t - upper_c) ** 2
        discomfort += max(0.0, lower_c - t) ** 2

    return discomfort


def build_advance_payload(chw_supply_sp_c, zone_cooling_setpoint_c):
    return {
        # Cooling production system supply temperature setpoint
        "bms_oveTProCoo_activate": 1,
        "bms_oveTProCoo_u": c_to_k(chw_supply_sp_c),

        # North zone cooling setpoint
        "bms_oveTZonSetMaxNz_activate": 1,
        "bms_oveTZonSetMaxNz_u": c_to_k(zone_cooling_setpoint_c),

        # South zone cooling setpoint
        "bms_oveTZonSetMaxSz_activate": 1,
        "bms_oveTZonSetMaxSz_u": c_to_k(zone_cooling_setpoint_c),
    }


# ============================================================
# Experiment functions
# ============================================================
def initialize_case(testid, start_time):
    put_json(
        f"{BASE_URL}/initialize/{testid}",
        {
            "start_time": start_time,
            "warmup_period": WARMUP,
        },
        timeout=300,
    )


def set_step(testid):
    put_json(
        f"{BASE_URL}/step/{testid}",
        {"step": STEP},
        timeout=60,
    )


def run_one_config(testid, config):
    tag = config["tag"]
    zone_sp_c = config["zone_cooling_setpoint_C"]
    upper_c = config["comfort_upper_C"]
    lower_c = config["comfort_lower_C"]

    out_detail = f"fixed_chw_{tag}_tests.csv"
    out_summary = f"fixed_chw_{tag}_summary.csv"

    all_rows = []

    print("\n####################################################")
    print(f"Running config: {tag}")
    print(f"Zone cooling setpoint: {zone_sp_c:.1f} °C")
    print(f"Comfort upper bound: {upper_c:.1f} °C")
    print("####################################################")

    for sp_c in SETPOINTS_C:
        print("\n====================================================")
        print(f"Running fixed CHW supply temperature: {sp_c:.1f} °C")
        print("====================================================")

        # Reinitialize the SAME testid for each fixed CHW setpoint.
        # This avoids repeated select requests and keeps the initial condition identical.
        initialize_case(testid, START_TIME)

        for i in range(N_STEPS):
            payload = build_advance_payload(
                chw_supply_sp_c=sp_c,
                zone_cooling_setpoint_c=zone_sp_c,
            )

            res = post_json(
                f"{BASE_URL}/advance/{testid}",
                payload,
                timeout=180,
            )

            if res.get("status") != 200:
                raise RuntimeError(f"Advance failed: {res}")

            p = res["payload"]

            t_north_c = k_to_c(p["structure_reaTZonNz_y"])
            t_south_c = k_to_c(p["structure_reaTZonSz_y"])
            t_out_c = k_to_c(p["weaSta_reaWeaTDryBul_y"])
            t_wetbulb_c = k_to_c(p["weaSta_reaWeaTWetBul_y"])
            t_chw_supply_c = k_to_c(p["heating_cooling_reaTSupProCoo_y"])
            t_chw_return_c = k_to_c(p["heating_cooling_reaTRetProCoo_y"])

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
                p["weaSta_reaWeaTDryBul_y"],
            )

            discomfort = calc_temp_discomfort(
                t_north_c=t_north_c,
                t_south_c=t_south_c,
                upper_c=upper_c,
                lower_c=lower_c,
            )

            row = {
                "tag": tag,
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
                "outdoor_wetbulb_C": t_wetbulb_c,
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

                "zone_cooling_setpoint_C": zone_sp_c,
                "comfort_upper_C": upper_c,
                "comfort_lower_C": lower_c,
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

        pd.DataFrame(all_rows).to_csv(
            out_detail,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"Intermediate data saved to {out_detail}")

    df = pd.DataFrame(all_rows)

    summary = df.groupby("case").agg(
        avg_zone_temp_north_C=("zone_temp_north_C", "mean"),
        avg_zone_temp_south_C=("zone_temp_south_C", "mean"),
        max_zone_temp_north_C=("zone_temp_north_C", "max"),
        max_zone_temp_south_C=("zone_temp_south_C", "max"),

        avg_chw_supply_C=("actual_chw_supply_C", "mean"),
        avg_chw_return_C=("chw_return_C", "mean"),

        avg_outdoor_temp_C=("outdoor_temp_C", "mean"),
        max_outdoor_temp_C=("outdoor_temp_C", "max"),
        min_outdoor_temp_C=("outdoor_temp_C", "min"),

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

    df.to_csv(out_detail, index=False, encoding="utf-8-sig")
    summary.to_csv(out_summary, encoding="utf-8-sig")

    print("\n====================================================")
    print(f"Config finished: {tag}")
    print("Saved files:")
    print(out_detail)
    print(out_summary)
    print("====================================================")
    print(summary)

    return df, summary


def main():
    Path(".").mkdir(parents=True, exist_ok=True)

    if RESET_BOPTEST_BEFORE_RUN:
        reset_boptest()
    else:
        if not wait_api_ready(timeout_s=30):
            raise RuntimeError("BOPTEST API is not ready.")

    testid = select_testcase(max_retries=2)
    set_step(testid)

    all_summaries = []

    for config in RUN_CONFIGS:
        _, summary = run_one_config(testid, config)
        summary_copy = summary.copy()
        summary_copy.insert(0, "tag", config["tag"])
        all_summaries.append(summary_copy)

    combined_summary = pd.concat(all_summaries)
    combined_summary.to_csv(
        "fixed_chw_combined_summary.csv",
        encoding="utf-8-sig",
    )

    print("\n####################################################")
    print("All experiments finished.")
    print("Combined summary saved to fixed_chw_combined_summary.csv")
    print("####################################################")
    print(combined_summary)


if __name__ == "__main__":
    main()