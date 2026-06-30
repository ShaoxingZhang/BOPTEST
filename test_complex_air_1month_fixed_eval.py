import numpy as np
import pandas as pd
from pathlib import Path

import train_complex_air_ppo_sat_chw as base


# ============================================================
# 1-month fixed setpoint evaluation
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent

N_DAYS = 30
N_STEPS = N_DAYS * 24 * 4
STEP = base.STEP

# 是否做完整扩展网格扫描
# False：只跑代表性组合，速度较快
# True：跑完整组合，时间较长
RUN_FULL_GRID = False

# 代表性组合：
# 1）6-5 最优固定组合
# 2）6-1 原始最优
# 3）偏低温保守
# 4）偏高温放松
# 5）CHW 极高
# 6）SAT 极高风险组合
SELECTED_FIXED_CASES = [
    (18.0, 14.0),
    (18.0, 12.0),
    (16.0, 14.0),
    (20.0, 15.0),
    (18.0, 15.0),
    (22.0, 14.0),
]

# 完整扫描组合，可后续打开 RUN_FULL_GRID
FULL_AHU_SAT_SETPOINTS_C = [16.0, 18.0, 20.0, 22.0, 24.0]
FULL_CHW_SUPPLY_SETPOINTS_C = [10.0, 12.0, 14.0, 15.0]

# 是否额外跑默认控制
RUN_DEFAULT_CONTROL = True

OUT_DETAIL = SCRIPT_DIR / "complex_air_1month_fixed_eval_tests.csv"
OUT_SUMMARY = SCRIPT_DIR / "complex_air_1month_fixed_eval_summary.csv"
OUT_DAILY = SCRIPT_DIR / "complex_air_1month_fixed_eval_daily.csv"
OUT_RANKING = SCRIPT_DIR / "complex_air_1month_fixed_eval_ranking.csv"


# ============================================================
# Control payload
# ============================================================
def build_control_payload(ahu_sat_c=None, chw_supply_c=None):
    payload = {}

    if ahu_sat_c is None:
        for floor in base.FLOORS:
            act_key, _ = base.AHU_SAT_KEYS[floor]
            payload[act_key] = 0
    else:
        for floor in base.FLOORS:
            act_key, u_key = base.AHU_SAT_KEYS[floor]
            payload[act_key] = 1
            payload[u_key] = base.c_to_k(ahu_sat_c)

    if chw_supply_c is None:
        payload[base.CHW_SET_ACTIVATE] = 0
    else:
        payload[base.CHW_SET_ACTIVATE] = 1
        payload[base.CHW_SET_U] = base.c_to_k(chw_supply_c)

    return payload


# ============================================================
# Row extraction
# ============================================================
def extract_row(
    payload,
    case_name,
    step_index,
    ahu_sat_c,
    chw_supply_c,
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
    hour = base.get_hour_of_day(time_s)
    dow = base.get_day_of_week(time_s)
    occupied = base.is_occupied_complex_air(time_s)
    lower_c, upper_c = base.get_comfort_bounds(time_s)

    elapsed_day = step_index // 96 + 1
    elapsed_hour = step_index * STEP / 3600

    zone_temps_c = [base.k_to_c(payload[k]) for k in zone_temp_keys if k in payload]

    hot_discomfort = sum(max(0.0, t - upper_c) ** 2 for t in zone_temps_c)
    cold_discomfort = sum(max(0.0, lower_c - t) ** 2 for t in zone_temps_c)
    total_discomfort = hot_discomfort + cold_discomfort

    total_power_w = sum(float(base.safe_get(payload, k, 0.0)) for k in power_keys)
    cold_source_power_w = sum(float(base.safe_get(payload, k, 0.0)) for k in cold_source_power_keys)
    fan_power_w = sum(float(base.safe_get(payload, k, 0.0)) for k in fan_power_keys)
    pump_power_w = sum(float(base.safe_get(payload, k, 0.0)) for k in pump_power_keys)

    energy_kwh = total_power_w * STEP / 3600 / 1000
    cold_source_energy_kwh = cold_source_power_w * STEP / 3600 / 1000
    fan_energy_kwh = fan_power_w * STEP / 3600 / 1000
    pump_energy_kwh = pump_power_w * STEP / 3600 / 1000

    price_features = base.get_price_features(time_s, price_times, price_values)
    electricity_price = price_features["electricity_price"]
    electricity_cost = energy_kwh * electricity_price

    chw_sup_temps_c = [base.k_to_c(payload[k]) for k in chw_supply_temp_keys if k in payload]
    chw_ret_temps_c = [base.k_to_c(payload[k]) for k in chw_return_temp_keys if k in payload]

    row = {
        "case": case_name,
        "step": step_index,
        "elapsed_day": elapsed_day,
        "elapsed_hour": elapsed_hour,
        "time_s": time_s,
        "day_of_week": dow,
        "hour_of_day": hour,
        "occupied": int(occupied),

        "ahu_sat_setpoint_C": ahu_sat_c if ahu_sat_c is not None else np.nan,
        "chw_supply_setpoint_C": chw_supply_c if chw_supply_c is not None else np.nan,

        "zone_temp_avg_C": float(np.mean(zone_temps_c)),
        "zone_temp_max_C": float(np.max(zone_temps_c)),
        "zone_temp_min_C": float(np.min(zone_temps_c)),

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

        "energy_kWh": energy_kwh,
        "cold_source_energy_kWh": cold_source_energy_kwh,
        "fan_energy_kWh": fan_energy_kwh,
        "pump_energy_kWh": pump_energy_kwh,

        "electricity_price": electricity_price,
        "electricity_cost": electricity_cost,
        "high_price_flag": price_features["high_price_flag"],
        "high_price_threshold": price_features["high_price_threshold"],
        "time_to_next_high_price_h": price_features["time_to_next_high_price_h"],

        "measured_chw_supply_temp_C": np.nan if len(chw_sup_temps_c) == 0 else float(np.mean(chw_sup_temps_c)),
        "measured_chw_return_temp_C": np.nan if len(chw_ret_temps_c) == 0 else float(np.mean(chw_ret_temps_c)),

        "use_boptest_price": int(use_boptest_price),
        "price_point_name": price_point_name,
    }

    for idx, t in enumerate(zone_temps_c):
        d_hot = max(0.0, t - upper_c) ** 2
        d_cold = max(0.0, lower_c - t) ** 2

        row[f"zone_{idx+1}_temp_C"] = t
        row[f"zone_{idx+1}_discomfort"] = d_hot + d_cold
        row[f"zone_{idx+1}_violation"] = int((d_hot + d_cold) > 0)

    return row


# ============================================================
# Run one fixed case
# ============================================================
def run_fixed_case(
    testid,
    case_name,
    ahu_sat_c,
    chw_supply_c,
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
    print("\n====================================================")
    print(f"Running 1-month case: {case_name}")
    print("====================================================")

    payload = base.initialize_case(testid)
    control_payload = build_control_payload(ahu_sat_c, chw_supply_c)

    rows = []

    for i in range(N_STEPS):
        payload = base.advance_case(testid, control_payload)

        row = extract_row(
            payload=payload,
            case_name=case_name,
            step_index=i,
            ahu_sat_c=ahu_sat_c,
            chw_supply_c=chw_supply_c,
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

        if i % 96 == 0:
            print(
                f"day {row['elapsed_day']:02d}, "
                f"dow={row['day_of_week']}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"occ={row['occupied']}, "
                f"price={row['electricity_price']:.4f}, "
                f"SAT={row['ahu_sat_setpoint_C']}, "
                f"CHW={row['chw_supply_setpoint_C']}, "
                f"Tz_max={row['zone_temp_max_C']:.2f}°C, "
                f"Tz_min={row['zone_temp_min_C']:.2f}°C, "
                f"Ptot={row['total_hvac_power_W']:.1f} W"
            )

        # 每 5 天保存一次，防止中断丢数据
        if i > 0 and i % (96 * 5) == 0:
            tmp_df = pd.DataFrame(rows)
            tmp_df.to_csv(SCRIPT_DIR / f"tmp_{case_name}_1month.csv", index=False, encoding="utf-8-sig")

    return rows


# ============================================================
# Summary
# ============================================================
def make_summary(df):
    rows = []

    for case, g in df.groupby("case"):
        occ = g[g["occupied"] == 1]
        unocc = g[g["occupied"] == 0]
        high = g[g["high_price_flag"] == 1]
        non_high = g[g["high_price_flag"] == 0]

        occupied_discomfort = occ["temp_discomfort_K2"].sum()
        occupied_hot_discomfort = occ["hot_discomfort_K2"].sum()
        occupied_cold_discomfort = occ["cold_discomfort_K2"].sum()
        occupied_violation_hours = (occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600

        total_energy = g["energy_kWh"].sum()
        total_cost = g["electricity_cost"].sum()

        row = {
            "case": case,

            "ahu_sat_setpoint_C": g["ahu_sat_setpoint_C"].mean(),
            "chw_supply_setpoint_C": g["chw_supply_setpoint_C"].mean(),

            "total_energy_kWh": total_energy,
            "occupied_energy_kWh": occ["energy_kWh"].sum(),
            "unoccupied_energy_kWh": unocc["energy_kWh"].sum(),

            "high_price_energy_kWh": high["energy_kWh"].sum(),
            "non_high_price_energy_kWh": non_high["energy_kWh"].sum(),

            "total_electricity_cost": total_cost,
            "occupied_electricity_cost": occ["electricity_cost"].sum(),
            "unoccupied_electricity_cost": unocc["electricity_cost"].sum(),

            "high_price_electricity_cost": high["electricity_cost"].sum(),
            "non_high_price_electricity_cost": non_high["electricity_cost"].sum(),

            "avg_effective_price": total_cost / total_energy if total_energy > 0 else np.nan,

            "total_cold_source_energy_kWh": g["cold_source_energy_kWh"].sum(),
            "total_fan_energy_kWh": g["fan_energy_kWh"].sum(),
            "total_pump_energy_kWh": g["pump_energy_kWh"].sum(),

            "total_discomfort": g["temp_discomfort_K2"].sum(),
            "occupied_discomfort": occupied_discomfort,
            "occupied_hot_discomfort": occupied_hot_discomfort,
            "occupied_cold_discomfort": occupied_cold_discomfort,
            "unoccupied_discomfort": unocc["temp_discomfort_K2"].sum(),

            "occupied_violation_hours": occupied_violation_hours,
            "unoccupied_violation_hours": (unocc["temp_discomfort_K2"] > 0).sum() * STEP / 3600,

            "occupied_max_zone_temp_C": occ["zone_temp_max_C"].max(),
            "occupied_min_zone_temp_C": occ["zone_temp_min_C"].min(),
            "all_day_max_zone_temp_C": g["zone_temp_max_C"].max(),
            "all_day_min_zone_temp_C": g["zone_temp_min_C"].min(),

            "occupied_mean_zone_temp_C": occ["zone_temp_avg_C"].mean(),
            "unoccupied_mean_zone_temp_C": unocc["zone_temp_avg_C"].mean(),

            "mean_total_hvac_power_W": g["total_hvac_power_W"].mean(),
            "max_total_hvac_power_W": g["total_hvac_power_W"].max(),
            "max_high_price_power_W": high["total_hvac_power_W"].max() if len(high) else np.nan,

            "high_price_energy_ratio": high["energy_kWh"].sum() / total_energy if total_energy > 0 else np.nan,
            "high_price_cost_ratio": high["electricity_cost"].sum() / total_cost if total_cost > 0 else np.nan,

            "mean_measured_chw_supply_temp_C": g["measured_chw_supply_temp_C"].mean(),
            "mean_measured_chw_return_temp_C": g["measured_chw_return_temp_C"].mean(),

            "use_boptest_price": g["use_boptest_price"].max(),
            "price_point_name": g["price_point_name"].iloc[0],
        }

        rows.append(row)

    summary = pd.DataFrame(rows)

    summary["rank_by_energy"] = summary["total_energy_kWh"].rank(method="min")
    summary["rank_by_cost"] = summary["total_electricity_cost"].rank(method="min")
    summary["rank_by_occupied_discomfort"] = summary["occupied_discomfort"].rank(method="min")

    return summary.sort_values("total_electricity_cost").reset_index(drop=True)


def make_daily_summary(df):
    rows = []

    for (case, day), g in df.groupby(["case", "elapsed_day"]):
        occ = g[g["occupied"] == 1]
        high = g[g["high_price_flag"] == 1]

        rows.append({
            "case": case,
            "elapsed_day": day,

            "total_energy_kWh": g["energy_kWh"].sum(),
            "total_electricity_cost": g["electricity_cost"].sum(),

            "high_price_energy_kWh": high["energy_kWh"].sum(),
            "high_price_electricity_cost": high["electricity_cost"].sum(),

            "occupied_discomfort": occ["temp_discomfort_K2"].sum(),
            "occupied_hot_discomfort": occ["hot_discomfort_K2"].sum(),
            "occupied_cold_discomfort": occ["cold_discomfort_K2"].sum(),
            "occupied_violation_hours": (occ["temp_discomfort_K2"] > 0).sum() * STEP / 3600,

            "occupied_max_zone_temp_C": occ["zone_temp_max_C"].max(),
            "occupied_min_zone_temp_C": occ["zone_temp_min_C"].min(),

            "mean_zone_temp_C": g["zone_temp_avg_C"].mean(),
            "max_total_hvac_power_W": g["total_hvac_power_W"].max(),
            "mean_electricity_price": g["electricity_price"].mean(),
        })

    return pd.DataFrame(rows)


def make_ranking(summary):
    cols = [
        "case",
        "ahu_sat_setpoint_C",
        "chw_supply_setpoint_C",
        "total_energy_kWh",
        "total_electricity_cost",
        "avg_effective_price",
        "high_price_energy_kWh",
        "high_price_electricity_cost",
        "high_price_energy_ratio",
        "total_cold_source_energy_kWh",
        "total_fan_energy_kWh",
        "occupied_discomfort",
        "occupied_hot_discomfort",
        "occupied_cold_discomfort",
        "occupied_violation_hours",
        "occupied_max_zone_temp_C",
        "occupied_min_zone_temp_C",
        "max_total_hvac_power_W",
        "rank_by_energy",
        "rank_by_cost",
        "rank_by_occupied_discomfort",
    ]

    return summary[cols].copy()


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("方案A：1-month fixed setpoint evaluation")
    print("====================================================")

    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    testid = base.select_testcase(max_retries=2)
    base.set_step(testid)
    base.set_scenario(testid)

    print("\nQuerying measurements metadata...")
    meas_meta = base.get_measurements_metadata(testid)

    print("\nInitializing once for key detection and price forecast...")
    first_payload = base.initialize_case(testid)

    zone_temp_keys = base.detect_zone_temperature_keys(meas_meta, first_payload)
    power_keys = base.detect_power_keys(meas_meta, first_payload)

    cold_source_power_keys, fan_power_keys, pump_power_keys, other_power_keys = base.classify_power_keys(power_keys)
    chw_supply_temp_keys, chw_return_temp_keys = base.detect_chw_temp_keys(meas_meta)

    print("\nPower key classification:")
    print("Cold source keys:", cold_source_power_keys)
    print("Fan keys:", fan_power_keys)
    print("Pump keys:", pump_power_keys)
    print("Other power keys:", other_power_keys)
    print("CHW supply temp keys:", chw_supply_temp_keys)
    print("CHW return temp keys:", chw_return_temp_keys)

    price_times, price_values, use_boptest_price, price_point_name = base.prepare_price_series(
        testid=testid,
        start_time_s=first_payload["time"],
    )

    if RUN_FULL_GRID:
        fixed_cases = [
            (sat, chw)
            for sat in FULL_AHU_SAT_SETPOINTS_C
            for chw in FULL_CHW_SUPPLY_SETPOINTS_C
        ]
    else:
        fixed_cases = SELECTED_FIXED_CASES

    all_rows = []

    if RUN_DEFAULT_CONTROL:
        all_rows.extend(
            run_fixed_case(
                testid=testid,
                case_name="default_control",
                ahu_sat_c=None,
                chw_supply_c=None,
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
        )
        pd.DataFrame(all_rows).to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

    for sat_c, chw_c in fixed_cases:
        case_name = f"SAT_{sat_c:.1f}C_CHW_{chw_c:.1f}C"

        rows = run_fixed_case(
            testid=testid,
            case_name=case_name,
            ahu_sat_c=sat_c,
            chw_supply_c=chw_c,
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

        all_rows.extend(rows)

        # 每跑完一个工况保存一次
        pd.DataFrame(all_rows).to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

    df = pd.DataFrame(all_rows)

    summary = make_summary(df)
    daily = make_daily_summary(df)
    ranking = make_ranking(summary)

    df.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    daily.to_csv(OUT_DAILY, index=False, encoding="utf-8-sig")
    ranking.to_csv(OUT_RANKING, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("1-month fixed evaluation finished.")
    print("Saved files:")
    print(OUT_DETAIL)
    print(OUT_SUMMARY)
    print(OUT_DAILY)
    print(OUT_RANKING)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 280)

    print("\nRanking by total electricity cost:")
    print(ranking.sort_values("total_electricity_cost").head(20))

    print("\nDaily summary saved. You can use it to check hot/cool days and stability.")


if __name__ == "__main__":
    main()