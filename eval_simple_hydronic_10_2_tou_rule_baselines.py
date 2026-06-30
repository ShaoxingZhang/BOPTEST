from pathlib import Path
import time
import numpy as np
import pandas as pd

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 10-2: TOU-aware rule-based baselines
#
# No training.
#
# Strategies:
#   1) official_default_baseline
#        No override. Let BOPTEST internal baseline controller run.
#
#   2) TOU_rule_precooling
#        Rule-based pre-cooling according to strong TOU tariff.
#
#   3) TOU_rule_P_feedback
#        TOU rule + proportional temperature feedback.
#
# Purpose:
#   Provide a non-learning TOU-aware baseline for comparison with PPO/SAC.
#
# Case:
#   multizone_office_simple_hydronic
#
# Period:
#   Jun 1 - Aug 31, 92 days
#
# Strong TOU price:
#   Super Peak: 14:00-19:00, 0.12727 $/kWh
#   Peak:       06:00-14:00 and 19:00-22:00, 0.02868 $/kWh
#   Off Peak:   22:00-06:00, 0.01584 $/kWh
#
# Comfort evaluation:
#   occupied:   20-26 C
#   unoccupied: 18-30 C
#
# Important:
#   This is not a lower-level PI replacement.
#   It is an outer supervisory rule/P feedback controller.
# ============================================================


SCRIPT_DIR = Path("/home/asus/rl_project")

OUT_DIR = SCRIPT_DIR / "eval_10_2_tou_rule_baselines"
DETAIL_DIR = OUT_DIR / "details"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DETAIL_DIR.mkdir(parents=True, exist_ok=True)

OUT_SUMMARY = OUT_DIR / "simple_hydronic_10_2_tou_rule_baseline_summary.csv"
OUT_PIVOT = OUT_DIR / "simple_hydronic_10_2_tou_rule_baseline_pivot.csv"


# ============================================================
# Evaluation window
# ============================================================
WINDOW_NAME = "JJA_Jun01_Aug31_92d"

START_TIME_S = 151 * 86400
N_DAYS = 92
WARMUP_PERIOD_S = 0

BOPTEST_STEP = 900

# Rule decision interval.
# Use 1 hour, same as RL action interval in 9-3.
RULE_ACTION_REPEAT = 4


# ============================================================
# BOPTEST reset
# ============================================================
RESET_BEFORE_EACH_RUN = True


# ============================================================
# Strategies
# ============================================================
STRATEGIES = [
    {
        "strategy": "official_default_baseline",
        "policy_type": "baseline",
        "description": "Official BOPTEST internal baseline controller, no override.",
    },
    {
        "strategy": "TOU_rule_precooling",
        "policy_type": "rule",
        "description": "TOU-aware pre-cooling rule baseline.",
    },
    {
        "strategy": "TOU_rule_P_feedback",
        "policy_type": "rule_feedback",
        "description": "TOU-aware pre-cooling rule with proportional temperature feedback.",
    },
]


# ============================================================
# Configure core globals to match 9-3 setting
# ============================================================
def configure_core_window():
    core.START_TIME_S = START_TIME_S
    core.END_TIME_S = START_TIME_S + N_DAYS * 86400
    core.WARMUP_PERIOD_S = WARMUP_PERIOD_S

    core.BOPTEST_STEP = BOPTEST_STEP
    core.N_DAYS = N_DAYS
    core.N_BOPTEST_STEPS = N_DAYS * 24 * 4
    core.N_RL_STEPS_PER_EPISODE = core.N_BOPTEST_STEPS // core.ACTION_REPEAT

    # Not used for rule evaluation, but kept consistent.
    core.COMFORT_WEIGHT = 10.0


# ============================================================
# Helpers
# ============================================================
def reset_boptest_if_possible(stage_name):
    print(f"\n[INFO] Reset BOPTEST before {stage_name}")

    try:
        if core.base is not None and hasattr(core.base, "reset_boptest_services"):
            core.base.reset_boptest_services()
            time.sleep(10)
    except Exception as e:
        print("[WARN] reset_boptest_services failed:", e)

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready after reset.")


def clip(x, low, high):
    return float(np.clip(float(x), float(low), float(high)))


def get_current_temperatures(payload):
    tn = core.k_to_c(core.safe_get(payload, core.ZONE_NZ_KEY, np.nan))
    ts = core.k_to_c(core.safe_get(payload, core.ZONE_SZ_KEY, np.nan))
    tout = core.k_to_c(core.safe_get(payload, "weaSta_reaWeaTDryBul_y", np.nan))

    zone_avg = float(np.nanmean([tn, ts]))
    zone_max = float(np.nanmax([tn, ts]))
    zone_min = float(np.nanmin([tn, ts]))

    return {
        "tn_c": tn,
        "ts_c": ts,
        "tout_c": tout,
        "zone_avg_c": zone_avg,
        "zone_max_c": zone_max,
        "zone_min_c": zone_min,
    }


def time_to_next_super_peak_h(time_s, max_search_h=48):
    """
    Search forward to next super-peak step.
    """
    n = int(max_search_h * 4)
    for i in range(1, n + 1):
        t = time_s + i * BOPTEST_STEP
        period, _ = core.get_tou_price_from_time(t)
        if period == "super_peak":
            return i * BOPTEST_STEP / 3600.0
    return float(max_search_h)


def time_to_end_of_current_period_h(time_s):
    """
    Approximate time to next TOU period boundary.
    """
    hour = core.get_hour_of_day(time_s)

    boundaries = [6.0, 14.0, 19.0, 22.0, 30.0]
    h = hour

    if h < 6.0:
        end = 6.0
    elif h < 14.0:
        end = 14.0
    elif h < 19.0:
        end = 19.0
    elif h < 22.0:
        end = 22.0
    else:
        end = 30.0

    return end - h


# ============================================================
# Control payload builder
# ============================================================
def build_payload_from_supervisory_action(
    mechanical_cooling_on,
    fan_ratio,
    tzmax_c,
    tprocoo_c,
    bypass=None,
    tsup_ahu_c=None,
):
    """
    Map high-level rule action to the same BMS inputs used by RL 9-3.

    mechanical_cooling_on:
        0/1 command for cooling production/distribution pumps/valves.

    fan_ratio:
        0-1 AHU supply/return fan preference.

    tzmax_c:
        zone maximum cooling setpoint for north/south zones.

    tprocoo_c:
        cooling production and distribution supply setpoints.

    bypass:
        if None, use fan_ratio when mechanical cooling is off, else 0.

    tsup_ahu_c:
        optional AHU air supply temperature setpoint.
    """
    payload = {}

    mech = 1.0 if mechanical_cooling_on >= 0.5 else 0.0
    fan = clip(fan_ratio, 0.0, 1.0)
    tzmax = clip(tzmax_c, 24.0, 30.0)
    tcoo = clip(tprocoo_c, 8.0, 20.0)

    if bypass is None:
        bypass_value = fan if mech < 0.5 else 0.0
    else:
        bypass_value = clip(bypass, 0.0, 1.0)

    if tsup_ahu_c is None:
        tsup_ahu_c = 16.0 if mech >= 0.5 else 25.0

    # Zone cooling upper setpoints
    core.add_temp_override(payload, core.TZMAX_NZ, tzmax)
    core.add_temp_override(payload, core.TZMAX_SZ, tzmax)

    # Relax heating lower setpoint in summer
    core.add_temp_override(payload, core.TZMIN_NZ, 15.0)
    core.add_temp_override(payload, core.TZMIN_SZ, 10.0)

    # Cooling supply setpoints
    core.add_temp_override(payload, core.TPRO_COO, tcoo)
    core.add_temp_override(payload, core.TSUP_AHU_COO_NZ, tcoo)
    core.add_temp_override(payload, core.TSUP_AHU_COO_SZ, tcoo)
    core.add_temp_override(payload, core.TSUP_EMI_COO_NZ, tcoo)
    core.add_temp_override(payload, core.TSUP_EMI_COO_SZ, tcoo)

    # Heating supply setpoints kept low
    core.add_temp_override(payload, core.TPRO_HEA, 20.0)
    core.add_temp_override(payload, core.TSUP_AHU_HEA_NZ, 20.0)
    core.add_temp_override(payload, core.TSUP_AHU_HEA_SZ, 20.0)
    core.add_temp_override(payload, core.TSUP_EMI_HEA_NZ, 20.0)
    core.add_temp_override(payload, core.TSUP_EMI_HEA_SZ, 20.0)

    # AHU air supply setpoints
    core.add_temp_override(payload, core.TSUP_AHU_NZ, tsup_ahu_c)
    core.add_temp_override(payload, core.TSUP_AHU_SZ, tsup_ahu_c)

    # Cooling operation pumps/valves
    for k in core.COOLING_OPERATION_KEYS:
        core.add_override(payload, k, mech)

    # Heating operation off
    for k in core.HEATING_OFF_KEYS:
        core.add_override(payload, k, 0.0)

    # AHU fans
    for k in core.AHU_FAN_KEYS:
        core.add_override(payload, k, fan)

    # Recovery bypass / free-cooling path
    core.add_override(payload, core.BYPASS_NZ, bypass_value)
    core.add_override(payload, core.BYPASS_SZ, bypass_value)

    action_info = {
        "mechanical_cooling_on": mech,
        "fan_ratio": fan,
        "tzmax_c": tzmax,
        "tprocoo_c": tcoo,
        "bypass": bypass_value,
        "tsup_ahu_c": tsup_ahu_c,
    }

    return payload, action_info


# ============================================================
# Rule 10-2A: TOU pre-cooling
# ============================================================
def rule_precooling_action(payload):
    """
    Simple TOU-aware pre-cooling rule.

    Idea:
      - Off peak: pre-cool if occupied period is coming or zone is warm.
      - Peak: normal cooling.
      - Super peak: relax cooling; only cool when temperature is near/above upper limit.
    """
    st = get_current_temperatures(payload)
    time_s = float(payload["time"])

    zone_max = st["zone_max_c"]
    occupied = core.is_occupied(time_s)
    next_occ_h = core.time_to_next_occupied_h(time_s)
    next_super_h = time_to_next_super_peak_h(time_s)

    period, price = core.get_tou_price_from_time(time_s)

    # Protective cooling if non-occupied zone is too hot.
    protective_unocc = (not occupied) and (zone_max >= 29.2)

    # Off peak: low price.
    if period == "off_peak":
        # Pre-cool before next occupied period or next super peak.
        should_precool = (
            next_occ_h <= 8.0
            or next_super_h <= 8.0
            or zone_max >= 25.2
        )

        if should_precool:
            mechanical = 1.0
            fan = 0.70
            tzmax = 24.8
            tpro = 13.0
            tsup_ahu = 16.0
        else:
            mechanical = 0.0
            fan = 0.15
            tzmax = 28.5
            tpro = 16.0
            tsup_ahu = 25.0

    # Peak: moderate price.
    elif period == "peak":
        if occupied or zone_max >= 26.3 or protective_unocc:
            mechanical = 1.0
            fan = 0.55
            tzmax = 25.8
            tpro = 15.0
            tsup_ahu = 16.0
        else:
            mechanical = 0.0
            fan = 0.20
            tzmax = 28.5
            tpro = 16.5
            tsup_ahu = 25.0

    # Super peak: high price.
    else:
        if occupied:
            # Allow slight drift, but rescue if too close to violation.
            if zone_max < 26.2:
                mechanical = 0.0
                fan = 0.25
                tzmax = 26.8
                tpro = 18.0
                tsup_ahu = 25.0
            elif zone_max < 26.8:
                mechanical = 0.0
                fan = 0.35
                tzmax = 26.9
                tpro = 17.0
                tsup_ahu = 25.0
            else:
                mechanical = 1.0
                fan = 0.45
                tzmax = 26.8
                tpro = 16.0
                tsup_ahu = 17.0
        else:
            if protective_unocc:
                mechanical = 1.0
                fan = 0.35
                tzmax = 29.0
                tpro = 17.0
                tsup_ahu = 18.0
            else:
                mechanical = 0.0
                fan = 0.10
                tzmax = 29.5
                tpro = 18.0
                tsup_ahu = 25.0

    # Bypass when using fan without mechanical cooling.
    bypass = fan if mechanical < 0.5 else 0.0

    control_payload, action_info = build_payload_from_supervisory_action(
        mechanical_cooling_on=mechanical,
        fan_ratio=fan,
        tzmax_c=tzmax,
        tprocoo_c=tpro,
        bypass=bypass,
        tsup_ahu_c=tsup_ahu,
    )

    action_info.update({
        "tou_rule_period": period,
        "tou_rule_price": price,
        "next_occupied_h": next_occ_h,
        "next_super_peak_h": next_super_h,
        "zone_max_at_decision_C": zone_max,
        "occupied_at_decision": int(occupied),
        "rule_name": "TOU_rule_precooling",
    })

    return control_payload, action_info


# ============================================================
# Rule 10-2B: TOU rule + proportional feedback
# ============================================================
def rule_p_feedback_action(payload):
    """
    TOU rule + proportional feedback.

    It starts from the 10-2A rule, then adjusts:
      - TProCoo
      - fan_ratio
      - mechanical cooling command

    based on zone_max - target_upper.

    This is an outer supervisory P feedback, not replacement of internal local-loop PIs.
    """
    base_payload, base_action = rule_precooling_action(payload)

    st = get_current_temperatures(payload)
    time_s = float(payload["time"])

    zone_max = st["zone_max_c"]
    occupied = core.is_occupied(time_s)
    period, price = core.get_tou_price_from_time(time_s)

    mechanical = base_action["mechanical_cooling_on"]
    fan = base_action["fan_ratio"]
    tzmax = base_action["tzmax_c"]
    tpro = base_action["tprocoo_c"]
    tsup_ahu = base_action["tsup_ahu_c"]

    # Target upper temperature for feedback.
    # Keep super peak slightly relaxed; keep unoccupied protected.
    if occupied:
        if period == "super_peak":
            target_upper = 26.0
        elif period == "off_peak":
            target_upper = 25.0
        else:
            target_upper = 25.6
    else:
        if period == "off_peak":
            target_upper = 26.0
        elif period == "super_peak":
            target_upper = 29.0
        else:
            target_upper = 28.0

    error = zone_max - target_upper

    # Proportional feedback gains.
    # If too hot: lower cooling supply setpoint, increase fan.
    # If too cool: raise cooling supply setpoint, reduce fan.
    kp_tpro = 2.0
    kp_fan = 0.18

    tpro_adj = tpro - kp_tpro * error
    fan_adj = fan + kp_fan * error

    # Bounds differ slightly by period.
    if period == "super_peak":
        tpro_low = 14.5
        tpro_high = 20.0
        fan_low = 0.05
        fan_high = 0.65
    elif period == "off_peak":
        tpro_low = 11.0
        tpro_high = 18.0
        fan_low = 0.10
        fan_high = 0.90
    else:
        tpro_low = 12.0
        tpro_high = 18.5
        fan_low = 0.10
        fan_high = 0.80

    tpro_adj = clip(tpro_adj, tpro_low, tpro_high)
    fan_adj = clip(fan_adj, fan_low, fan_high)

    # Mechanical cooling override logic.
    if occupied:
        if period == "super_peak":
            # Avoid mechanical cooling during super peak unless temperature is near violation.
            if error > 0.35:
                mechanical_adj = 1.0
            elif zone_max < 25.8:
                mechanical_adj = 0.0
            else:
                mechanical_adj = mechanical
        else:
            mechanical_adj = 1.0 if error > -0.4 else mechanical
    else:
        if zone_max > 29.2:
            mechanical_adj = 1.0
        elif zone_max < target_upper - 1.0:
            mechanical_adj = 0.0
        else:
            mechanical_adj = mechanical

    # Adjust zone cooling upper setpoint mildly around target.
    # This is the comfort/economic supervisory setpoint.
    if occupied:
        if period == "super_peak":
            tzmax_adj = 26.5
        elif period == "off_peak":
            tzmax_adj = 25.0
        else:
            tzmax_adj = 25.8
    else:
        if period == "super_peak":
            tzmax_adj = 29.2
        elif period == "off_peak":
            tzmax_adj = 26.5
        else:
            tzmax_adj = 28.5

    # If currently too hot, tighten slightly.
    if error > 0.5:
        tzmax_adj -= 0.4

    tzmax_adj = clip(tzmax_adj, 24.0, 30.0)

    # AHU supply air setpoint.
    tsup_ahu_adj = 16.0 if mechanical_adj >= 0.5 else 25.0

    bypass = fan_adj if mechanical_adj < 0.5 else 0.0

    control_payload, action_info = build_payload_from_supervisory_action(
        mechanical_cooling_on=mechanical_adj,
        fan_ratio=fan_adj,
        tzmax_c=tzmax_adj,
        tprocoo_c=tpro_adj,
        bypass=bypass,
        tsup_ahu_c=tsup_ahu_adj,
    )

    action_info.update({
        "tou_rule_period": period,
        "tou_rule_price": price,
        "zone_max_at_decision_C": zone_max,
        "occupied_at_decision": int(occupied),
        "feedback_target_upper_C": target_upper,
        "feedback_error_C": error,
        "base_mechanical_cooling_on": mechanical,
        "base_fan_ratio": fan,
        "base_tzmax_c": tzmax,
        "base_tprocoo_c": tpro,
        "rule_name": "TOU_rule_P_feedback",
    })

    return control_payload, action_info


# ============================================================
# Evaluation row helpers
# ============================================================
def add_extra_outputs_to_state(st, payload):
    """
    Add physical outputs useful for mechanism analysis.
    """
    st = dict(st)

    st["TProCoo_supply_C"] = core.k_to_c(core.safe_get(payload, "heating_cooling_reaTSupProCoo_y", np.nan))
    st["TProCoo_return_C"] = core.k_to_c(core.safe_get(payload, "heating_cooling_reaTRetProCoo_y", np.nan))

    st["TAhuSup_North_C"] = core.k_to_c(core.safe_get(payload, "ventilation_reaTSupAhuNz_y", np.nan))
    st["TAhuSup_South_C"] = core.k_to_c(core.safe_get(payload, "ventilation_reaTSupAhuSz_y", np.nan))

    st["TAhuRet_North_C"] = core.k_to_c(core.safe_get(payload, "ventilation_reaTRetAhuNz_y", np.nan))
    st["TAhuRet_South_C"] = core.k_to_c(core.safe_get(payload, "ventilation_reaTRetAhuSz_y", np.nan))

    st["cooling_on_proxy"] = int(st["cooling_power_W"] > 1.0)
    st["heating_on_proxy"] = int(st["heating_power_W"] > 1.0)
    st["fan_on_proxy"] = int(st["fan_power_W"] > 1.0)

    return st


def make_detail_row(strategy_item, payload, action_info, boptest_step, decision_step, sub_step):
    st = core.extract_state(payload)
    st = add_extra_outputs_to_state(st, payload)

    row = {
        "window": WINDOW_NAME,
        "strategy": strategy_item["strategy"],
        "policy_type": strategy_item["policy_type"],
        "description": strategy_item["description"],

        "boptest_step": boptest_step,
        "decision_step": decision_step,
        "sub_step": sub_step,

        "time_s": st["time_s"],
        "elapsed_hour": boptest_step * BOPTEST_STEP / 3600.0,
        "elapsed_day": boptest_step * BOPTEST_STEP / 86400.0,

        "hour_of_day": st["hour_of_day"],
        "day_of_week": st["day_of_week"],
        "occupied": st["occupied"],

        "tou_period": st["tou_period"],
        "tou_price_$_per_kWh": st["tou_price_$_per_kWh"],
        "step_electricity_cost_$": st["step_electricity_cost_$"],

        "TZon_North_C": st["TZon_North_C"],
        "TZon_South_C": st["TZon_South_C"],
        "zone_temp_avg_C": st["zone_temp_avg_C"],
        "zone_temp_max_C": st["zone_temp_max_C"],
        "zone_temp_min_C": st["zone_temp_min_C"],

        "comfort_lower_C": st["comfort_lower_C"],
        "comfort_upper_C": st["comfort_upper_C"],
        "comfort_violation_K2": st["comfort_violation_K2"],
        "hot_discomfort_K2": st["hot_discomfort_K2"],
        "cold_discomfort_K2": st["cold_discomfort_K2"],
        "comfort_violation_flag": st["comfort_violation_flag"],

        "outdoor_temp_C": st["outdoor_temp_C"],
        "solar_global_W_m2": st["solar_global_W_m2"],

        "cooling_power_W": st["cooling_power_W"],
        "heating_power_W": st["heating_power_W"],
        "fan_power_W": st["fan_power_W"],
        "total_hvac_power_W": st["total_hvac_power_W"],
        "energy_kWh": st["energy_kWh"],

        "TProCoo_supply_C": st["TProCoo_supply_C"],
        "TProCoo_return_C": st["TProCoo_return_C"],
        "TAhuSup_North_C": st["TAhuSup_North_C"],
        "TAhuSup_South_C": st["TAhuSup_South_C"],
        "TAhuRet_North_C": st["TAhuRet_North_C"],
        "TAhuRet_South_C": st["TAhuRet_South_C"],

        "cooling_on_proxy": st["cooling_on_proxy"],
        "heating_on_proxy": st["heating_on_proxy"],
        "fan_on_proxy": st["fan_on_proxy"],
    }

    if action_info is None:
        action_info = {}

    # Rule control signals.
    rule_cols = [
        "rule_name",
        "tou_rule_period",
        "tou_rule_price",
        "mechanical_cooling_on",
        "fan_ratio",
        "tzmax_c",
        "tprocoo_c",
        "bypass",
        "tsup_ahu_c",
        "next_occupied_h",
        "next_super_peak_h",
        "zone_max_at_decision_C",
        "occupied_at_decision",
        "feedback_target_upper_C",
        "feedback_error_C",
        "base_mechanical_cooling_on",
        "base_fan_ratio",
        "base_tzmax_c",
        "base_tprocoo_c",
    ]

    for c in rule_cols:
        row[c] = action_info.get(c, np.nan)

    return row


# ============================================================
# Evaluation loops
# ============================================================
def run_official_baseline(strategy_item):
    if RESET_BEFORE_EACH_RUN:
        reset_boptest_if_possible(strategy_item["strategy"])

    testid = core.select_testcase(max_retries=1)
    print("testid =", testid)

    core.set_step(testid)
    payload = core.initialize_case(testid)

    rows = []

    for i in range(core.N_BOPTEST_STEPS):
        payload = core.advance_case(testid, {})

        row = make_detail_row(
            strategy_item=strategy_item,
            payload=payload,
            action_info=None,
            boptest_step=i,
            decision_step=np.nan,
            sub_step=np.nan,
        )

        rows.append(row)

        if i % 96 == 0:
            print(
                f"{strategy_item['strategy']} | "
                f"day={i // 96 + 1:03d}, "
                f"hour={row['hour_of_day']:.1f}, "
                f"Tout={row['outdoor_temp_C']:.2f}C, "
                f"TN={row['TZon_North_C']:.2f}C, "
                f"TS={row['TZon_South_C']:.2f}C, "
                f"P={row['total_hvac_power_W']:.1f}W, "
                f"period={row['tou_period']}, "
                f"cost={row['step_electricity_cost_$']:.4f}"
            )

    return pd.DataFrame(rows)


def run_rule_strategy(strategy_item):
    if RESET_BEFORE_EACH_RUN:
        reset_boptest_if_possible(strategy_item["strategy"])

    testid = core.select_testcase(max_retries=1)
    print("testid =", testid)

    core.set_step(testid)

    inputs_meta = core.get_inputs_metadata(testid)
    payload = core.initialize_case(testid)

    rows = []
    boptest_step = 0

    n_decisions = int(np.ceil(core.N_BOPTEST_STEPS / RULE_ACTION_REPEAT))

    for decision_i in range(n_decisions):
        if strategy_item["strategy"] == "TOU_rule_precooling":
            control_payload, action_info = rule_precooling_action(payload)
        elif strategy_item["strategy"] == "TOU_rule_P_feedback":
            control_payload, action_info = rule_p_feedback_action(payload)
        else:
            raise ValueError(strategy_item["strategy"])

        control_payload = core.filter_payload_by_inputs(control_payload, inputs_meta)

        for sub_i in range(RULE_ACTION_REPEAT):
            if boptest_step >= core.N_BOPTEST_STEPS:
                break

            payload = core.advance_case(testid, control_payload)

            row = make_detail_row(
                strategy_item=strategy_item,
                payload=payload,
                action_info=action_info,
                boptest_step=boptest_step,
                decision_step=decision_i,
                sub_step=sub_i,
            )

            rows.append(row)
            boptest_step += 1

        if decision_i % 240 == 0:
            last = rows[-1]
            print(
                f"{strategy_item['strategy']} | "
                f"decision={decision_i:04d}, "
                f"day={last['elapsed_day']:.1f}, "
                f"hour={last['hour_of_day']:.1f}, "
                f"period={last['tou_period']}, "
                f"TN={last['TZon_North_C']:.2f}C, "
                f"TS={last['TZon_South_C']:.2f}C, "
                f"P={last['total_hvac_power_W']:.1f}W, "
                f"cost={last['step_electricity_cost_$']:.4f}, "
                f"mech={last['mechanical_cooling_on']}, "
                f"fan={last['fan_ratio']:.2f}, "
                f"TzMax={last['tzmax_c']:.2f}, "
                f"TProCoo={last['tprocoo_c']:.2f}"
            )

    return pd.DataFrame(rows)


# ============================================================
# Summary
# ============================================================
def summarize_detail(df):
    strategy = df["strategy"].iloc[0]

    occ = df[df["occupied"] == 1]
    unocc = df[df["occupied"] == 0]
    off = df[df["tou_period"] == "off_peak"]
    peak = df[df["tou_period"] == "peak"]
    super_peak = df[df["tou_period"] == "super_peak"]
    fan_on = df[df["fan_on_proxy"] == 1]

    dt_h = BOPTEST_STEP / 3600.0

    def s(frame, col):
        return frame[col].sum() if len(frame) and col in frame.columns else 0.0

    def m(frame, col):
        return frame[col].mean() if len(frame) and col in frame.columns else np.nan

    def mx(frame, col):
        return frame[col].max() if len(frame) and col in frame.columns else np.nan

    def mn(frame, col):
        return frame[col].min() if len(frame) and col in frame.columns else np.nan

    total_cost = s(df, "step_electricity_cost_$")
    total_energy = s(df, "energy_kWh")

    row = {
        "window": WINDOW_NAME,
        "strategy": strategy,
        "policy_type": df["policy_type"].iloc[0],
        "description": df["description"].iloc[0],

        "n_steps_15min": len(df),
        "duration_hours": len(df) * dt_h,

        "tou_total_cost": total_cost,
        "total_energy_kWh": total_energy,
        "avg_effective_price": total_cost / total_energy if total_energy > 0 else np.nan,

        "off_peak_energy_kWh": s(off, "energy_kWh"),
        "peak_energy_kWh": s(peak, "energy_kWh"),
        "super_peak_energy_kWh": s(super_peak, "energy_kWh"),

        "off_peak_cost": s(off, "step_electricity_cost_$"),
        "peak_cost": s(peak, "step_electricity_cost_$"),
        "super_peak_cost": s(super_peak, "step_electricity_cost_$"),

        "total_comfort_violation_K2": s(df, "comfort_violation_K2"),
        "comfort_violation_hours": (df["comfort_violation_K2"] > 0).sum() * dt_h,

        "occupied_comfort_violation_K2": s(occ, "comfort_violation_K2"),
        "occupied_violation_hours": (occ["comfort_violation_K2"] > 0).sum() * dt_h if len(occ) else 0.0,
        "occupied_mean_zone_temp_C": m(occ, "zone_temp_avg_C"),
        "occupied_max_zone_temp_C": mx(occ, "zone_temp_max_C"),
        "occupied_min_zone_temp_C": mn(occ, "zone_temp_min_C"),

        "unoccupied_comfort_violation_K2": s(unocc, "comfort_violation_K2"),
        "unoccupied_violation_hours": (unocc["comfort_violation_K2"] > 0).sum() * dt_h if len(unocc) else 0.0,
        "unoccupied_mean_zone_temp_C": m(unocc, "zone_temp_avg_C"),
        "unoccupied_max_zone_temp_C": mx(unocc, "zone_temp_max_C"),
        "unoccupied_min_zone_temp_C": mn(unocc, "zone_temp_min_C"),

        "fan_on_hours": len(fan_on) * dt_h,
        "fan_on_violation_hours": (fan_on["comfort_violation_K2"] > 0).sum() * dt_h if len(fan_on) else 0.0,
        "fan_on_max_zone_temp_C": mx(fan_on, "zone_temp_max_C"),

        "zone_mean_C": m(df, "zone_temp_avg_C"),
        "zone_max_C": mx(df, "zone_temp_max_C"),
        "zone_min_C": mn(df, "zone_temp_min_C"),

        "outdoor_mean_C": m(df, "outdoor_temp_C"),
        "outdoor_max_C": mx(df, "outdoor_temp_C"),
        "outdoor_min_C": mn(df, "outdoor_temp_C"),

        "mean_total_power_W": m(df, "total_hvac_power_W"),
        "max_total_power_W": mx(df, "total_hvac_power_W"),
        "mean_cooling_power_W": m(df, "cooling_power_W"),
        "mean_heating_power_W": m(df, "heating_power_W"),
        "mean_fan_power_W": m(df, "fan_power_W"),

        "cooling_on_ratio": m(df, "cooling_on_proxy"),
        "heating_on_ratio": m(df, "heating_on_proxy"),
        "fan_on_ratio": m(df, "fan_on_proxy"),

        "mean_mechanical_cooling_on": m(df, "mechanical_cooling_on"),
        "mean_fan_ratio": m(df, "fan_ratio"),
        "mean_tzmax_c": m(df, "tzmax_c"),
        "mean_tprocoo_c": m(df, "tprocoo_c"),
        "mean_bypass": m(df, "bypass"),
        "mean_tsup_ahu_c": m(df, "tsup_ahu_c"),
    }

    return row


def make_pivot(summary):
    p = summary.pivot_table(
        index=["window"],
        columns="strategy",
        values=[
            "tou_total_cost",
            "total_energy_kWh",
            "super_peak_energy_kWh",
            "super_peak_cost",
            "occupied_violation_hours",
            "occupied_max_zone_temp_C",
            "unoccupied_violation_hours",
            "unoccupied_max_zone_temp_C",
            "fan_on_violation_hours",
            "mean_mechanical_cooling_on",
            "mean_fan_ratio",
            "mean_tzmax_c",
            "mean_tprocoo_c",
        ],
        aggfunc="first",
    )

    p.columns = [f"{metric}__{strategy}" for metric, strategy in p.columns]
    p = p.reset_index()

    base = "official_default_baseline"

    for strategy in summary["strategy"].unique():
        if strategy == base:
            continue

        cost_col = f"tou_total_cost__{strategy}"
        base_cost_col = f"tou_total_cost__{base}"

        energy_col = f"total_energy_kWh__{strategy}"
        base_energy_col = f"total_energy_kWh__{base}"

        sp_col = f"super_peak_energy_kWh__{strategy}"
        base_sp_col = f"super_peak_energy_kWh__{base}"

        if cost_col in p.columns and base_cost_col in p.columns:
            p[f"cost_saving_pct__{strategy}_vs_baseline"] = (
                (p[cost_col] - p[base_cost_col]) / p[base_cost_col] * 100.0
            )

        if energy_col in p.columns and base_energy_col in p.columns:
            p[f"energy_saving_pct__{strategy}_vs_baseline"] = (
                (p[energy_col] - p[base_energy_col]) / p[base_energy_col] * 100.0
            )

        if sp_col in p.columns and base_sp_col in p.columns:
            p[f"super_peak_energy_saving_pct__{strategy}_vs_baseline"] = (
                (p[sp_col] - p[base_sp_col]) / p[base_sp_col] * 100.0
            )

    return p


# ============================================================
# Main
# ============================================================
def main():
    configure_core_window()

    print("\n====================================================")
    print("10-2 TOU rule-based baseline evaluation")
    print("No training.")
    print("WINDOW:", WINDOW_NAME)
    print("START_TIME_S:", core.START_TIME_S)
    print("N_DAYS:", core.N_DAYS)
    print("N_BOPTEST_STEPS:", core.N_BOPTEST_STEPS)
    print("RULE_ACTION_REPEAT:", RULE_ACTION_REPEAT)
    print("OUT_DIR:", OUT_DIR)
    print("====================================================")

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready.")

    summaries = []

    for strategy_item in STRATEGIES:
        strategy = strategy_item["strategy"]

        print("\n====================================================")
        print("Running strategy:", strategy)
        print("====================================================")

        if strategy == "official_default_baseline":
            detail = run_official_baseline(strategy_item)
        else:
            detail = run_rule_strategy(strategy_item)

        detail_file = DETAIL_DIR / f"detail__{WINDOW_NAME}__{strategy}.csv"
        detail.to_csv(detail_file, index=False, encoding="utf-8-sig")

        summary = summarize_detail(detail)
        summary["detail_file"] = str(detail_file)
        summaries.append(summary)

        pd.DataFrame(summaries).to_csv(
            OUT_SUMMARY,
            index=False,
            encoding="utf-8-sig",
        )

        print("\n[SUMMARY]")
        show = [
            "strategy",
            "tou_total_cost",
            "total_energy_kWh",
            "super_peak_energy_kWh",
            "occupied_violation_hours",
            "occupied_max_zone_temp_C",
            "unoccupied_violation_hours",
            "unoccupied_max_zone_temp_C",
            "mean_mechanical_cooling_on",
            "mean_fan_ratio",
            "mean_tzmax_c",
            "mean_tprocoo_c",
        ]
        print(pd.DataFrame([summary])[show].to_string(index=False))

    summary_df = pd.DataFrame(summaries)
    pivot_df = make_pivot(summary_df)

    summary_df.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    pivot_df.to_csv(OUT_PIVOT, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("10-2 finished.")
    print("Saved:")
    print(OUT_SUMMARY)
    print(OUT_PIVOT)
    print("Detail files saved in:")
    print(DETAIL_DIR)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 420)

    show_cols = [
        "strategy",
        "tou_total_cost",
        "total_energy_kWh",
        "avg_effective_price",
        "off_peak_energy_kWh",
        "peak_energy_kWh",
        "super_peak_energy_kWh",
        "off_peak_cost",
        "peak_cost",
        "super_peak_cost",
        "occupied_violation_hours",
        "occupied_max_zone_temp_C",
        "unoccupied_violation_hours",
        "unoccupied_max_zone_temp_C",
        "mean_mechanical_cooling_on",
        "mean_fan_ratio",
        "mean_tzmax_c",
        "mean_tprocoo_c",
        "mean_bypass",
    ]

    print("\nFinal summary:")
    print(summary_df[show_cols].to_string(index=False))

    print("\nPivot comparison:")
    print(pivot_df.to_string(index=False))


if __name__ == "__main__":
    main()