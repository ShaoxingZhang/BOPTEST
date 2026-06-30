from pathlib import Path
import time
import shutil
import pandas as pd

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 9-3E: Evaluate SAC checkpoints and select Pareto-optimal models
#
# No training.
# Only load existing SAC checkpoint models and evaluate them
# under the same Jun-Aug TOU setting.
#
# Objective:
#   Select models with good trade-off between:
#       1) TOU total cost
#       2) occupied comfort violation hours
#
# Pareto rule:
#   A model is dominated if another model has:
#       cost <= current cost
#       violation <= current violation
#   and at least one of them is strictly better.
# ============================================================

SCRIPT_DIR = Path("/home/asus/rl_project")

CHECKPOINT_DIR = SCRIPT_DIR / "checkpoints_9_3D_sac_50ep"

OUT_DIR = SCRIPT_DIR / "eval_9_3E_sac_checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_SUMMARY = OUT_DIR / "simple_hydronic_9_3E_checkpoint_summary.csv"
OUT_PARETO = OUT_DIR / "simple_hydronic_9_3E_checkpoint_pareto.csv"
OUT_SELECTED = OUT_DIR / "simple_hydronic_9_3E_selected_models.csv"

SELECTED_MODEL_COPY = OUT_DIR / "simple_hydronic_9_3E_selected_best_balanced_model.zip"


# Comfort selection thresholds
STRICT_COMFORT_HOURS = 10.0
RELAXED_COMFORT_HOURS = 20.0


# ============================================================
# Candidate models
# ============================================================
CANDIDATE_MODELS = [
    {
        "name": "SAC_9_3C_final",
        "path": SCRIPT_DIR / "simple_hydronic_9_3C_tou_sac_stronger_comfort_model.zip",
    },
    {
        "name": "SAC_9_3D_ckpt_ep010",
        "path": CHECKPOINT_DIR / "simple_hydronic_9_3D_sac_checkpoint_ep010.zip",
    },
    {
        "name": "SAC_9_3D_ckpt_ep020",
        "path": CHECKPOINT_DIR / "simple_hydronic_9_3D_sac_checkpoint_ep020.zip",
    },
    {
        "name": "SAC_9_3D_ckpt_ep030",
        "path": CHECKPOINT_DIR / "simple_hydronic_9_3D_sac_checkpoint_ep030.zip",
    },
    {
        "name": "SAC_9_3D_ckpt_ep040",
        "path": CHECKPOINT_DIR / "simple_hydronic_9_3D_sac_checkpoint_ep040.zip",
    },
    {
        "name": "SAC_9_3D_ckpt_ep050",
        "path": CHECKPOINT_DIR / "simple_hydronic_9_3D_sac_checkpoint_ep050.zip",
    },
    {
        "name": "SAC_9_3D_final",
        "path": SCRIPT_DIR / "simple_hydronic_9_3D_tou_sac_50ep_model.zip",
    },
]


# ============================================================
# Helpers
# ============================================================
def reset_boptest_if_possible(stage_name):
    print(f"\n[INFO] Reset BOPTEST before {stage_name} if helper is available.")

    try:
        if core.base is not None and hasattr(core.base, "reset_boptest_services"):
            core.base.reset_boptest_services()
            time.sleep(10)
    except Exception as e:
        print("[WARN] reset_boptest_services failed:", e)

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready after reset.")


def is_pareto_efficient(df, cost_col="tou_total_cost", vio_col="occupied_violation_hours"):
    """
    Return boolean mask for Pareto-efficient rows.
    Smaller cost and smaller violation are better.
    """
    n = len(df)
    efficient = [True] * n

    for i in range(n):
        if not efficient[i]:
            continue

        cost_i = df.iloc[i][cost_col]
        vio_i = df.iloc[i][vio_col]

        for j in range(n):
            if i == j:
                continue

            cost_j = df.iloc[j][cost_col]
            vio_j = df.iloc[j][vio_col]

            dominated = (
                cost_j <= cost_i
                and vio_j <= vio_i
                and (cost_j < cost_i or vio_j < vio_i)
            )

            if dominated:
                efficient[i] = False
                break

    return efficient


def pick_selected_models(summary):
    """
    Select:
      1) best_strict: minimum cost with occupied violation <= 10 h
      2) best_relaxed: minimum cost with occupied violation <= 20 h
      3) best_economic: minimum cost overall
      4) best_comfort: minimum occupied violation overall
      5) best_balanced: minimize normalized cost + normalized violation
    """
    rows = []

    def add_pick(label, frame):
        if len(frame) == 0:
            rows.append({
                "selection_type": label,
                "model_name": None,
                "model_path": None,
                "note": "No candidate satisfies this criterion.",
            })
            return

        r = frame.sort_values("tou_total_cost").iloc[0].to_dict()
        r["selection_type"] = label
        r["note"] = ""
        rows.append(r)

    strict = summary[summary["occupied_violation_hours"] <= STRICT_COMFORT_HOURS].copy()
    relaxed = summary[summary["occupied_violation_hours"] <= RELAXED_COMFORT_HOURS].copy()

    add_pick(f"min_cost_with_violation_le_{STRICT_COMFORT_HOURS:g}h", strict)
    add_pick(f"min_cost_with_violation_le_{RELAXED_COMFORT_HOURS:g}h", relaxed)

    best_economic = summary.sort_values("tou_total_cost").head(1).copy()
    best_economic["selection_type"] = "min_cost_overall"
    best_economic["note"] = "Economic aggressive strategy."
    rows.extend(best_economic.to_dict("records"))

    best_comfort = summary.sort_values(["occupied_violation_hours", "tou_total_cost"]).head(1).copy()
    best_comfort["selection_type"] = "min_violation_overall"
    best_comfort["note"] = "Comfort-first strategy."
    rows.extend(best_comfort.to_dict("records"))

    # Balanced score
    temp = summary.copy()
    cost_min = temp["tou_total_cost"].min()
    cost_max = temp["tou_total_cost"].max()
    vio_min = temp["occupied_violation_hours"].min()
    vio_max = temp["occupied_violation_hours"].max()

    temp["cost_norm"] = (temp["tou_total_cost"] - cost_min) / max(cost_max - cost_min, 1e-9)
    temp["vio_norm"] = (temp["occupied_violation_hours"] - vio_min) / max(vio_max - vio_min, 1e-9)

    # Comfort is slightly more important here.
    temp["balanced_score"] = temp["cost_norm"] + 1.5 * temp["vio_norm"]

    best_balanced = temp.sort_values("balanced_score").head(1).copy()
    best_balanced["selection_type"] = "best_balanced_cost_comfort"
    best_balanced["note"] = "Selected by normalized cost + 1.5 × normalized violation."
    rows.extend(best_balanced.to_dict("records"))

    selected = pd.DataFrame(rows)
    return selected


# ============================================================
# Main
# ============================================================
def main():
    print("\n====================================================")
    print("9-3E: Evaluate SAC checkpoints and select Pareto models")
    print("No retraining. Evaluation only.")
    print("====================================================")

    summaries = []

    for item in CANDIDATE_MODELS:
        name = item["name"]
        model_path = item["path"]

        if not model_path.exists():
            print(f"[SKIP] Model not found: {name}")
            print(model_path)
            continue

        print("\n====================================================")
        print("Evaluating model:", name)
        print(model_path)
        print("====================================================")

        reset_boptest_if_possible(f"evaluation of {name}")

        model = core.SAC.load(
            model_path,
            print_system_info=False,
        )

        out_detail = OUT_DIR / f"{name}_eval_detail.csv"

        detail, summary = core.evaluate_model(
            model,
            name,
            out_detail,
        )

        summary["model_name"] = name
        summary["model_path"] = str(model_path)
        summary["detail_path"] = str(out_detail)

        summaries.append(summary)

        pd.DataFrame(summaries).to_csv(
            OUT_SUMMARY,
            index=False,
            encoding="utf-8-sig",
        )

    if not summaries:
        raise RuntimeError("No candidate models were evaluated.")

    summary_df = pd.DataFrame(summaries)

    # Reorder columns
    first_cols = [
        "model_name",
        "model_path",
        "detail_path",
        "algo",
        "tou_total_cost",
        "total_energy_kWh",
        "super_peak_energy_kWh",
        "super_peak_cost",
        "peak_energy_kWh",
        "peak_cost",
        "off_peak_energy_kWh",
        "off_peak_cost",
        "total_comfort_violation_K2",
        "comfort_violation_hours",
        "occupied_violation_hours",
        "occupied_max_zone_temp_C",
        "unoccupied_violation_hours",
        "unoccupied_max_zone_temp_C",
        "mean_mechanical_cooling_on",
        "mean_fan_ratio",
        "mean_tzmax_c",
        "mean_tprocoo_c",
    ]

    existing_first_cols = [c for c in first_cols if c in summary_df.columns]
    other_cols = [c for c in summary_df.columns if c not in existing_first_cols]
    summary_df = summary_df[existing_first_cols + other_cols]

    summary_df["is_pareto"] = is_pareto_efficient(
        summary_df,
        cost_col="tou_total_cost",
        vio_col="occupied_violation_hours",
    )

    pareto_df = summary_df[summary_df["is_pareto"]].copy()
    pareto_df = pareto_df.sort_values(["occupied_violation_hours", "tou_total_cost"])

    selected_df = pick_selected_models(summary_df)

    summary_df.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    pareto_df.to_csv(OUT_PARETO, index=False, encoding="utf-8-sig")
    selected_df.to_csv(OUT_SELECTED, index=False, encoding="utf-8-sig")

    # Copy best balanced model for later use.
    try:
        best_balanced = selected_df[selected_df["selection_type"] == "best_balanced_cost_comfort"].iloc[0]
        src = Path(best_balanced["model_path"])
        if src.exists():
            shutil.copy(src, SELECTED_MODEL_COPY)
            print("\nCopied best balanced model to:")
            print(SELECTED_MODEL_COPY)
    except Exception as e:
        print("[WARN] Could not copy selected model:", e)

    print("\n====================================================")
    print("9-3E finished.")
    print("Saved files:")
    print(OUT_SUMMARY)
    print(OUT_PARETO)
    print(OUT_SELECTED)
    print("Details saved in:")
    print(OUT_DIR)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 360)

    show_cols = [
        "model_name",
        "tou_total_cost",
        "total_energy_kWh",
        "super_peak_energy_kWh",
        "occupied_violation_hours",
        "occupied_max_zone_temp_C",
        "unoccupied_max_zone_temp_C",
        "mean_mechanical_cooling_on",
        "mean_fan_ratio",
        "mean_tzmax_c",
        "mean_tprocoo_c",
        "is_pareto",
    ]

    show_cols = [c for c in show_cols if c in summary_df.columns]

    print("\nAll checkpoint summary:")
    print(summary_df[show_cols].sort_values("tou_total_cost").to_string(index=False))

    print("\nPareto frontier:")
    print(pareto_df[show_cols].to_string(index=False))

    print("\nSelected models:")
    selected_show_cols = [
        "selection_type",
        "model_name",
        "tou_total_cost",
        "occupied_violation_hours",
        "occupied_max_zone_temp_C",
        "super_peak_energy_kWh",
        "note",
    ]
    selected_show_cols = [c for c in selected_show_cols if c in selected_df.columns]
    print(selected_df[selected_show_cols].to_string(index=False))


if __name__ == "__main__":
    main()