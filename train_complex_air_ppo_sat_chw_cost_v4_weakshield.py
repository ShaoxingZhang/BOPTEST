from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import train_complex_air_ppo_sat_chw as base
import train_complex_air_ppo_sat_chw_cost_v3 as v3


# ============================================================
# 6-7 Cost-oriented PPO with weak shield
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent

TRAIN_EPISODES = 10
TOTAL_TIMESTEPS = TRAIN_EPISODES * base.MAX_STEPS

MODEL_NAME = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v4_weakshield"
EVAL_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v4_weakshield_eval.csv"
EVAL_SUMMARY_CSV = SCRIPT_DIR / "ppo_complex_air_sat_chw_cost_v4_weakshield_eval_summary.csv"


# ============================================================
# Weak shield thresholds
# ============================================================
# Original 6-6 hot thresholds:
#   26.0 / 26.3 / 26.7
# Relaxed by +3℃
HOT_BLOCK_C = 29.0
HOT_MODERATE_C = 29.3
HOT_STRONG_C = 29.7

# Original 6-6 cold thresholds:
#   20.2 / 19.8
# Relaxed by -3℃
COLD_BLOCK_C = 17.2
COLD_STRONG_C = 16.8


# ============================================================
# 6-7 Environment
# ============================================================
class ComplexAirCostPPOEnvWeakShield(v3.ComplexAirCostPPOEnv):
    """
    6-7 weak-shield version.

    Based on 6-6 cost-oriented PPO:
        - keep the same action range:
            SAT = 16–20℃
            CHW = 12–15℃
        - keep the same cost-oriented reward;
        - only relax the safety shield by 3℃ on both upper and lower sides.

    Purpose:
        Test whether the previous shield constrained PPO too much.
    """

    def _apply_shield(self, proposed_sat, proposed_chw):
        shield_applied = 0
        shield_reason = "none"

        sat_before = proposed_sat
        chw_before = proposed_chw

        sat_after = base.clip(proposed_sat, v3.SAT_MIN_C, v3.SAT_MAX_C)
        chw_after = base.clip(proposed_chw, v3.CHW_MIN_C, v3.CHW_MAX_C)

        if self.last_payload is None:
            return sat_after, chw_after, shield_applied, shield_reason, sat_before, chw_before

        time_s = self.last_payload["time"]

        # Shield only applies during occupied periods.
        if not base.is_occupied_complex_air(time_s):
            return sat_after, chw_after, shield_applied, shield_reason, sat_before, chw_before

        zone_temps = self._extract_zone_temps(self.last_payload)
        zone_max = max(zone_temps)
        zone_min = min(zone_temps)

        # ----------------------------------------------------
        # Much weaker hot protection
        # ----------------------------------------------------
        if zone_max > HOT_STRONG_C:
            sat_after = min(sat_after, self.current_sat_c - 1.0)
            chw_after = min(chw_after, self.current_chw_c - 1.0)
            shield_applied = 1
            shield_reason = "weakshield_strong_hot_protection"

        elif zone_max > HOT_MODERATE_C:
            sat_after = min(sat_after, self.current_sat_c - 0.5)
            chw_after = min(chw_after, self.current_chw_c - 0.5)
            shield_applied = 1
            shield_reason = "weakshield_moderate_hot_protection"

        elif zone_max > HOT_BLOCK_C:
            sat_after = min(sat_after, self.current_sat_c)
            chw_after = min(chw_after, self.current_chw_c)
            shield_applied = 1
            shield_reason = "weakshield_block_warmer_action"

        # ----------------------------------------------------
        # Much weaker cold protection
        # ----------------------------------------------------
        if zone_min < COLD_STRONG_C:
            sat_after = max(sat_after, self.current_sat_c + 1.0)
            chw_after = max(chw_after, self.current_chw_c + 1.0)
            shield_applied = 1
            shield_reason = "weakshield_strong_cold_protection"

        elif zone_min < COLD_BLOCK_C:
            sat_after = max(sat_after, self.current_sat_c)
            chw_after = max(chw_after, self.current_chw_c)
            shield_applied = 1
            shield_reason = "weakshield_block_colder_action"

        sat_after = base.clip(sat_after, v3.SAT_MIN_C, v3.SAT_MAX_C)
        chw_after = base.clip(chw_after, v3.CHW_MIN_C, v3.CHW_MAX_C)

        return sat_after, chw_after, shield_applied, shield_reason, sat_before, chw_before


# ============================================================
# Training and evaluation
# ============================================================
def make_env():
    def _init():
        env = ComplexAirCostPPOEnvWeakShield()
        return Monitor(env)

    return _init


def train_ppo_cost_v4_weakshield():
    print("\n====================================================")
    print("Training 6-7 Cost-oriented PPO with weak shield")
    print("====================================================")

    vec_env = DummyVecEnv([make_env()])

    policy_kwargs = dict(
        activation_fn=nn.Tanh,
        net_arch=dict(
            pi=[128, 128, 64],
            vf=[128, 128, 64],
        ),
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=2e-4,
        n_steps=base.MAX_STEPS,
        batch_size=96,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.15,
        ent_coef=0.01,
        policy_kwargs=policy_kwargs,
        verbose=1,
        seed=42,
        device="cpu",
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model.save(str(MODEL_NAME))
    print(f"Saved model to {MODEL_NAME}.zip")

    return model, vec_env


def summarize_eval_cost_v4_weakshield(df):
    summary = v3.summarize_eval_cost_v3(df)
    summary["case"] = "ppo_complex_air_sat_chw_cost_v4_weakshield"

    total_steps = len(df)
    shield_steps = int(df["shield_applied"].sum())
    occupied_steps = int((df["occupied"] == 1).sum())
    occupied_shield_steps = int(((df["occupied"] == 1) & (df["shield_applied"] == 1)).sum())

    summary["total_steps"] = total_steps
    summary["shield_applied_count"] = shield_steps
    summary["shield_applied_ratio"] = shield_steps / total_steps if total_steps else np.nan
    summary["occupied_steps"] = occupied_steps
    summary["occupied_shield_applied_count"] = occupied_shield_steps
    summary["occupied_shield_applied_ratio"] = (
        occupied_shield_steps / occupied_steps if occupied_steps else np.nan
    )

    return summary


def evaluate_model_cost_v4_weakshield(model, vec_env):
    print("\n====================================================")
    print("Evaluating 6-7 Cost-oriented PPO with weak shield")
    print("====================================================")

    eval_env = vec_env.envs[0]

    obs, info = eval_env.reset()
    rows = []

    for i in range(base.MAX_STEPS):
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = eval_env.step(action)

        row = {
            "step": i,
            "reward": reward,
            "action_sat": float(np.asarray(action)[0]),
            "action_chw": float(np.asarray(action)[1]),
            **info,
        }

        rows.append(row)

        if i % 24 == 0:
            print(
                f"step {i:03d}, "
                f"dow={info['day_of_week']}, "
                f"hour={info['hour_of_day']:.1f}, "
                f"occ={info['occupied']}, "
                f"price={info['electricity_price']:.4f}, "
                f"high={info['high_price_flag']}, "
                f"SAT={info['sat_setpoint_C']:.2f}°C, "
                f"CHW={info['chw_supply_setpoint_C']:.2f}°C, "
                f"shield={info['shield_applied']}, "
                f"Tz_max={info['zone_temp_max_C']:.2f}°C, "
                f"Tz_min={info['zone_temp_min_C']:.2f}°C, "
                f"Ptot={info['total_hvac_power_W']:.1f} W, "
                f"cost={info['electricity_cost']:.2f}, "
                f"reward={reward:.2f}"
            )

        if i > 0 and i % 96 == 0:
            pd.DataFrame(rows).to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")

        if terminated or truncated:
            print("Evaluation finished.")
            break

    df = pd.DataFrame(rows)
    summary = summarize_eval_cost_v4_weakshield(df)

    df.to_csv(EVAL_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(EVAL_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("6-7 Cost-oriented PPO with weak shield finished.")
    print("Saved files:")
    print(EVAL_CSV)
    print(EVAL_SUMMARY_CSV)
    print("====================================================")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 300)
    print(summary.T)


def main():
    if base.RESET_BOPTEST_BEFORE_SELECT:
        base.reset_boptest_services()

    if not base.wait_api_ready(timeout_s=60):
        raise RuntimeError("BOPTEST API is not ready.")

    model, vec_env = train_ppo_cost_v4_weakshield()
    evaluate_model_cost_v4_weakshield(model, vec_env)


if __name__ == "__main__":
    main()