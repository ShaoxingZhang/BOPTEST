#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_simple_hydronic_13_1_tou_sac_super_peak_30ep.py

Purpose:
    SAC-only 30-episode training for multizone_office_simple_hydronic with
    an explicit super-peak penalty.

Based on:
    - train_simple_hydronic_9_3_tou_ppo_sac.py
    - train_simple_hydronic_11_1_tou_sac_fine-tune_30ep.py
    - train_simple_hydronic_12_2_tou_sac_stagewise_lowcost_30ep.py

Reward:
    Previous 2-term reward:
        reward = - TOU_electricity_cost
                 - comfort_weight * comfort_violation

    New normalized 3-term reward:
        reward = - cost_weight * normalized_TOU_cost
                 - comfort_weight * normalized_comfort_violation
                 - super_peak_weight * normalized_super_peak_cost

    where normalized_super_peak_cost is non-zero only during the super-peak
    TOU period.  The extra term focuses SAC on reducing 14:00-19:00 cost
    without changing the core 17-dimensional observation or physical action
    mapping.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd

from stable_baselines3.common.callbacks import BaseCallback

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 1. Basic settings
# ============================================================
SCRIPT_DIR = Path("/home/asus/rl_project")
RUN_NAME = "simple_hydronic_13_1_tou_sac_super_peak_30ep"

SAVE_DIR = SCRIPT_DIR / "models" / RUN_NAME
SAVE_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = SAVE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

OUT_EPISODES = SAVE_DIR / f"{RUN_NAME}_train_episodes.csv"
OUT_EVAL_DETAIL = SAVE_DIR / f"{RUN_NAME}_eval_detail.csv"
OUT_COMPARISON = SAVE_DIR / f"{RUN_NAME}_comparison.csv"
MODEL_PATH = SAVE_DIR / f"{RUN_NAME}_model.zip"


# ============================================================
# 2. SAC training length
# ============================================================
TRAIN_EPISODES = 30
core.N_TRAIN_EPISODES = TRAIN_EPISODES
core.TOTAL_TRAIN_TIMESTEPS = core.N_TRAIN_EPISODES * core.N_RL_STEPS_PER_EPISODE


# ============================================================
# 3. Normalized 3-term reward weights
# ============================================================
# Reference values keep each term in a comparable numerical range.
# The 15-min cost reference is deliberately close to a small but meaningful
# step cost, so high-price cost changes remain visible to SAC.
COST_REF_USD_PER_15MIN = 0.05
COMFORT_REF_K2 = 1.0

# 3-term reward coefficients after normalization.
COST_WEIGHT = 1.0
COMFORT_WEIGHT = 8.0
SUPER_PEAK_WEIGHT = 2.0

# Keep the final 12-2 comfort boundary for deterministic evaluation.
OCC_LOWER_C = 20.0
OCC_UPPER_C = 26.0
UNOCC_LOWER_C = 18.0
UNOCC_UPPER_C = 30.0


# ============================================================
# 4. Optional old SAC model reuse
# ============================================================
LOAD_PRETRAINED_IF_EXISTS = True
PRETRAINED_CANDIDATES = [
    SCRIPT_DIR / "models" / "train_simple_hydronic_12_2_tou_sac_stagewise_lowcost_30ep" / "simple_hydronic_12_2_tou_sac_stagewise_lowcost_30ep_model.zip",
    SCRIPT_DIR / "checkpoints_11_1_sac_fine-tune_30ep" / "simple_hydronic_11_1_sac_fine-tune_checkpoint_ep030.zip",
    SCRIPT_DIR / "checkpoints_9_3D_sac_50ep" / "simple_hydronic_9_3D_sac_checkpoint_ep010.zip",
    SCRIPT_DIR / "simple_hydronic_9_3D_tou_sac_50ep_model.zip",
    SCRIPT_DIR / "simple_hydronic_9_3B_tou_sac_only_model.zip",
]


# ============================================================
# 5. Robust BOPTEST reset helper
# ============================================================
def reset_boptest_if_possible(stage_name: str):
    print(f"\n[INFO] Check BOPTEST before {stage_name}.")

    try:
        if core.wait_api_ready(timeout_s=20):
            print("[INFO] BOPTEST API is already ready. Skip service reset.")
            return
    except Exception as e:
        print("[WARN] Initial API check failed:", e)

    print("[INFO] BOPTEST API not ready. Try reset helper if available.")

    try:
        if core.base is not None and hasattr(core.base, "reset_boptest_services"):
            core.base.reset_boptest_services()
            time.sleep(20)
    except Exception as e:
        print("[WARN] reset_boptest_services failed or timed out:", e)
        print("[INFO] Continue waiting for BOPTEST API instead of exiting.")

    print("[INFO] Waiting for BOPTEST API after reset...")

    for i in range(1, 11):
        try:
            if core.wait_api_ready(timeout_s=60):
                print(f"[INFO] BOPTEST API is ready after waiting block {i}/10.")
                return
        except Exception as e:
            print(f"[WARN] API wait block {i}/10 failed:", e)

        print(f"[INFO] BOPTEST API still not ready, wait block {i}/10 finished.")

    raise RuntimeError(
        "BOPTEST API is still not ready after extended waiting. "
        "Please check docker compose ps and docker compose logs web/worker."
    )


# ============================================================
# 6. SAC environment with normalized 3-term reward
# ============================================================
class SuperPeakPenaltyHydronicEnv(core.SimpleHydronicTOUEnv):
    """
    Reuses core.SimpleHydronicTOUEnv action mapping, BOPTEST I/O and 17-D obs.

    Only reward is changed from two terms to three normalized terms:
        1) normalized TOU cost
        2) normalized comfort violation
        3) normalized super-peak cost penalty
    """

    def __init__(self, algo_name="SAC_13_1_train", training=True):
        core.OCC_LOWER_C = OCC_LOWER_C
        core.OCC_UPPER_C = OCC_UPPER_C
        core.UNOCC_LOWER_C = UNOCC_LOWER_C
        core.UNOCC_UPPER_C = UNOCC_UPPER_C
        core.COMFORT_WEIGHT = COMFORT_WEIGHT

        super().__init__(algo_name=algo_name, training=training)

    def _calculate_normalized_reward_terms(self, st):
        step_cost = float(st["step_electricity_cost_$"])
        step_comfort = float(st["comfort_violation_K2"])

        normalized_cost = step_cost / COST_REF_USD_PER_15MIN
        normalized_comfort = step_comfort / COMFORT_REF_K2

        super_peak_cost = step_cost if st["tou_period"] == "super_peak" else 0.0
        normalized_super_peak_cost = super_peak_cost / COST_REF_USD_PER_15MIN

        cost_penalty = COST_WEIGHT * normalized_cost
        comfort_penalty = COMFORT_WEIGHT * normalized_comfort
        super_peak_penalty = SUPER_PEAK_WEIGHT * normalized_super_peak_cost

        reward = -(cost_penalty + comfort_penalty + super_peak_penalty)

        return {
            "step_cost": step_cost,
            "step_comfort": step_comfort,
            "super_peak_cost": super_peak_cost,
            "normalized_cost": normalized_cost,
            "normalized_comfort": normalized_comfort,
            "normalized_super_peak_cost": normalized_super_peak_cost,
            "cost_penalty": cost_penalty,
            "comfort_penalty": comfort_penalty,
            "super_peak_penalty": super_peak_penalty,
            "reward": reward,
        }

    def step(self, action):
        mapped = core.map_action(action)
        control_payload = core.build_control_payload(mapped)
        control_payload = core.filter_payload_by_inputs(control_payload, self.inputs_meta)

        total_reward = 0.0
        total_cost = 0.0
        total_normalized_cost = 0.0
        total_comfort = 0.0
        total_normalized_comfort = 0.0
        total_super_peak_cost_penalty = 0.0
        total_energy = 0.0
        comfort_violation_steps = 0
        super_peak_cost = 0.0
        super_peak_energy = 0.0

        for _ in range(core.ACTION_REPEAT):
            self.payload = core.advance_case(self.testid, control_payload)
            st = core.extract_state(self.payload)
            reward_terms = self._calculate_normalized_reward_terms(st)

            total_reward += reward_terms["reward"]
            total_cost += reward_terms["step_cost"]
            total_normalized_cost += reward_terms["normalized_cost"]
            total_comfort += reward_terms["step_comfort"]
            total_normalized_comfort += reward_terms["normalized_comfort"]
            total_super_peak_cost_penalty += reward_terms["super_peak_penalty"]
            total_energy += float(st["energy_kWh"])

            if reward_terms["step_comfort"] > 0.0:
                comfort_violation_steps += 1

            if st["tou_period"] == "super_peak":
                super_peak_cost += reward_terms["super_peak_cost"]
                super_peak_energy += float(st["energy_kWh"])

        self.rl_step += 1

        self.ep_reward += total_reward
        self.ep_cost += total_cost
        self.ep_comfort += total_comfort
        self.ep_energy += total_energy
        self.ep_comfort_violation_steps += comfort_violation_steps
        self.ep_super_peak_cost += super_peak_cost
        self.ep_super_peak_energy += super_peak_energy

        terminated = self.rl_step >= core.N_RL_STEPS_PER_EPISODE
        truncated = False

        obs = core.make_observation(self.payload)

        info = {
            "reward_design": "normalized_cost_comfort_super_peak",
            "rl_step": self.rl_step,
            "cost": total_cost,
            "normalized_cost": total_normalized_cost,
            "comfort": total_comfort,
            "normalized_comfort": total_normalized_comfort,
            "super_peak_cost": super_peak_cost,
            "super_peak_penalty": total_super_peak_cost_penalty,
            "energy_kWh": total_energy,
            "comfort_violation_steps": comfort_violation_steps,
            "mechanical_cooling_on": mapped["mechanical_cooling_on"],
            "fan_ratio": mapped["fan_ratio"],
            "tzmax_c": mapped["tzmax_c"],
            "tprocoo_c": mapped["tprocoo_c"],
        }

        if terminated:
            ep_summary = {
                "algo": self.algo_name,
                "episode": len(self.completed_episodes) + 1,
                "episode_reward": self.ep_reward,
                "reward_design": "normalized_cost_comfort_super_peak",
                "cost_ref_usd_per_15min": COST_REF_USD_PER_15MIN,
                "comfort_ref_K2": COMFORT_REF_K2,
                "cost_weight": COST_WEIGHT,
                "comfort_weight": COMFORT_WEIGHT,
                "super_peak_weight": SUPER_PEAK_WEIGHT,
                "occ_lower_C": core.OCC_LOWER_C,
                "occ_upper_C": core.OCC_UPPER_C,
                "tou_total_cost": self.ep_cost,
                "total_energy_kWh": self.ep_energy,
                "total_comfort_violation_K2": self.ep_comfort,
                "comfort_violation_hours": self.ep_comfort_violation_steps * core.BOPTEST_STEP / 3600.0,
                "super_peak_cost": self.ep_super_peak_cost,
                "super_peak_energy_kWh": self.ep_super_peak_energy,
                "avg_effective_price": self.ep_cost / self.ep_energy if self.ep_energy > 0 else np.nan,
            }

            self.completed_episodes.append(ep_summary)

            print(
                f"[{self.algo_name}] episode {ep_summary['episode']:02d} finished | "
                f"cost={ep_summary['tou_total_cost']:.2f}, "
                f"super_peak_cost={ep_summary['super_peak_cost']:.2f}, "
                f"energy={ep_summary['total_energy_kWh']:.2f}, "
                f"comfort={ep_summary['total_comfort_violation_K2']:.2f}, "
                f"vio_h={ep_summary['comfort_violation_hours']:.2f}, "
                f"reward={ep_summary['episode_reward']:.2f}"
            )

        return obs, float(total_reward), terminated, truncated, info


# ============================================================
# 7. Checkpoint callback
# ============================================================
class EpisodeCheckpointCallback(BaseCallback):
    def __init__(self, raw_env, save_every_episodes=5, verbose=1):
        super().__init__(verbose=verbose)
        self.raw_env = raw_env
        self.save_every_episodes = save_every_episodes
        self.next_save_episode = save_every_episodes

    def _on_step(self) -> bool:
        current_episodes = len(self.raw_env.completed_episodes)

        if current_episodes >= self.next_save_episode:
            ep = self.next_save_episode
            model_path = CHECKPOINT_DIR / f"{RUN_NAME}_checkpoint_ep{ep:03d}.zip"
            log_path = CHECKPOINT_DIR / f"{RUN_NAME}_checkpoint_ep{ep:03d}_episodes.csv"

            self.model.save(model_path)
            pd.DataFrame(self.raw_env.completed_episodes).to_csv(
                log_path,
                index=False,
                encoding="utf-8-sig",
            )

            print("\n====================================================")
            print(f"[CHECKPOINT] Saved 13-1 SAC super-peak model at episode {ep}")
            print(model_path)
            print(log_path)
            print("====================================================")

            self.next_save_episode += self.save_every_episodes

        return True


# ============================================================
# 8. Model creation / loading
# ============================================================
def choose_pretrained_model():
    if not LOAD_PRETRAINED_IF_EXISTS:
        return None, "scratch"

    for path in PRETRAINED_CANDIDATES:
        if path.exists():
            return path, path.name

    return None, "scratch"


def create_or_load_model(env):
    pretrained_path, source_name = choose_pretrained_model()

    if pretrained_path is not None:
        print("\n[INFO] Loading pretrained SAC model:")
        print("source:", source_name)
        print("path:", pretrained_path)

        model = core.SAC.load(
            pretrained_path,
            env=env,
            print_system_info=False,
        )

        model.learning_rate = 1e-4
        model.lr_schedule = lambda _: 1e-4
        reset_num_timesteps = False
    else:
        print("\n[INFO] No pretrained model found. Training SAC from scratch.")

        policy_kwargs = dict(net_arch=[128, 128, 64])
        model = core.SAC(
            "MlpPolicy",
            env,
            policy_kwargs=policy_kwargs,
            learning_rate=3e-4,
            buffer_size=100000,
            learning_starts=1000,
            batch_size=256,
            tau=0.005,
            gamma=0.995,
            train_freq=(1, "step"),
            gradient_steps=1,
            ent_coef="auto",
            use_sde=False,
            verbose=1,
            seed=core.SEED,
            device="cpu",
        )
        reset_num_timesteps = True

    return model, reset_num_timesteps


# ============================================================
# 9. Evaluation helper
# ============================================================
def evaluate_final_policy(model):
    print("\n====================================================")
    print("Evaluating deterministic 13-1 SAC super-peak policy")
    print("====================================================")

    core.OCC_LOWER_C = OCC_LOWER_C
    core.OCC_UPPER_C = OCC_UPPER_C
    core.UNOCC_LOWER_C = UNOCC_LOWER_C
    core.UNOCC_UPPER_C = UNOCC_UPPER_C
    core.COMFORT_WEIGHT = COMFORT_WEIGHT

    detail_df, summary = core.evaluate_model(
        model,
        "SAC_13_1_SUPER_PEAK",
        OUT_EVAL_DETAIL,
    )

    summary.update(
        {
            "reward_design": "normalized_cost_comfort_super_peak",
            "cost_ref_usd_per_15min": COST_REF_USD_PER_15MIN,
            "comfort_ref_K2": COMFORT_REF_K2,
            "cost_weight": COST_WEIGHT,
            "comfort_weight": COMFORT_WEIGHT,
            "super_peak_weight": SUPER_PEAK_WEIGHT,
        }
    )

    comparison = pd.DataFrame([summary])
    comparison.to_csv(OUT_COMPARISON, index=False, encoding="utf-8-sig")

    return detail_df, summary


# ============================================================
# 10. Main
# ============================================================
def main():
    print("\n====================================================")
    print("13-1 simple_hydronic TOU SAC super-peak 30ep training")
    print("====================================================")
    print("TESTCASE:", core.TESTCASE_NAME)
    print("START_TIME_S:", core.START_TIME_S)
    print("N_DAYS:", core.N_DAYS)
    print("BOPTEST_STEP:", core.BOPTEST_STEP)
    print("ACTION_REPEAT:", core.ACTION_REPEAT)
    print("N_RL_STEPS_PER_EPISODE:", core.N_RL_STEPS_PER_EPISODE)
    print("N_TRAIN_EPISODES:", TRAIN_EPISODES)
    print("TOTAL_TRAIN_TIMESTEPS:", core.TOTAL_TRAIN_TIMESTEPS)
    print("Reward = - cost_weight * cost/COST_REF")
    print("         - comfort_weight * comfort/COMFORT_REF")
    print("         - super_peak_weight * super_peak_cost/COST_REF")
    print("COST_REF_USD_PER_15MIN:", COST_REF_USD_PER_15MIN)
    print("COMFORT_REF_K2:", COMFORT_REF_K2)
    print("COST_WEIGHT:", COST_WEIGHT)
    print("COMFORT_WEIGHT:", COMFORT_WEIGHT)
    print("SUPER_PEAK_WEIGHT:", SUPER_PEAK_WEIGHT)
    print("SAVE_DIR:", SAVE_DIR)
    print("====================================================")

    reset_boptest_if_possible("13-1 SAC super-peak training")

    env = SuperPeakPenaltyHydronicEnv(
        algo_name="SAC_13_1_super_peak_train",
        training=True,
    )

    model, reset_num_timesteps = create_or_load_model(env)

    callback = EpisodeCheckpointCallback(
        raw_env=env,
        save_every_episodes=5,
        verbose=1,
    )

    model.learn(
        total_timesteps=core.TOTAL_TRAIN_TIMESTEPS,
        reset_num_timesteps=reset_num_timesteps,
        callback=callback,
    )

    model.save(MODEL_PATH)

    episode_df = pd.DataFrame(env.completed_episodes)
    episode_df.to_csv(OUT_EPISODES, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("Training finished.")
    print("Saved model:", MODEL_PATH)
    print("Saved episode log:", OUT_EPISODES)
    print("====================================================")

    if len(episode_df) > 0:
        print("\nLast 10 training episodes:")
        print(episode_df.tail(10).to_string(index=False))

    reset_boptest_if_possible("13-1 SAC super-peak deterministic evaluation")
    detail_df, summary = evaluate_final_policy(model)

    show_cols = [
        "algo",
        "tou_total_cost",
        "total_energy_kWh",
        "avg_effective_price",
        "super_peak_energy_kWh",
        "super_peak_cost",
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
        "reward_design",
        "cost_weight",
        "comfort_weight",
        "super_peak_weight",
    ]

    comparison = pd.DataFrame([summary])
    existing_cols = [c for c in show_cols if c in comparison.columns]

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 360)

    print("\nFinal 13-1 super-peak comparison:")
    print(comparison[existing_cols].to_string(index=False))

    print("\n====================================================")
    print("13-1 SUPER-PEAK SAC finished.")
    print("Saved files:")
    print(MODEL_PATH)
    print(OUT_EPISODES)
    print(OUT_EVAL_DETAIL)
    print(OUT_COMPARISON)
    print("Checkpoint directory:")
    print(CHECKPOINT_DIR)
    print("====================================================")


if __name__ == "__main__":
    main()
