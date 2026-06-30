#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_simple_hydronic_12_2_tou_sac_stagewise_lowcost_30ep.py

Purpose:
    SAC stage-wise training for multizone_office_simple_hydronic,
    with a low-electricity-cost preference.

Based on:
    train_simple_hydronic_9_3_tou_ppo_sac.py

Important:
    Do NOT use boptest_env.BOPTESTEnv(testid=...)
    because your local BOPTESTEnv does not accept keyword argument "testid".

Reward:
    reward = - price_scale * TOU_electricity_cost
             - comfort_weight * comfort_violation

Low-cost stage design:
    Stage 1: ep01-10, price_scale=1.0, comfort_weight=6,  occupied comfort=20-26.5 C
    Stage 2: ep11-20, price_scale=1.0, comfort_weight=8,  occupied comfort=20-26.3 C
    Stage 3: ep21-30, price_scale=1.0, comfort_weight=10, occupied comfort=20-26.0 C

Reason:
    Compared with 12.1, this version keeps price_scale fixed at 1.0 from the beginning.
    It only gradually increases comfort pressure, so the policy should focus more on
    true TOU cost reduction and reduce stage-shift instability.

Observation:
    Use original 17-dimensional core observation.
    Future TOU price features are already included in core.make_observation().
    No extra history is appended, so old 9-3B / 9-3C / 9-3D SAC models can be loaded.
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

RUN_NAME = "simple_hydronic_12_2_tou_sac_stagewise_lowcost_30ep"

SAVE_DIR = SCRIPT_DIR / "models" / "train_simple_hydronic_12_2_tou_sac_stagewise_lowcost_30ep"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = SAVE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

OUT_EPISODES = SAVE_DIR / f"{RUN_NAME}_train_episodes.csv"
OUT_EVAL_DETAIL = SAVE_DIR / f"{RUN_NAME}_eval_detail.csv"
OUT_COMPARISON = SAVE_DIR / f"{RUN_NAME}_comparison.csv"
MODEL_PATH = SAVE_DIR / f"{RUN_NAME}_model.zip"


# ============================================================
# 2. Core training length
# ============================================================
core.N_TRAIN_EPISODES = 30
core.TOTAL_TRAIN_TIMESTEPS = core.N_TRAIN_EPISODES * core.N_RL_STEPS_PER_EPISODE


# ============================================================
# 3. Low-cost stage-wise reward design
# ============================================================
STAGES = [
    {
        "name": "stage_1_lowcost_loose_comfort",
        "start_ep": 1,
        "end_ep": 10,
        "price_scale": 1.0,
        "comfort_weight": 6.0,
        "occ_t_min": 20.0,
        "occ_t_max": 26.5,
    },
    {
        "name": "stage_2_lowcost_medium_comfort",
        "start_ep": 11,
        "end_ep": 20,
        "price_scale": 1.0,
        "comfort_weight": 8.0,
        "occ_t_min": 20.0,
        "occ_t_max": 26.3,
    },
    {
        "name": "stage_3_lowcost_final_comfort",
        "start_ep": 21,
        "end_ep": 30,
        "price_scale": 1.0,
        "comfort_weight": 10.0,
        "occ_t_min": 20.0,
        "occ_t_max": 26.0,
    },
]


# ============================================================
# 4. Pretrained model candidates
# ============================================================
# Prefer the best low-cost checkpoint first.
LOAD_PRETRAINED_IF_EXISTS = True

PRETRAINED_CANDIDATES = [
    # Best previous low-cost checkpoint if available.
    SCRIPT_DIR / "checkpoints_9_3D_sac_50ep" / "simple_hydronic_9_3D_sac_checkpoint_ep010.zip",

    # Fallbacks.
    SCRIPT_DIR / "simple_hydronic_9_3D_tou_sac_50ep_model.zip",
    SCRIPT_DIR / "simple_hydronic_9_3C_tou_sac_stronger_comfort_model.zip",
    SCRIPT_DIR / "simple_hydronic_9_3B_tou_sac_only_model.zip",
]


# ============================================================
# 5. BOPTEST reset helper
# ============================================================
def reset_boptest_if_possible(stage_name: str):
    """
    Robust BOPTEST reset / wait helper.

    Key idea:
    - If API is already ready, do not restart services.
    - If reset_boptest_services fails only because API is slow to recover,
      keep waiting instead of immediately raising an error.
    """
    print(f"\n[INFO] Check BOPTEST before {stage_name}.")

    # 1) 如果 API 已经是好的，不要重启，避免越重启越慢
    try:
        if core.wait_api_ready(timeout_s=20):
            print("[INFO] BOPTEST API is already ready. Skip service reset.")
            return
    except Exception as e:
        print("[WARN] Initial API check failed:", e)

    # 2) API 不 ready 时，再尝试调用旧 helper 重启服务
    print("[INFO] BOPTEST API not ready. Try reset helper if available.")

    try:
        if core.base is not None and hasattr(core.base, "reset_boptest_services"):
            core.base.reset_boptest_services()
            time.sleep(20)
    except Exception as e:
        # 这里不要直接失败，因为你的日志显示 reset 过程中服务其实已经启动了，
        # 只是 API 恢复慢。
        print("[WARN] reset_boptest_services failed or timed out:", e)
        print("[INFO] Continue waiting for BOPTEST API instead of exiting.")

    # 3) 重启后长时间等待，最多 10 分钟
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
# 6. Stage-wise low-cost environment
# ============================================================
class LowCostStagewiseHydronicEnv(core.SimpleHydronicTOUEnv):
    """
    Reuses physical action mapping and BOPTEST interaction from core.SimpleHydronicTOUEnv.

    Changes:
        - dynamic price_scale
        - dynamic comfort_weight
        - dynamic occupied comfort bounds
    """

    def __init__(self, algo_name="SAC_12_2_train", training=True):
        super().__init__(algo_name=algo_name, training=training)

        self.stage_name = "default"
        self.price_scale = 1.0
        self.comfort_weight = 10.0

    def set_stage(self, stage: dict):
        self.stage_name = stage["name"]
        self.price_scale = float(stage["price_scale"])
        self.comfort_weight = float(stage["comfort_weight"])

        core.OCC_LOWER_C = float(stage["occ_t_min"])
        core.OCC_UPPER_C = float(stage["occ_t_max"])

        core.UNOCC_LOWER_C = 18.0
        core.UNOCC_UPPER_C = 30.0

        core.COMFORT_WEIGHT = self.comfort_weight

        print(
            f"\n[ENV] Set {self.stage_name}: "
            f"price_scale={self.price_scale}, "
            f"comfort_weight={self.comfort_weight}, "
            f"occupied_bounds=[{core.OCC_LOWER_C}, {core.OCC_UPPER_C}], "
            f"unoccupied_bounds=[{core.UNOCC_LOWER_C}, {core.UNOCC_UPPER_C}]"
        )

    def step(self, action):
        """
        Same control mapping as core.SimpleHydronicTOUEnv.step(),
        but reward is changed to:

            reward = - price_scale * TOU_cost
                     - comfort_weight * comfort_violation
        """
        mapped = core.map_action(action)
        control_payload = core.build_control_payload(mapped)
        control_payload = core.filter_payload_by_inputs(control_payload, self.inputs_meta)

        total_reward = 0.0
        total_cost = 0.0
        total_scaled_cost = 0.0
        total_comfort = 0.0
        total_energy = 0.0
        comfort_violation_steps = 0
        super_peak_cost = 0.0
        super_peak_energy = 0.0

        for _ in range(core.ACTION_REPEAT):
            self.payload = core.advance_case(self.testid, control_payload)
            st = core.extract_state(self.payload)

            step_cost = float(st["step_electricity_cost_$"])
            step_scaled_cost = self.price_scale * step_cost
            step_comfort = float(st["comfort_violation_K2"])

            step_reward = -step_scaled_cost - self.comfort_weight * step_comfort

            total_reward += step_reward
            total_cost += step_cost
            total_scaled_cost += step_scaled_cost
            total_comfort += step_comfort
            total_energy += float(st["energy_kWh"])

            if step_comfort > 0.0:
                comfort_violation_steps += 1

            if st["tou_period"] == "super_peak":
                super_peak_cost += step_cost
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
            "stage_name": self.stage_name,
            "rl_step": self.rl_step,
            "cost": total_cost,
            "scaled_cost": total_scaled_cost,
            "comfort": total_comfort,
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
                "stage_name": self.stage_name,
                "episode": len(self.completed_episodes) + 1,
                "episode_reward": self.ep_reward,

                "tou_total_cost": self.ep_cost,
                "scaled_tou_total_cost": self.ep_cost * self.price_scale,
                "price_scale": self.price_scale,

                "comfort_weight": self.comfort_weight,
                "occ_lower_C": core.OCC_LOWER_C,
                "occ_upper_C": core.OCC_UPPER_C,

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
                f"stage={self.stage_name}, "
                f"cost={ep_summary['tou_total_cost']:.2f}, "
                f"energy={ep_summary['total_energy_kWh']:.2f}, "
                f"super_peak_energy={ep_summary['super_peak_energy_kWh']:.2f}, "
                f"comfort={ep_summary['total_comfort_violation_K2']:.2f}, "
                f"vio_h={ep_summary['comfort_violation_hours']:.2f}, "
                f"reward={ep_summary['episode_reward']:.2f}"
            )

        return obs, float(total_reward), terminated, truncated, info


# ============================================================
# 7. Checkpoint callback
# ============================================================
class EpisodeCheckpointCallback(BaseCallback):
    """
    Save SAC model and episode log every N episodes.
    """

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

            episode_df = pd.DataFrame(self.raw_env.completed_episodes)
            episode_df.to_csv(log_path, index=False, encoding="utf-8-sig")

            print("\n====================================================")
            print(f"[CHECKPOINT] Saved at episode {ep}")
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

    for p in PRETRAINED_CANDIDATES:
        if p.exists():
            return p, p.name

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

        # Conservative fine-tuning to reduce policy drift.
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
    """
    Evaluate deterministic policy under final comfort boundary:
        occupied: 20-26 C
        unoccupied: 18-30 C
    """
    print("\n====================================================")
    print("Evaluating deterministic final policy")
    print("====================================================")

    final_stage = STAGES[-1]

    core.OCC_LOWER_C = final_stage["occ_t_min"]
    core.OCC_UPPER_C = final_stage["occ_t_max"]
    core.UNOCC_LOWER_C = 18.0
    core.UNOCC_UPPER_C = 30.0
    core.COMFORT_WEIGHT = final_stage["comfort_weight"]

    detail_df, summary = core.evaluate_model(
        model,
        "SAC_12_2_LOW_COST",
        OUT_EVAL_DETAIL,
    )

    comparison = pd.DataFrame([summary])
    comparison.to_csv(OUT_COMPARISON, index=False, encoding="utf-8-sig")

    return detail_df, summary


# ============================================================
# 10. Main
# ============================================================
def main():
    print("\n====================================================")
    print("12-2 simple_hydronic TOU SAC stage-wise LOW-COST training")
    print("====================================================")
    print("TESTCASE:", core.TESTCASE_NAME)
    print("START_TIME_S:", core.START_TIME_S)
    print("N_DAYS:", core.N_DAYS)
    print("BOPTEST_STEP:", core.BOPTEST_STEP)
    print("ACTION_REPEAT:", core.ACTION_REPEAT)
    print("N_RL_STEPS_PER_EPISODE:", core.N_RL_STEPS_PER_EPISODE)
    print("N_TRAIN_EPISODES:", core.N_TRAIN_EPISODES)
    print("TOTAL_TRAIN_TIMESTEPS:", core.TOTAL_TRAIN_TIMESTEPS)
    print("LOW-COST reward design:")
    for s in STAGES:
        print(
            f"  {s['name']}: ep{s['start_ep']:02d}-{s['end_ep']:02d}, "
            f"price_scale={s['price_scale']}, "
            f"comfort_weight={s['comfort_weight']}, "
            f"occupied=[{s['occ_t_min']}, {s['occ_t_max']}]"
        )
    print("SAVE_DIR:", SAVE_DIR)
    print("====================================================")

    reset_boptest_if_possible("12-2 SAC low-cost stage-wise training")

    env = LowCostStagewiseHydronicEnv(
        algo_name="SAC_12_2_lowcost_train",
        training=True,
    )

    model, reset_num_timesteps = create_or_load_model(env)

    callback = EpisodeCheckpointCallback(
        raw_env=env,
        save_every_episodes=5,
        verbose=1,
    )

    first_learn_call = True

    for stage in STAGES:
        env.set_stage(stage)

        n_episodes = int(stage["end_ep"] - stage["start_ep"] + 1)
        stage_timesteps = n_episodes * core.N_RL_STEPS_PER_EPISODE

        print("\n====================================================")
        print(
            f"Training {stage['name']} | "
            f"episodes {stage['start_ep']}-{stage['end_ep']} | "
            f"timesteps={stage_timesteps}"
        )
        print("====================================================")

        model.learn(
            total_timesteps=stage_timesteps,
            reset_num_timesteps=reset_num_timesteps if first_learn_call else False,
            callback=callback,
        )

        first_learn_call = False

        episode_df = pd.DataFrame(env.completed_episodes)
        episode_df.to_csv(OUT_EPISODES, index=False, encoding="utf-8-sig")

        print(f"\n[INFO] Saved current episode log: {OUT_EPISODES}")

    model.save(MODEL_PATH)

    episode_df = pd.DataFrame(env.completed_episodes)
    episode_df.to_csv(OUT_EPISODES, index=False, encoding="utf-8-sig")

    print("\n====================================================")
    print("Training finished.")
    print("Saved model:", MODEL_PATH)
    print("Saved episode log:", OUT_EPISODES)
    print("====================================================")

    print("\nLast 10 training episodes:")
    if len(episode_df) > 0:
        print(episode_df.tail(10).to_string(index=False))

    reset_boptest_if_possible("12-2 SAC low-cost deterministic evaluation")

    detail_df, summary = evaluate_final_policy(model)

    show_cols = [
        "algo",
        "tou_total_cost",
        "total_energy_kWh",
        "avg_effective_price",
        "off_peak_energy_kWh",
        "peak_energy_kWh",
        "super_peak_energy_kWh",
        "off_peak_cost",
        "peak_cost",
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
    ]

    comparison = pd.DataFrame([summary])

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 360)

    print("\nFinal low-cost comparison:")
    print(comparison[show_cols].to_string(index=False))

    print("\n====================================================")
    print("12-2 LOW-COST finished.")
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