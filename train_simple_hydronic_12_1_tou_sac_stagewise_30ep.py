#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_simple_hydronic_12_1_tou_sac_stagewise_30ep.py

SAC training for BOPTEST testcase:
    multizone_office_simple_hydronic

This script reuses the previously working core environment:
    train_simple_hydronic_9_3_tou_ppo_sac.py

Reason:
    Do NOT use boptest_env.BOPTESTEnv(testid=...)
    because your local BOPTESTEnv.__init__ does not accept keyword argument "testid".

Stage-wise reward:
    Stage 1: episodes 1-10
    Stage 2: episodes 11-20
    Stage 3: episodes 21-30

Reward:
    reward = - price_scale * TOU_electricity_cost
             - comfort_weight * comfort_violation

Observation:
    Base observation from core.make_observation()
    + optional historical base observations

Important:
    Future TOU price features are already included in core.make_observation().
    This script adds optional history features on top of that.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd

from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback

import train_simple_hydronic_9_3_tou_ppo_sac as core


# ============================================================
# 1. Basic settings
# ============================================================
SCRIPT_DIR = Path("/home/asus/rl_project")

RUN_NAME = "simple_hydronic_12_1_tou_sac_stagewise_30ep"

SAVE_DIR = SCRIPT_DIR / "models" / "train_simple_hydronic_12_1_tou_sac_stagewise_30ep"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = SAVE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

OUT_EPISODES = SAVE_DIR / f"{RUN_NAME}_train_episodes.csv"
OUT_EVAL_DETAIL = SAVE_DIR / f"{RUN_NAME}_eval_detail.csv"
OUT_COMPARISON = SAVE_DIR / f"{RUN_NAME}_comparison.csv"
MODEL_PATH = SAVE_DIR / f"{RUN_NAME}_model.zip"

# Use 30 full Jun-Aug episodes.
core.N_TRAIN_EPISODES = 30
core.TOTAL_TRAIN_TIMESTEPS = core.N_TRAIN_EPISODES * core.N_RL_STEPS_PER_EPISODE

# Optional history.
# If True, observation = current 17 base features + HISTORY_LEN previous base observations.
INCLUDE_HISTORY = True
HISTORY_LEN = 4

# Pretrained models trained with the old 17-dim observation cannot be loaded
# when INCLUDE_HISTORY=True, because observation shape changes.
LOAD_PRETRAINED_IF_EXISTS = False

PRETRAINED_CANDIDATES = [
    SCRIPT_DIR / "simple_hydronic_9_3D_tou_sac_50ep_model.zip",
    SCRIPT_DIR / "simple_hydronic_9_3C_tou_sac_stronger_comfort_model.zip",
    SCRIPT_DIR / "simple_hydronic_9_3B_tou_sac_only_model.zip",
]


# ============================================================
# 2. Stage-wise reward settings
# ============================================================
STAGES = [
    {
        "name": "stage_1_loose_comfort",
        "start_ep": 1,
        "end_ep": 10,
        "comfort_weight": 5.0,
        "price_scale": 0.5,
        "occ_t_min": 19.0,
        "occ_t_max": 27.0,
    },
    {
        "name": "stage_2_medium_comfort",
        "start_ep": 11,
        "end_ep": 20,
        "comfort_weight": 8.0,
        "price_scale": 0.75,
        "occ_t_min": 20.0,
        "occ_t_max": 26.5,
    },
    {
        "name": "stage_3_strict_comfort",
        "start_ep": 21,
        "end_ep": 30,
        "comfort_weight": 10.0,
        "price_scale": 1.0,
        "occ_t_min": 20.0,
        "occ_t_max": 26.0,
    },
]


# ============================================================
# 3. Reset helper
# ============================================================
def reset_boptest_if_possible(stage_name: str):
    """
    Reuse the helper from your previous scripts if available.
    Do not force Redis FLUSHALL here, because your shell already showed:
        no configuration file provided: not found
    """
    print(f"\n[INFO] Reset BOPTEST before {stage_name} if helper is available.")

    try:
        if core.base is not None and hasattr(core.base, "reset_boptest_services"):
            core.base.reset_boptest_services()
            time.sleep(10)
    except Exception as e:
        print("[WARN] reset_boptest_services failed:", e)

    if not core.wait_api_ready(timeout_s=120):
        raise RuntimeError("BOPTEST API is not ready.")


# ============================================================
# 4. Stage-wise environment
# ============================================================
class StagewiseHydronicTOUEnv(core.SimpleHydronicTOUEnv):
    """
    Extends the previously working SimpleHydronicTOUEnv.

    Main changes:
        1) reward uses dynamic price_scale and comfort_weight
        2) occupied comfort bounds can be changed by stage
        3) optional history features are appended to observation
    """

    def __init__(self, algo_name="SAC_12_1_train", training=True,
                 include_history=True, history_len=4):
        super().__init__(algo_name=algo_name, training=training)

        self.include_history = bool(include_history)
        self.history_len = int(history_len)

        self.price_scale = 1.0
        self.comfort_weight = 10.0
        self.stage_name = "default"

        self._base_obs_dim = int(self.observation_space.shape[0])
        self._history = []
        self._current_base_obs = None

        if self.include_history:
            obs_dim = self._base_obs_dim * (1 + self.history_len)
            self.observation_space = spaces.Box(
                low=-5.0,
                high=5.0,
                shape=(obs_dim,),
                dtype=np.float32,
            )

    def set_stage(self, stage: dict):
        """
        Update reward and occupied comfort bounds.

        Note:
            core.extract_state() uses core.get_comfort_bounds(),
            so we update core.OCC_LOWER_C and core.OCC_UPPER_C here.
        """
        self.stage_name = stage["name"]
        self.price_scale = float(stage["price_scale"])
        self.comfort_weight = float(stage["comfort_weight"])

        core.OCC_LOWER_C = float(stage["occ_t_min"])
        core.OCC_UPPER_C = float(stage["occ_t_max"])

        # Keep unoccupied range relaxed.
        core.UNOCC_LOWER_C = 18.0
        core.UNOCC_UPPER_C = 30.0

        # Keep this also for print compatibility.
        core.COMFORT_WEIGHT = self.comfort_weight

        print(
            f"\n[ENV] Set {self.stage_name}: "
            f"price_scale={self.price_scale}, "
            f"comfort_weight={self.comfort_weight}, "
            f"occupied_bounds=[{core.OCC_LOWER_C}, {core.OCC_UPPER_C}]"
        )

    def _empty_history(self):
        return [
            np.zeros(self._base_obs_dim, dtype=np.float32)
            for _ in range(self.history_len)
        ]

    def _get_augmented_obs(self, base_obs):
        base_obs = np.asarray(base_obs, dtype=np.float32)

        if not self.include_history:
            return base_obs

        if len(self._history) < self.history_len:
            pad = self._empty_history()[: self.history_len - len(self._history)]
            hist = pad + self._history
        else:
            hist = self._history[-self.history_len:]

        hist_flat = np.concatenate(hist).astype(np.float32)
        obs = np.concatenate([base_obs, hist_flat]).astype(np.float32)
        obs = np.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=-5.0)
        obs = np.clip(obs, -5.0, 5.0)

        return obs

    def _push_history(self, base_obs):
        if not self.include_history:
            return

        self._history.append(np.asarray(base_obs, dtype=np.float32))

        if len(self._history) > self.history_len:
            self._history = self._history[-self.history_len:]

    def reset(self, *, seed=None, options=None):
        base_obs, info = super().reset(seed=seed, options=options)

        self._history = []
        self._current_base_obs = np.asarray(base_obs, dtype=np.float32)

        obs = self._get_augmented_obs(self._current_base_obs)

        return obs, info

    def step(self, action):
        """
        Same physical control logic as core.SimpleHydronicTOUEnv.step(),
        but reward is changed to:

            - price_scale * step_cost
            - comfort_weight * comfort_violation
        """
        old_base_obs = self._current_base_obs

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

        last_state = None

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

            if step_comfort > 0:
                comfort_violation_steps += 1

            if st["tou_period"] == "super_peak":
                super_peak_cost += step_cost
                super_peak_energy += float(st["energy_kWh"])

            last_state = st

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

        base_obs = core.make_observation(self.payload)

        if old_base_obs is not None:
            self._push_history(old_base_obs)

        self._current_base_obs = np.asarray(base_obs, dtype=np.float32)
        obs = self._get_augmented_obs(self._current_base_obs)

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
                f"comfort={ep_summary['total_comfort_violation_K2']:.2f}, "
                f"vio_h={ep_summary['comfort_violation_hours']:.2f}, "
                f"reward={ep_summary['episode_reward']:.2f}"
            )

        return obs, float(total_reward), terminated, truncated, info


# ============================================================
# 5. Checkpoint callback
# ============================================================
class EpisodeCheckpointCallback(BaseCallback):
    """
    Save model and episode log every N completed episodes.
    """

    def __init__(self, raw_env, save_every_episodes=10, verbose=1):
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
# 6. Model helper
# ============================================================
def choose_pretrained_model():
    if INCLUDE_HISTORY and LOAD_PRETRAINED_IF_EXISTS:
        print(
            "[WARN] INCLUDE_HISTORY=True changes observation dimension. "
            "Old 17-dim pretrained models cannot be loaded safely."
        )
        return None, "scratch"

    if not LOAD_PRETRAINED_IF_EXISTS:
        return None, "scratch"

    for p in PRETRAINED_CANDIDATES:
        if p.exists():
            return p, p.name

    return None, "scratch"


def create_or_load_model(env):
    pretrained_path, source_name = choose_pretrained_model()

    if pretrained_path is not None:
        print("\n[INFO] Loading pretrained SAC model from:", source_name)
        print(pretrained_path)

        model = core.SAC.load(
            pretrained_path,
            env=env,
            print_system_info=False,
        )

        model.learning_rate = 1e-4
        model.lr_schedule = lambda _: 1e-4

        reset_num_timesteps = False

    else:
        print("\n[INFO] No pretrained model loaded. Training SAC from scratch.")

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
# 7. Evaluation
# ============================================================
def evaluate_stagewise_model(model, final_stage):
    print("\n====================================================")
    print("Evaluating final deterministic policy")
    print("====================================================")

    env = StagewiseHydronicTOUEnv(
        algo_name="SAC_12_1_eval",
        training=False,
        include_history=INCLUDE_HISTORY,
        history_len=HISTORY_LEN,
    )
    env.set_stage(final_stage)

    obs, _ = env.reset()

    rows = []

    for rl_i in range(core.N_RL_STEPS_PER_EPISODE):
        action, _ = model.predict(obs, deterministic=True)

        mapped = core.map_action(action)
        control_payload = core.build_control_payload(mapped)
        control_payload = core.filter_payload_by_inputs(control_payload, env.inputs_meta)

        for sub_i in range(core.ACTION_REPEAT):
            env.payload = core.advance_case(env.testid, control_payload)
            st = core.extract_state(env.payload)

            row = {
                "algo": "SAC_12_1",
                "stage_name": final_stage["name"],
                "rl_step": rl_i,
                "sub_step": sub_i,
                "boptest_step": rl_i * core.ACTION_REPEAT + sub_i,

                "mechanical_cooling_on": mapped["mechanical_cooling_on"],
                "fan_ratio": mapped["fan_ratio"],
                "tzmax_c": mapped["tzmax_c"],
                "tprocoo_c": mapped["tprocoo_c"],

                "raw_action_0_mech": mapped["raw_action_0_mech"],
                "raw_action_1_fan": mapped["raw_action_1_fan"],
                "raw_action_2_tzmax": mapped["raw_action_2_tzmax"],
                "raw_action_3_tprocoo": mapped["raw_action_3_tprocoo"],
            }
            row.update(st)
            rows.append(row)

        # Update augmented observation history manually.
        base_obs_new = core.make_observation(env.payload)

        if env._current_base_obs is not None:
            env._push_history(env._current_base_obs)

        env._current_base_obs = np.asarray(base_obs_new, dtype=np.float32)
        obs = env._get_augmented_obs(env._current_base_obs)

        if rl_i % 240 == 0 and len(rows) > 0:
            last = rows[-1]
            print(
                f"SAC_12_1 eval | "
                f"rl_step={rl_i:04d}, "
                f"time={last['time_s']:.0f}, "
                f"hour={last['hour_of_day']:.1f}, "
                f"price={last['tou_price_$_per_kWh']:.5f}, "
                f"period={last['tou_period']}, "
                f"TN={last['TZon_North_C']:.2f}, "
                f"TS={last['TZon_South_C']:.2f}, "
                f"P={last['total_hvac_power_W']:.1f}, "
                f"cost={last['step_electricity_cost_$']:.4f}"
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_EVAL_DETAIL, index=False, encoding="utf-8-sig")

    summary = core.summarize_eval_detail(df, "SAC_12_1")
    comparison = pd.DataFrame([summary])
    comparison.to_csv(OUT_COMPARISON, index=False, encoding="utf-8-sig")

    print("\nEvaluation summary:")
    print(pd.DataFrame([summary]).T)

    return df, summary


# ============================================================
# 8. Main
# ============================================================
def main():
    print("\n====================================================")
    print("12-1 simple_hydronic TOU SAC stage-wise training")
    print("====================================================")
    print("TESTCASE:", core.TESTCASE_NAME)
    print("START_TIME_S:", core.START_TIME_S)
    print("N_DAYS:", core.N_DAYS)
    print("BOPTEST_STEP:", core.BOPTEST_STEP)
    print("ACTION_REPEAT:", core.ACTION_REPEAT)
    print("N_RL_STEPS_PER_EPISODE:", core.N_RL_STEPS_PER_EPISODE)
    print("N_TRAIN_EPISODES:", core.N_TRAIN_EPISODES)
    print("TOTAL_TRAIN_TIMESTEPS:", core.TOTAL_TRAIN_TIMESTEPS)
    print("INCLUDE_HISTORY:", INCLUDE_HISTORY)
    print("HISTORY_LEN:", HISTORY_LEN)
    print("SAVE_DIR:", SAVE_DIR)
    print("====================================================")

    reset_boptest_if_possible("12-1 SAC stage-wise training")

    env = StagewiseHydronicTOUEnv(
        algo_name="SAC_12_1_train",
        training=True,
        include_history=INCLUDE_HISTORY,
        history_len=HISTORY_LEN,
    )

    model, reset_num_timesteps = create_or_load_model(env)

    callback = EpisodeCheckpointCallback(
        raw_env=env,
        save_every_episodes=10,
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

    # Restart before deterministic evaluation.
    reset_boptest_if_possible("12-1 SAC deterministic evaluation")

    final_stage = STAGES[-1]
    detail_df, summary = evaluate_stagewise_model(model, final_stage)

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

    print("\nFinal comparison:")
    print(comparison[show_cols].to_string(index=False))

    print("\n====================================================")
    print("12-1 finished.")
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