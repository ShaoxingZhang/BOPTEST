from stable_baselines3 import PPO
from hvac_env import SimpleHVACEnv

env = SimpleHVACEnv()

model = PPO.load("ppo_hvac")

obs, _ = env.reset()

for i in range(24):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _, info = env.step(action)

    print(
        f"Step {i:02d} | "
        f"动作={action} | "
        f"室温={info['indoor_temp']:.2f} | "
        f"室外={info['outdoor_temp']:.2f} | "
        f"功率={info['power']} | "
        f"电价={info['price']} | "
        f"奖励={reward:.2f}"
    )

    if done:
        break