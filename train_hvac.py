from stable_baselines3 import PPO
from boptest_env import BOPTESTHVACEnv

env = BOPTESTHVACEnv()

model = PPO("MlpPolicy", env, verbose=1)

model.learn(total_timesteps=5000)

model.save("ppo_boptest")

print("训练完成")