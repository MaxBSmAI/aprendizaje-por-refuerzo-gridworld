import gym
import gym_gridworld  # IMPORTANTE: registra GridWorld-v0

env = gym.make("GridWorld-v0", file_name="data/maps/map1.txt")
print("Estados:", env.observation_space.n)
print("Acciones:", env.action_space.n)
