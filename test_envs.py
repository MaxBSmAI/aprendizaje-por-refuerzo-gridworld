import gym
import gym_gridworld   # ahora sí existirá

print("Entornos registrados que contienen 'GridWorld' o 'Foo':")

for spec in gym.envs.registry.all():
    if "Grid" in spec.id or "Foo" in spec.id:
        print(spec.id)
