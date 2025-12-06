"""
stochastic_wrapper.py

Wrapper para introducir estocasticidad en las acciones de un entorno
GridWorld-v0 (u otros entornos discretos de Gym).

Idea principal (tipo "slippery actions"):
    - El agente escoge una acción 'a'.
    - Con probabilidad (1 - slip_prob) se ejecuta 'a'.
    - Con probabilidad slip_prob se ejecuta una acción distinta,
      elegida al azar entre las restantes.

Esto permite estudiar el comportamiento de Q-learning y SARSA en un
entorno donde las transiciones no son completamente deterministas,
tal como se solicita en la Pregunta 2 de la tarea.
"""

from __future__ import annotations

from typing import Optional

import gym
from gym import ActionWrapper

from .environment_loader import load_env


class StochasticActionWrapper(ActionWrapper):
    """
    Wrapper que reemplaza la acción elegida por el agente con una acción
    aleatoria distinta con probabilidad slip_prob.

    Parámetros
    ----------
    env : gym.Env
        Entorno base (por ejemplo, GridWorld-v0).
    slip_prob : float
        Probabilidad de "resbalar" y ejecutar una acción distinta
        a la elegida por el agente. Debe estar en [0, 1].
    """

    def __init__(self, env: gym.Env, slip_prob: float = 0.2):
        assert 0.0 <= slip_prob <= 1.0, "slip_prob debe estar en [0,1]."
        super().__init__(env)
        self.slip_prob = slip_prob

    def action(self, action):
        """
        Modifica la acción elegida por el agente de forma estocástica.

        Si la acción es a:
            - con prob. (1 - slip_prob) se ejecuta a,
            - con prob. slip_prob se ejecuta una acción distinta.
        """
        if self.slip_prob <= 0.0:
            return action

        # Espacio de acciones discreto
        n_actions = self.env.action_space.n

        # Lanzamos moneda usando el generador de números aleatorios del wrapper
        # (self.np_random) para asegurarnos de que exista incluso si el entorno
        # base no define np_random explícitamente.
        if self.np_random.random_sample() < self.slip_prob:
            # Elegir una acción distinta de 'action'
            all_actions = list(range(n_actions))
            all_actions.remove(int(action))
            new_action = self.np_random.choice(all_actions)
            return new_action

        return action


def load_stochastic_env(
    map_filename: Optional[str] = None,
    slip_prob: float = 0.2,
    seed: Optional[int] = None,
) -> gym.Env:
    """
    Carga un entorno GridWorld-v0 (u otro configurable en load_env) y
    lo envuelve con StochasticActionWrapper para introducir transiciones
    estocásticas.

    Parámetros
    ----------
    map_filename : str, opcional
        Nombre del archivo de mapa dentro de data/maps/.
        Si es None, usa el mapa por defecto.
    slip_prob : float
        Probabilidad de "resbalar" y ejecutar una acción distinta
        a la elegida por el agente en cada paso.
    seed : int, opcional
        Semilla para reproducibilidad.

    Retorna
    -------
    env : gym.Env
        Entorno estocástico envuelto.
    """
    base_env = load_env(map_filename=map_filename or "map1.txt", seed=seed)
    env = StochasticActionWrapper(base_env, slip_prob=slip_prob)

    # Reaplicar semilla al wrapper si corresponde
    if seed is not None:
        try:
            env.seed(seed)
        except AttributeError:
            env.reset()

    return env


# Ejemplo rápido de uso
if __name__ == "__main__":
    import gym_gridworld  # asegura el registro de GridWorld-v0

    env = load_stochastic_env("map1.txt", slip_prob=0.3, seed=123)

    obs = env.reset()
    done = False
    total_reward = 0

    while not done:
        # Acción aleatoria solo para test
        a = env.action_space.sample()
        obs, r, done, info = env.step(a)
        total_reward += r

    print("Episodio de prueba completado. Recompensa total:", total_reward)
