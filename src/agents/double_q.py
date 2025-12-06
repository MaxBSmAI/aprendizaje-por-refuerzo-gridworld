"""
double_q.py

Implementación de Double Q-learning tabular y una función genérica
de entrenamiento para entornos de OpenAI Gym con espacios discretos
(observation_space.n y action_space.n), como GridWorld-v0.

Double Q-learning busca reducir el sesgo de sobreestimación de Q-learning
clásico utilizando dos tablas Q independientes (Q1 y Q2).

Este módulo será la base para:
    - Pregunta 3: Comparación Double Q-learning vs Q-learning
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict, Any

import numpy as np


@dataclass
class DoubleQConfig:
    """
    Hiperparámetros y opciones del entrenamiento Double Q-learning.
    """
    alpha: float = 0.1          # tasa de aprendizaje
    gamma: float = 0.99         # factor de descuento
    epsilon_start: float = 0.1  # epsilon inicial para ε-greedy
    epsilon_min: float = 0.01   # epsilon mínimo
    epsilon_decay: float = 0.995  # factor de decaimiento por episodio
    num_episodes: int = 500     # número de episodios de entrenamiento
    max_steps_per_episode: int = 200  # límite de pasos por episodio
    seed: Optional[int] = None  # semilla para reproducibilidad


class DoubleQLearningAgent:
    """
    Agente Double Q-learning tabular.

    Mantiene dos tablas:
        Q1[s, a], Q2[s, a]

    Para la política (acción ε-greedy), se usa:
        Q_total = Q1 + Q2

    Para la actualización, en cada transición se elige
    aleatoriamente actualizar Q1 o Q2:
        - Si se actualiza Q1:
            a* = argmax_a Q1(s', a)
            Q1(s, a) ← Q1(s, a) + α [ r + γ Q2(s', a*) - Q1(s, a) ]
        - Si se actualiza Q2:
            a* = argmax_a Q2(s', a)
            Q2(s, a) ← Q2(s, a) + α [ r + γ Q1(s', a*) - Q2(s, a) ]
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float,
        gamma: float,
        epsilon: float,
        epsilon_min: float,
        epsilon_decay: float,
        seed: Optional[int] = None,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions

        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Dos tablas Q independientes
        self.Q1 = np.zeros((n_states, n_actions), dtype=np.float64)
        self.Q2 = np.zeros((n_states, n_actions), dtype=np.float64)

        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Política ε-greedy basada en Q1 + Q2
    # ------------------------------------------------------------------
    def choose_action(self, state: int) -> int:
        """
        Selecciona una acción usando política ε-greedy sobre Q1 + Q2.
        """
        if self.rng.random() < self.epsilon:
            return self.rng.integers(self.n_actions)

        q_total = self.Q1[state] + self.Q2[state]
        return int(np.argmax(q_total))

    # ------------------------------------------------------------------
    # Actualización Double Q-learning
    # ------------------------------------------------------------------
    def update(self, s: int, a: int, r: float, s_next: int, done: bool) -> None:
        """
        Aplica la actualización de Double Q-learning, eligiendo
        aleatoriamente si se actualiza Q1 o Q2 en cada transición.
        """
        # Elegimos al azar qué tabla actualizar
        update_Q1 = self.rng.random() < 0.5

        if done:
            # Si el episodio terminó, el valor futuro es 0
            target = r
            if update_Q1:
                td_error = target - self.Q1[s, a]
                self.Q1[s, a] += self.alpha * td_error
            else:
                td_error = target - self.Q2[s, a]
                self.Q2[s, a] += self.alpha * td_error
            return

        if update_Q1:
            # Actualiza Q1 usando la política greedy de Q1 y el valor de Q2
            a_star = int(np.argmax(self.Q1[s_next]))
            target = r + self.gamma * self.Q2[s_next, a_star]
            td_error = target - self.Q1[s, a]
            self.Q1[s, a] += self.alpha * td_error
        else:
            # Actualiza Q2 usando la política greedy de Q2 y el valor de Q1
            a_star = int(np.argmax(self.Q2[s_next]))
            target = r + self.gamma * self.Q1[s_next, a_star]
            td_error = target - self.Q2[s, a]
            self.Q2[s, a] += self.alpha * td_error

    # ------------------------------------------------------------------
    def decay_epsilon(self) -> None:
        """
        Aplica decaimiento multiplicativo a epsilon,
        acotándolo por epsilon_min.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def reset_Q(self) -> None:
        """
        Reinicia las tablas Q1 y Q2 a ceros.
        """
        self.Q1.fill(0.0)
        self.Q2.fill(0.0)

    def get_Q_total(self) -> np.ndarray:
        """
        Devuelve Q_total = Q1 + Q2, útil para análisis y visualización.
        """
        return self.Q1 + self.Q2


# ----------------------------------------------------------------------
# Función de entrenamiento genérica
# ----------------------------------------------------------------------
def train_double_q_learning(
    env,
    config: DoubleQConfig,
) -> Tuple[DoubleQLearningAgent, List[float], Dict[str, Any]]:
    """
    Entrena un agente Double Q-learning en un entorno Gym discreto.

    Parámetros
    ----------
    env : gym.Env
        Entorno compatible con Gym (observation_space.n, action_space.n).
    config : DoubleQConfig
        Hiperparámetros y configuración del entrenamiento.

    Retorna
    -------
    agent : DoubleQLearningAgent
        Agente entrenado con las tablas Q1 y Q2 finales.
    rewards_per_episode : list[float]
        Recompensa total obtenida en cada episodio.
    info : dict
        Información adicional (por ejemplo, pasos por episodio).
    """
    # Fijamos semillas si corresponde
    if config.seed is not None:
        np.random.seed(config.seed)
        try:
            env.seed(config.seed)
        except AttributeError:
            pass

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    agent = DoubleQLearningAgent(
        n_states=n_states,
        n_actions=n_actions,
        alpha=config.alpha,
        gamma=config.gamma,
        epsilon=config.epsilon_start,
        epsilon_min=config.epsilon_min,
        epsilon_decay=config.epsilon_decay,
        seed=config.seed,
    )

    rewards_per_episode: List[float] = []
    steps_per_episode: List[int] = []

    for episode in range(config.num_episodes):
        state = env.reset()
        done = False
        total_reward = 0.0
        steps = 0

        for _ in range(config.max_steps_per_episode):
            steps += 1

            action = agent.choose_action(state)
            next_state, reward, done, _ = env.step(action)

            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            if done:
                break

        rewards_per_episode.append(total_reward)
        steps_per_episode.append(steps)

        agent.decay_epsilon()

    info = {
        "steps_per_episode": steps_per_episode,
        "final_epsilon": agent.epsilon,
    }

    return agent, rewards_per_episode, info


# ----------------------------------------------------------------------
# Ejemplo de uso directo (para pruebas rápidas)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import gym
    import gym_gridworld  # asegura registrar GridWorld-v0

    env = gym.make("GridWorld-v0")

    cfg = DoubleQConfig(
        alpha=0.1,
        gamma=0.99,
        epsilon_start=0.2,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        num_episodes=100,
        max_steps_per_episode=200,
        seed=7,
    )

    agent, rewards, info = train_double_q_learning(env, cfg)

    print("Entrenamiento Double Q-learning finalizado.")
    print(f"Epsilon final: {info['final_epsilon']:.4f}")
    print(f"Recompensa media últimas 10: {np.mean(rewards[-10:]):.2f}")
