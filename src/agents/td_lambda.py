"""
td_lambda.py

Implementación de TD(λ) tabular para:

    - SARSA(λ): método on-policy con trazas de elegibilidad.
    - Watkins Q(λ): variante off-policy de Q-learning con trazas.

Pensado para entornos de OpenAI Gym con espacios discretos
(observation_space.n y action_space.n), como GridWorld-v0.

Se proporcionan:
    - TDLambdaConfig: configuración de hiperparámetros.
    - SarsaLambdaAgent + train_sarsa_lambda(...)
    - WatkinsQLambdaAgent + train_q_lambda(...)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any

import numpy as np


# ================================================================
# CONFIGURACIÓN COMÚN
# ================================================================

@dataclass
class TDLambdaConfig:
    """
    Hiperparámetros para SARSA(λ) y Q(λ).

    alpha: tasa de aprendizaje.
    gamma: factor de descuento.
    lam  : parámetro λ de las trazas de elegibilidad.
    """
    alpha: float = 0.1
    gamma: float = 0.99
    lam: float = 0.9
    epsilon_start: float = 0.1
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.995
    num_episodes: int = 500
    max_steps_per_episode: int = 200
    seed: Optional[int] = None


# ================================================================
# SARSA(λ) AGENTE
# ================================================================

class SarsaLambdaAgent:
    """
    Agente SARSA(λ) tabular con trazas de elegibilidad.

    Actualización (trazas de reemplazo):

        δ_t = r_{t+1} + γ Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t)

        e_t(s, a) = {
            1                    si (s, a) = (s_t, a_t)
            γ λ e_{t-1}(s, a)    en caso contrario
        }

        Q(s, a) ← Q(s, a) + α δ_t e_t(s, a)

    Esta implementación usa trazas de reemplazo (replacing traces),
    adecuadas para problemas tabulares como GridWorld.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float,
        gamma: float,
        lam: float,
        epsilon: float,
        epsilon_min: float,
        epsilon_decay: float,
        seed: Optional[int] = None,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions

        self.alpha = alpha
        self.gamma = gamma
        self.lam = lam

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)

        # Trazas de elegibilidad
        self.E = np.zeros_like(self.Q)

        self.rng = np.random.default_rng(seed)

    # --------------------------------------------------------------
    def reset_traces(self) -> None:
        """Reinicia las trazas de elegibilidad a cero."""
        self.E.fill(0.0)

    def reset_Q(self) -> None:
        """Reinicia la tabla Q a cero."""
        self.Q.fill(0.0)

    # --------------------------------------------------------------
    def choose_action(self, state: int) -> int:
        """
        Selecciona una acción usando política ε-greedy.
        """
        if self.rng.random() < self.epsilon:
            return self.rng.integers(self.n_actions)
        return int(np.argmax(self.Q[state]))

    # --------------------------------------------------------------
    def update(
        self,
        s: int,
        a: int,
        r: float,
        s_next: int,
        a_next: int,
        done: bool,
    ) -> None:
        """
        Actualización SARSA(λ) con trazas de reemplazo.
        """
        # Valor Q futuro
        next_q = 0.0 if done else self.Q[s_next, a_next]

        # Error TD
        td_target = r + self.gamma * next_q
        td_error = td_target - self.Q[s, a]

        # Decaimiento de todas las trazas
        self.E *= self.gamma * self.lam

        # Trazas de reemplazo para (s, a) actual
        self.E[s, a] = 1.0

        # Actualización de TODOS los pares (s, a)
        self.Q += self.alpha * td_error * self.E

    # --------------------------------------------------------------
    def decay_epsilon(self) -> None:
        """
        Decae epsilon de forma multiplicativa, acotando en epsilon_min.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# ================================================================
# WATKINS Q(λ) AGENTE (OFF-POLICY)
# ================================================================

class WatkinsQLambdaAgent:
    """
    Agente Watkins Q(λ) tabular con trazas de elegibilidad.

    Off-policy Q(λ) (versión de Watkins):

        δ_t = r_{t+1} + γ max_a' Q(s_{t+1}, a') - Q(s_t, a_t)

        e_t(s, a) = {
            1                    si (s, a) = (s_t, a_t)
            γ λ e_{t-1}(s, a)    en caso contrario
        }

    Si la acción seleccionada en s_{t+1} NO es greedy (respecto a Q),
    las trazas se reinician a cero después de la actualización.

    Esto permite mantener la corrección off-policy al usar una
    política de comportamiento ε-greedy.
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float,
        gamma: float,
        lam: float,
        epsilon: float,
        epsilon_min: float,
        epsilon_decay: float,
        seed: Optional[int] = None,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions

        self.alpha = alpha
        self.gamma = gamma
        self.lam = lam

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)

        # Trazas de elegibilidad
        self.E = np.zeros_like(self.Q)

        self.rng = np.random.default_rng(seed)

    # --------------------------------------------------------------
    def reset_traces(self) -> None:
        """Reinicia las trazas de elegibilidad a cero."""
        self.E.fill(0.0)

    def reset_Q(self) -> None:
        """Reinicia la tabla Q a cero."""
        self.Q.fill(0.0)

    # --------------------------------------------------------------
    def choose_action(self, state: int) -> int:
        """
        Política ε-greedy basada en Q.
        """
        if self.rng.random() < self.epsilon:
            return self.rng.integers(self.n_actions)
        return int(np.argmax(self.Q[state]))

    # --------------------------------------------------------------
    def update(
        self,
        s: int,
        a: int,
        r: float,
        s_next: int,
        a_next: int,
        done: bool,
    ) -> None:
        """
        Actualización Watkins Q(λ).

        Se necesita a_next (acción elegida por la política de comportamiento)
        para decidir si se reinician las trazas.
        """
        # max_a' Q(s', a') para el objetivo
        if done:
            max_next_q = 0.0
        else:
            max_next_q = np.max(self.Q[s_next])

        # Error TD
        td_target = r + self.gamma * max_next_q
        td_error = td_target - self.Q[s, a]

        # Decaimiento de trazas
        self.E *= self.gamma * self.lam

        # Trazas de reemplazo
        self.E[s, a] = 1.0

        # Actualización de TODOS los pares (s, a)
        self.Q += self.alpha * td_error * self.E

        # Si la acción ejecutada en s_next NO es greedy, reseteamos trazas
        if not done:
            greedy_action = int(np.argmax(self.Q[s_next]))
            if a_next != greedy_action:
                self.E.fill(0.0)

    # --------------------------------------------------------------
    def decay_epsilon(self) -> None:
        """
        Decae epsilon de forma multiplicativa.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# ================================================================
# ENTRENAMIENTO: SARSA(λ)
# ================================================================

def train_sarsa_lambda(
    env,
    config: TDLambdaConfig,
) -> Tuple[SarsaLambdaAgent, List[float], Dict[str, Any]]:
    """
    Entrena un agente SARSA(λ) en un entorno Gym discreto.

    Retorna:
        - agente entrenado,
        - lista de recompensas por episodio,
        - info adicional (pasos, epsilon final).
    """
    if config.seed is not None:
        np.random.seed(config.seed)
        try:
            env.seed(config.seed)
        except AttributeError:
            pass

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    agent = SarsaLambdaAgent(
        n_states=n_states,
        n_actions=n_actions,
        alpha=config.alpha,
        gamma=config.gamma,
        lam=config.lam,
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

        # Reiniciamos trazas al inicio de cada episodio
        agent.reset_traces()

        # Primera acción según política SARSA on-policy
        action = agent.choose_action(state)

        for _ in range(config.max_steps_per_episode):
            steps += 1

            next_state, reward, done, _ = env.step(action)
            total_reward += reward

            # Siguiente acción (on-policy)
            next_action = agent.choose_action(next_state) if not done else 0

            # Actualización SARSA(λ)
            agent.update(state, action, reward, next_state, next_action, done)

            state = next_state
            action = next_action

            if done:
                break

        rewards_per_episode.append(total_reward)
        steps_per_episode.append(steps)

        # Decaimiento de epsilon episodio a episodio
        agent.decay_epsilon()

    info = {
        "steps_per_episode": steps_per_episode,
        "final_epsilon": agent.epsilon,
    }

    return agent, rewards_per_episode, info


# ================================================================
# ENTRENAMIENTO: WATKINS Q(λ)
# ================================================================

def train_q_lambda(
    env,
    config: TDLambdaConfig,
) -> Tuple[WatkinsQLambdaAgent, List[float], Dict[str, Any]]:
    """
    Entrena un agente Watkins Q(λ) en un entorno Gym discreto.

    Retorna:
        - agente entrenado,
        - lista de recompensas por episodio,
        - info adicional (pasos, epsilon final).
    """
    if config.seed is not None:
        np.random.seed(config.seed)
        try:
            env.seed(config.seed)
        except AttributeError:
            pass

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    agent = WatkinsQLambdaAgent(
        n_states=n_states,
        n_actions=n_actions,
        alpha=config.alpha,
        gamma=config.gamma,
        lam=config.lam,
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

        # Reiniciamos trazas al inicio del episodio
        agent.reset_traces()

        # Acción inicial (política de comportamiento ε-greedy)
        action = agent.choose_action(state)

        for _ in range(config.max_steps_per_episode):
            steps += 1

            next_state, reward, done, _ = env.step(action)
            total_reward += reward

            # Acción siguiente según política de comportamiento
            next_action = agent.choose_action(next_state) if not done else 0

            # Actualización Watkins Q(λ)
            agent.update(state, action, reward, next_state, next_action, done)

            state = next_state
            action = next_action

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


# ================================================================
# EJEMPLOS RÁPIDOS
# ================================================================
if __name__ == "__main__":
    import gym
    import gym_gridworld  # registra GridWorld-v0

    env = gym.make("GridWorld-v0")

    cfg = TDLambdaConfig(
        alpha=0.1,
        gamma=0.99,
        lam=0.9,
        epsilon_start=0.2,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        num_episodes=100,
        max_steps_per_episode=200,
        seed=7,
    )

    print("Probando SARSA(λ) ...")
    s_agent, s_rewards, s_info = train_sarsa_lambda(env, cfg)
    print("Recompensa media últimas 10 (SARSA λ):", np.mean(s_rewards[-10:]))

    print("Probando Watkins Q(λ) ...")
    q_agent, q_rewards, q_info = train_q_lambda(env, cfg)
    print("Recompensa media últimas 10 (Q λ):", np.mean(q_rewards[-10:]))
