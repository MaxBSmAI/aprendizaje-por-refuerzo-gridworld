"""
policy_visualization.py

Utilidades para visualizar gráficamente el comportamiento de los
algoritmos tabulares (Q-learning, SARSA, Double Q, TD(λ)) en el
entorno GridWorld.

- A partir de una tabla Q (n_states x n_actions), construimos la
  política greedy.
- Dibujamos el mapa (paredes, bombas, metas) y, sobre él, una flecha
  que indica la acción greedy en cada celda.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import gym


# Convención de acciones en GridWorld
UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3


def _get_unwrapped_grid(env: gym.Env):
    """
    Devuelve el entorno base (sin wrappers) y sus dimensiones (m, n).
    """
    base = env.unwrapped
    n = getattr(base, "n")
    m = getattr(base, "m")
    return base, m, n


def greedy_policy_from_q(Q: np.ndarray) -> np.ndarray:
    """
    Calcula la política greedy a partir de una tabla Q.
    """
    return np.argmax(Q, axis=1).astype(int)


def value_function_from_q(Q: np.ndarray) -> np.ndarray:
    """
    V(s) = max_a Q(s,a)
    """
    return np.max(Q, axis=1)


def plot_policy_on_grid(
    env: gym.Env,
    Q: np.ndarray,
    title: str = "Política greedy",
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """
    Dibuja el mapa de GridWorld y sobre él la política greedy inducida
    por la tabla Q.
    """
    base, m, n = _get_unwrapped_grid(env)
    n_states, n_actions = Q.shape
    assert n_states == m * n, "Dimensiones de Q no coinciden con el mapa."

    policy = greedy_policy_from_q(Q)

    # Fondo tipo render: verde claro
    grid = np.ones((m, n, 3), dtype=float)
    grid[:] = np.array([0.8, 1.0, 0.8])

    # Paredes, metas y bombas
    for s in base.walls:
        r, c = divmod(s, n)
        grid[r, c] = np.array([0.0, 0.0, 0.0])  # negro
    for s in base.goals:
        r, c = divmod(s, n)
        grid[r, c] = np.array([1.0, 0.3, 0.3])  # rojo
    for s in base.bombs:
        r, c = divmod(s, n)
        grid[r, c] = np.array([1.0, 1.0, 0.4])  # amarillo

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(grid, origin="upper")

    # Cuadrícula
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, m, 1), minor=True)
    ax.grid(which="minor", color="gray", linewidth=0.5)
    ax.set_xticks([])
    ax.set_yticks([])

    arrow_dict = {UP: "^", RIGHT: ">", DOWN: "v", LEFT: "<"}

    for s in range(n_states):
        if s in base.walls:
            continue
        r, c = divmod(s, n)
        a = policy[s]
        arrow = arrow_dict.get(a, ".")

        color = "k"
        if s in base.goals:
            color = "white"
        elif s in base.bombs:
            color = "black"

        ax.text(
            c,
            r,
            arrow,
            ha="center",
            va="center",
            fontsize=12,
            color=color,
            fontweight="bold",
        )

    ax.set_title(title)

    if save_path is not None:
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        print(f"[INFO] Política guardada en: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_value_heatmap(
    env: gym.Env,
    Q: np.ndarray,
    title: str = "Función de valor V(s)",
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """
    Dibuja un mapa de calor de V(s) = max_a Q(s,a) sobre el GridWorld.
    """
    base, m, n = _get_unwrapped_grid(env)
    n_states, _ = Q.shape
    assert n_states == m * n, "Dimensiones de Q no coinciden con el mapa."

    V = value_function_from_q(Q)
    V_grid = V.reshape(m, n)

    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(V_grid, origin="upper", cmap="viridis")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="V(s)")

    if save_path is not None:
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        print(f"[INFO] Mapa de valor guardado en: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)
