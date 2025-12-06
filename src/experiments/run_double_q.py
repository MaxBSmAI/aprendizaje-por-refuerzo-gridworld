"""
run_double_q.py

Experimento para la Pregunta 3:
Comparación entre Q-learning y Double Q-learning en GridWorld (map1.txt),
incluyendo:

- Curva de aprendizaje (recompensa acumulada por episodio).
- Visualización de la política greedy.
- Mapa de valores V(s) para cada técnica.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np

# ---------------------------------------------------------------------
# Asegurar que podamos importar desde src/ (agents, utils, ...)
# ---------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent      # .../src/experiments
SRC_ROOT = THIS_DIR.parent                      # .../src

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# ---------------------------------------------------------------------
# Imports del proyecto
# ---------------------------------------------------------------------
from agents.q_learning import QLearningConfig, train_q_learning           # type: ignore
from agents.double_q import DoubleQConfig, train_double_q_learning        # type: ignore
from utils.environment_loader import load_env                             # type: ignore
from utils.plotter import plot_two_curves                                 # type: ignore
from utils.policy_visualization import (                                  # type: ignore
    plot_policy_on_grid,
    plot_value_heatmap,
)


def main() -> None:
    print("[INFO] Ejecutando experimento: Q-learning vs Double Q-learning")

    # -------------------------------------------------------------
    # CONFIGURACIÓN DE HIPERPARÁMETROS
    # -------------------------------------------------------------
    q_config = QLearningConfig()
    q_config.alpha = 0.1
    q_config.gamma = 0.99
    q_config.epsilon_start = 0.2
    q_config.epsilon_min = 0.01
    q_config.epsilon_decay = 0.995
    q_config.num_episodes = 500
    q_config.max_steps_per_episode = 200
    q_config.seed = 42

    dq_config = DoubleQConfig()
    dq_config.alpha = 0.1
    dq_config.gamma = 0.99
    dq_config.epsilon_start = 0.2
    dq_config.epsilon_min = 0.01
    dq_config.epsilon_decay = 0.995
    dq_config.num_episodes = 500
    dq_config.max_steps_per_episode = 200
    dq_config.seed = 999

    MAP_FILENAME = "map1.txt"

    # -------------------------------------------------------------
    # ENTRENAMIENTO EN MAP1 (Q-learning)
    # -------------------------------------------------------------
    print(f"[INFO] Cargando entorno para Q-learning con {MAP_FILENAME}")
    env_q = load_env(MAP_FILENAME, seed=q_config.seed)

    print("[INFO] Entrenando Q-learning ...")
    q_agent, q_rewards, q_info = train_q_learning(env_q, q_config)
    env_q.close()

    # -------------------------------------------------------------
    # ENTRENAMIENTO EN MAP1 (Double Q-learning)
    # -------------------------------------------------------------
    print(f"[INFO] Cargando entorno para Double Q-learning con {MAP_FILENAME}")
    env_dq = load_env(MAP_FILENAME, seed=dq_config.seed)

    print("[INFO] Entrenando Double Q-learning ...")
    dq_agent, dq_rewards, dq_info = train_double_q_learning(env_dq, dq_config)
    env_dq.close()

    # -------------------------------------------------------------
    # RESUMEN NUMÉRICO
    # -------------------------------------------------------------
    def last_mean(values: List[float], k: int = 20) -> float:
        if len(values) < k:
            return float(np.mean(values))
        return float(np.mean(values[-k:]))

    print("\n[RESULTADOS DOUBLE Q]")
    print(
        f"Q-learning        : recompensa media últimos 20 episodios = "
        f"{last_mean(q_rewards):.3f}"
    )
    print(
        f"Double Q-learning : recompensa media últimos 20 episodios = "
        f"{last_mean(dq_rewards):.3f}"
    )

    print(f"Q-learning  epsilon final = {q_info.get('final_epsilon', float('nan')):.4f}")
    print(f"Double Q    epsilon final = {dq_info.get('final_epsilon', float('nan')):.4f}")

    # -------------------------------------------------------------
    # CURVA DE APRENDIZAJE
    # -------------------------------------------------------------
    out_dir = Path("resultados") / "double_q"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path_curve = out_dir / "double_q_vs_qlearning_rewards.png"

    plot_two_curves(
        values_a=q_rewards,
        values_b=dq_rewards,
        label_a="Q-learning",
        label_b="Double Q-learning",
        title=f"Q-learning vs Double Q-learning ({MAP_FILENAME})",
        xlabel="Episodio",
        ylabel="Recompensa acumulada",
        save_path=str(out_path_curve),
        smooth_window=20,
    )

    print(f"[INFO] Gráfico de recompensas guardado en: {out_path_curve}")

    # -------------------------------------------------------------
    # VISUALIZACIÓN DE POLÍTICAS Y FUNCIONES DE VALOR
    # -------------------------------------------------------------
    print("[INFO] Generando visualizaciones de políticas y valores ...")
    env_vis = load_env(MAP_FILENAME, seed=0)  # entorno limpio solo para visualizar

    # --- Q-learning ---
    plot_policy_on_grid(
        env_vis,
        q_agent.Q,
        title="Política greedy Q-learning (map1)",
        save_path=str(out_dir / "policy_qlearning_map1.png"),
    )
    plot_value_heatmap(
        env_vis,
        q_agent.Q,
        title="V(s) Q-learning (map1)",
        save_path=str(out_dir / "value_qlearning_map1.png"),
    )

    # --- Double Q-learning ---
    # Usamos Q_total = Q1 + Q2 (método auxiliar del agente)
    try:
        Q_double = dq_agent.get_Q_total()
    except AttributeError:
        # Fallback por si no existe el método (sumar atributos Q1 y Q2)
        Q_double = dq_agent.Q1 + dq_agent.Q2

    plot_policy_on_grid(
        env_vis,
        Q_double,
        title="Política greedy Double Q-learning (map1)",
        save_path=str(out_dir / "policy_double_q_map1.png"),
    )
    plot_value_heatmap(
        env_vis,
        Q_double,
        title="V(s) Double Q-learning (map1)",
        save_path=str(out_dir / "value_double_q_map1.png"),
    )

    env_vis.close()
    print("[INFO] Visualizaciones de políticas y valores generadas.")


if __name__ == "__main__":
    main()
