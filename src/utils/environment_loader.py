"""
environment_loader.py

Utilidad para cargar el entorno GridWorld-v0 usando un archivo de mapa.
Adaptado específicamente para la versión incluida en GridWorldEnvs.
Compatible con Python 3.8 (sin usar union types).
"""

import os
import gym
import gym_gridworld  # necesario para registrar GridWorld-v0
from typing import Optional


# Carpeta donde deben estar almacenados los mapas utilizados en los experimentos
MAPS_DIR = os.path.join("data", "maps")


def load_env(map_filename: str, seed: Optional[int] = None):
    """
    Carga el entorno GridWorld-v0 usando el archivo de mapa especificado.

    Parámetros
    ----------
    map_filename : str
        Nombre del archivo de mapa (por ejemplo, 'map1.txt').
    seed : int o None
        Semilla aleatoria opcional para reproducibilidad.

    Retorna
    -------
    env : gym.Env
        Entorno GridWorld inicializado correctamente.
    """

    # Ruta completa del archivo de mapa
    map_path = os.path.join(MAPS_DIR, map_filename)

    # -----------------------------------------
    # Validación del archivo de mapa
    # -----------------------------------------
    if not os.path.isfile(map_path):
        raise FileNotFoundError(
            f"[ERROR] El archivo de mapa no existe:\n  {map_path}\n"
            f"Asegúrate de copiar map1.txt y map2.txt dentro de: data/maps/"
        )

    print(f"[INFO] Cargando GridWorld-v0 con mapa: {map_path}")

    # -----------------------------------------
    # Creación del entorno
    # -----------------------------------------
    try:
        # Tu GridWorld.py define su __init__ como: def __init__(self, file_name="map1.txt", ...)
        env = gym.make("GridWorld-v0", file_name=map_path)
    except TypeError as e:
        raise TypeError(
            "[ERROR] El entorno GridWorld-v0 no acepta el argumento file_name.\n"
            "Revisa la firma del constructor en GridWorld.py.\n"
            f"Detalle: {e}"
        )

    # -----------------------------------------
    # Semilla opcional
    # -----------------------------------------
    if seed is not None:
        try:
            env.seed(seed)
        except Exception:
            print("[WARN] Este entorno no implementa env.seed(); se ignora la semilla.")

    return env
