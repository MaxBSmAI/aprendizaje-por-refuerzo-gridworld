"""
plotter.py

Funciones auxiliares para graficar curvas de aprendizaje
(recompensa por episodio, pasos por episodio, etc.)
y guardarlas en archivos PNG.

Usa exclusivamente matplotlib (sin seaborn) para mantener
las dependencias simples y compatibles con la tarea.
"""

from __future__ import annotations

from typing import List, Optional

import os
import numpy as np
import matplotlib.pyplot as plt


def _ensure_dir(path: str) -> None:
    """
    Crea la carpeta si no existe.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)


def moving_average(x: List[float], window: int = 10) -> np.ndarray:
    """
    Calcula un promedio móvil simple de una serie.

    Parámetros
    ----------
    x : list[float]
        Serie original.
    window : int
        Tamaño de la ventana para el promedio móvil.

    Retorna
    -------
    np.ndarray
        Serie suavizada. Si la ventana es mayor que el largo de x,
        se devuelve la serie original como array.
    """
    x_arr = np.asarray(x, dtype=float)
    if window <= 1 or window > len(x_arr):
        return x_arr

    kernel = np.ones(window) / window
    return np.convolve(x_arr, kernel, mode="valid")


def plot_single_curve(
    values: List[float],
    title: str,
    xlabel: str,
    ylabel: str,
    save_path: Optional[str] = None,
    smooth_window: int = 0,
) -> None:
    """
    Grafica una sola curva (opcionalmente suavizada) y la guarda en disco.

    Parámetros
    ----------
    values : list[float]
        Valores a graficar (por ejemplo, recompensa por episodio).
    title : str
        Título del gráfico.
    xlabel : str
        Etiqueta del eje X.
    ylabel : str
        Etiqueta del eje Y.
    save_path : str, opcional
        Ruta donde se guardará la imagen (PNG). Si es None,
        solo se muestra en pantalla.
    smooth_window : int
        Tamaño de ventana para promedio móvil. Si es 0 no se suaviza.
    """
    plt.figure(figsize=(8, 5))

    x = np.arange(len(values))
    y = np.asarray(values, dtype=float)

    plt.plot(x, y, label="Original", alpha=0.6)

    if smooth_window > 1:
        y_smooth = moving_average(values, window=smooth_window)
        x_smooth = np.arange(len(y_smooth))
        plt.plot(x_smooth, y_smooth, label=f"Prom. móvil (w={smooth_window})")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.legend()

    if save_path is not None:
        _ensure_dir(save_path)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()


def plot_two_curves(
    values_a: List[float],
    values_b: List[float],
    label_a: str,
    label_b: str,
    title: str,
    xlabel: str,
    ylabel: str,
    save_path: Optional[str] = None,
    smooth_window: int = 0,
) -> None:
    """
    Grafica dos curvas en el mismo gráfico (por ejemplo,
    Q-learning vs SARSA) y las guarda en disco.

    Parámetros
    ----------
    values_a : list[float]
        Primera serie (por ejemplo, recompensas Q-learning).
    values_b : list[float]
        Segunda serie (por ejemplo, recompensas SARSA).
    label_a : str
        Etiqueta de la primera serie.
    label_b : str
        Etiqueta de la segunda serie.
    title : str
        Título del gráfico.
    xlabel : str
        Etiqueta del eje X.
    ylabel : str
        Etiqueta del eje Y.
    save_path : str, opcional
        Ruta donde se guardará la imagen (PNG). Si es None,
        solo se muestra en pantalla.
    smooth_window : int
        Tamaño de ventana para promedio móvil (si 0, no suaviza).
    """
    plt.figure(figsize=(8, 5))

    x_a = np.arange(len(values_a))
    x_b = np.arange(len(values_b))

    plt.plot(x_a, values_a, label=f"{label_a} (original)", alpha=0.4)
    plt.plot(x_b, values_b, label=f"{label_b} (original)", alpha=0.4)

    if smooth_window > 1:
        y_a_smooth = moving_average(values_a, window=smooth_window)
        y_b_smooth = moving_average(values_b, window=smooth_window)

        x_a_s = np.arange(len(y_a_smooth))
        x_b_s = np.arange(len(y_b_smooth))

        plt.plot(x_a_s, y_a_smooth, label=f"{label_a} (suavizado)", linewidth=2.0)
        plt.plot(x_b_s, y_b_smooth, label=f"{label_b} (suavizado)", linewidth=2.0)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.legend()

    if save_path is not None:
        _ensure_dir(save_path)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()
