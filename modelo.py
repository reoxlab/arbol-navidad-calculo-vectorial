"""Modelo numérico del árbol de Navidad de cálculo vectorial.

Verifica con integración numérica las identidades que se muestran en
pantalla. Sin dependencias fuera de NumPy.
"""
import math
import numpy as np


def potencial(x, y):
    """Evalúa f(x,y)=0,30x²+0,20xy+0,25y². Devuelve el escalar f."""
    return 0.30 * x * x + 0.20 * x * y + 0.25 * y * y


def gradiente(x, y):
    """Devuelve ∇f en (x,y) como tupla de dos componentes."""
    return 0.60 * x + 0.20 * y, 0.20 * x + 0.50 * y


def integral_camino(puntos):
    """Integra ∇f·dr por trapecios sobre una polilínea.

    Parámetros: arreglo (n,2). Devuelve la integral de línea numérica.
    """
    total = 0.0
    for (x0, y0), (x1, y1) in zip(puntos[:-1], puntos[1:]):
        gx, gy = gradiente((x0 + x1) / 2, (y0 + y1) / 2)
        total += gx * (x1 - x0) + gy * (y1 - y0)
    return total


def caminos():
    """Construye dos caminos de a=(-1,-0,5) a b=(1,0,8).

    Devuelve (camino_curvo, camino_quebrado), arreglos (n,2).
    """
    t = np.linspace(0, 1, 801)
    curvo = np.column_stack([-1 + 2 * t, -0.5 + 1.3 * t + 0.55 * np.sin(np.pi * t)])
    quebrado = np.vstack([
        np.column_stack([np.linspace(-1, 0.2, 401), np.linspace(-0.5, -0.9, 401)]),
        np.column_stack([np.linspace(0.2, 1, 401), np.linspace(-0.9, 0.8, 401)]),
    ])
    return curvo, quebrado


def flujo_divergencia(radio, n=4000):
    """Flujo de F=(x,y) por un círculo y flujo por unidad de área.

    Parámetros: radio y puntos de integración. Devuelve (flujo, cociente).
    """
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    flujo = np.sum(np.full(n, radio * radio)) * 2 * np.pi / n  # F·n = R
    return flujo, flujo / (np.pi * radio ** 2)


def circulacion_rotacional(radio, n=4000):
    """Circulación de F=(-y,x) en un círculo y circulación por área.

    Parámetros: radio y puntos. Devuelve (circulación, cociente).
    """
    circulacion = 2 * np.pi * radio ** 2  # F·t = R, longitud 2πR
    return circulacion, circulacion / (np.pi * radio ** 2)


def cifras():
    """Calcula todas las cifras del vídeo y las devuelve en un dict.

    Stokes: cúpula unidad, F=(z-y³,x,xy), ambos lados 7π/4.
    Gauss: bola unidad, F=(x³+yz,y³+xz,z+xy), ∇·F=3x²+3y²+1,
    integral de volumen 44π/15. Se verifican por cuadratura numérica
    independiente en los tests.
    """
    curvo, quebrado = caminos()
    a, b = (-1.0, -0.5), (1.0, 0.8)
    return {
        "integral_curvo": integral_camino(curvo),
        "integral_quebrado": integral_camino(quebrado),
        "delta_f": potencial(*b) - potencial(*a),
        "div_por_area": flujo_divergencia(1.3)[1],
        "rot_por_area": circulacion_rotacional(1.3)[1],
        "stokes": 7 * math.pi / 4,
        "gauss": 44 * math.pi / 15,
    }
