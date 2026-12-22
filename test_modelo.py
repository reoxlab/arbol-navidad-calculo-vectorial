"""Pruebas del modelo: cada identidad de pantalla, verificada."""
import math
import numpy as np
from modelo import cifras


def test_gradiente_camino_independiente():
    """Ambos caminos dan f(b)-f(a) con error menor que 1e-4."""
    c = cifras()
    assert abs(c["integral_curvo"] - c["delta_f"]) < 1e-4
    assert abs(c["integral_quebrado"] - c["delta_f"]) < 1e-4


def test_divergencia_y_rotacional():
    """Flujo y circulación por unidad de área valen 2,000."""
    c = cifras()
    assert abs(c["div_por_area"] - 2.0) < 1e-9
    assert abs(c["rot_por_area"] - 2.0) < 1e-9


def test_stokes_cuadratura():
    """Circulación en el borde de la cúpula = 7π/4 por cuadratura.

    Borde: z=0, x=cos t, y=sin t, F=(−sin³t, cos t, cos t·sin t),
    dr=(−sin t, cos t, 0)dt.
    """
    t = np.linspace(0, 2 * np.pi, 200001)
    integrando = np.sin(t) ** 4 + np.cos(t) ** 2
    assert abs(np.trapezoid(integrando, t) - 7 * math.pi / 4) < 1e-6


def test_gauss_cuadratura():
    """Integral de ∇·F=3x²+3y²+1 en la bola unidad = 44π/15.

    Por capas esféricas: ∫0¹ (12π/5 r⁴·? ) se integra numéricamente
    usando ∫bola (x²+y²)=8π/15 y volumen 4π/3.
    """
    r = np.linspace(0, 1, 200001)
    # En la capa de radio r: promedio de 3(x²+y²)+1 sobre la esfera
    # = 2r²+1; área de la capa 4πr².
    valor = np.trapezoid((2 * r ** 2 + 1) * 4 * np.pi * r ** 2, r)
    assert abs(valor - 44 * math.pi / 15) < 1e-6
