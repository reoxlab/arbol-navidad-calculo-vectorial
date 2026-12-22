# Árbol de Navidad de cálculo vectorial

Simulación de Reox Lab: un árbol de Navidad cuyos pisos son las
identidades del cálculo vectorial, verificadas numéricamente.

- **Gradiente** ∇f: dos caminos distintos dan la misma integral
  de línea, f(b) − f(a) = 0,158.
- **Divergencia** de F = (x, y): flujo por unidad de área = 2,000.
- **Rotacional** de F = (−y, x): circulación por unidad de área
  = 2,000; el molinete gira.
- **Stokes** en la cúpula unidad con F = (z − y³, x, xy):
  circulación del borde y flujo del rotacional valen 7π/4 ≈ 5,498.
- **Gauss** en la bola unidad con F = (x³+yz, y³+xz, z+xy):
  flujo por la superficie y divergencia en el volumen valen
  44π/15 ≈ 9,215.

## Uso

```sh
python3 -m pytest -q test_modelo.py
python3 render.py ruta/a/musica.wav
```

Simulado con Python / NumPy. Ciencia y tecnología sin humo:
https://reoxlab.com
