"""Render 9:16 del árbol de Navidad de cálculo vectorial (Reox Lab).

1080×1920, 30 fps, 60 s. Actos: gancho con el árbol completo,
gradiente, divergencia, rotacional, Stokes, Gauss, veredicto,
leyenda de palabra clave y tarjeta oficial exacta. Música ACE-Step
externa (wav) mezclada con campanadas de evento; -14 LUFS.
"""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from modelo import caminos, cifras, gradiente, integral_camino, potencial

W, H, FPS, DUR = 1080, 1920, 30, 60.0
AQUI = Path(__file__).resolve().parent
DORADO = (204, 167, 87)
VINO = (160, 20, 55)
BLANCO = (245, 242, 235)
GRIS = (175, 185, 200)
CIAN = (53, 208, 230)
CORAL = (255, 122, 89)
VERDE = (46, 160, 90)
VERDE_OSC = (18, 92, 52)
AMARILLO = (255, 209, 102)
ROSA = (255, 105, 160)
C = cifras()
rng = np.random.default_rng(20261222)
NIEVE = np.column_stack([rng.uniform(0, W, 260), rng.uniform(0, H, 260),
                         rng.uniform(14, 46, 260), rng.uniform(1.5, 4.2, 260)])


def fuente(tam, peso="Bold"):
    """Carga Montserrat variable en tamaño/peso. Devuelve ImageFont."""
    f = ImageFont.truetype("/home/rixuko/.fonts/Montserrat-Variable.ttf", tam)
    try:
        f.set_variation_by_name(peso)
    except Exception:
        pass
    return f


def suave(x):
    """Suaviza x en [0,1] con smoothstep. Devuelve float en [0,1]."""
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def mezcla(a, b, t):
    """Interpola dos colores RGB con factor t. Devuelve tupla RGB."""
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def fondo():
    """Crea el fondo nocturno degradado con viñeta. Devuelve imagen RGB."""
    y = np.linspace(0, 1, H)[:, None, None]
    x = np.linspace(0, 1, W)[None, :, None]
    arriba = np.array([7, 24, 48]); abajo = np.array([24, 8, 34])
    img = arriba * (1 - y) + abajo * y
    img = img * (1 - 0.35 * ((x - 0.5) ** 2 + (y - 0.45) ** 2))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


FONDO = fondo()
LOGO = Image.open(AQUI / "logo-v2.png").convert("RGBA")
LOGO = LOGO.resize((round(LOGO.width * 132 / LOGO.height), 132), Image.LANCZOS)
_tinte = Image.new("RGBA", LOGO.size, DORADO + (255,))
_tinte.putalpha(LOGO.getchannel("A")); LOGO = _tinte
TARJETA = Image.open(AQUI / "tarjeta-suscripcion-oficial.png").convert("RGB")


def texto(d, cx, y, s, fnt, color=BLANCO, sombra=True):
    """Dibuja texto centrado en cx con sombra suave. Devuelve y inferior."""
    if any(c in s for c in "∇∮∬∯∭∫π×·−ẑ²³"):
        fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", fnt.size)
    caja = d.textbbox((0, 0), s, font=fnt)
    x = cx - (caja[2] - caja[0]) / 2 - caja[0]
    if sombra:
        d.text((x + 3, y - caja[1] + 3), s, font=fnt, fill=(0, 0, 0))
    d.text((x, y - caja[1]), s, font=fnt, fill=color)
    return y + caja[3] - caja[1]


def cabecera(img, d):
    """Dibuja logo v2, REOX LAB y pastilla de herramienta. Sin retorno."""
    img.paste(LOGO, (42, 36), LOGO)
    d.text((42 + LOGO.width + 22, 58), "REOX LAB", font=fuente(54, "ExtraBold"), fill=BLANCO)
    d.text((42 + LOGO.width + 24, 122), "CIENCIA Y TECNOLOGÍA SIN HUMO",
           font=fuente(25, "SemiBold"), fill=DORADO)
    s = "Simulado con Python / NumPy"
    f = fuente(30, "SemiBold"); ancho = d.textlength(s, font=f) + 44
    d.rounded_rectangle([W - ancho - 42, 52, W - 42, 118], 33, fill=(20, 34, 58),
                        outline=DORADO, width=2)
    d.text((W - ancho - 20, 68), s, font=f, fill=BLANCO)


def nieve(d, t):
    """Dibuja copos cayendo con deriva sinusoidal. Sin retorno."""
    for x0, y0, vel, r in NIEVE:
        y = (y0 + vel * t) % H
        x = x0 + 26 * math.sin(t * 0.7 + y0 * 0.01)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(225, 235, 250))


def estrella(d, cx, cy, r, giro=0.0, color=AMARILLO):
    """Dibuja estrella de 5 puntas con resplandor. Sin retorno."""
    for rr, alfa in [(r * 1.9, 40), (r * 1.45, 70)]:
        capa = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dc = ImageDraw.Draw(capa)
        dc.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=color + (alfa,))
        capa = capa.filter(ImageFilter.GaussianBlur(38))
        d._image.paste(Image.alpha_composite(d._image.convert("RGBA"), capa).convert("RGB"), (0, 0))
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + giro + i * math.pi / 5
        rad = r if i % 2 == 0 else r * 0.45
        pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    d.polygon(pts, fill=color, outline=(255, 240, 190), width=3)


def arbol(d, t, cx=540, base=1560, alto=1080, encendido=1.0, etiquetas=True):
    """Dibuja el árbol por pisos con guirnaldas, esferas y regalos.

    Parámetros: tiempo, centro, base, alto y fracción de luces encendidas.
    Sin retorno; dibuja sobre el lienzo del Draw recibido.
    """
    pisos = 5
    nombres = ["∇f", "∇·F", "∇×F", "Stokes", "Gauss"]
    colores = [CIAN, CORAL, AMARILLO, ROSA, (140, 230, 160)]
    # tronco y maceta
    d.rectangle([cx - 42, base, cx + 42, base + 120], fill=(92, 58, 34))
    d.polygon([(cx - 150, base + 210), (cx + 150, base + 210),
               (cx + 105, base + 105), (cx - 105, base + 105)], fill=VINO)
    for i in range(pisos):
        frac = i / pisos
        y_base = base - i * alto / pisos
        y_punta = y_base - alto / pisos * 1.55
        semi = (1 - frac * 0.78) * alto * 0.42
        col = mezcla(VERDE_OSC, VERDE, 0.25 + 0.6 * frac)
        d.polygon([(cx, y_punta), (cx - semi, y_base), (cx + semi, y_base)], fill=col)
        # ramas: arcos festoneados
        for k in range(7):
            xx = cx - semi + (k + 0.5) * 2 * semi / 7
            yy = y_base - alto / pisos * 0.16
            d.arc([xx - semi / 7, yy - 46, xx + semi / 7, yy + 46], 15, 165,
                  fill=mezcla(col, (255, 255, 255), 0.18), width=7)
        # guirnalda de luces
        n = 16
        for j in range(n + 1):
            u = j / n
            xx = cx - semi * 0.92 + u * semi * 1.84
            yy = y_base - 26 - math.sin(u * math.pi) * alto / pisos * 0.42 \
                + 20 * math.sin(u * 6 * math.pi + t * 2)
            fase = (j * 7 + i * 13) % 16 / 16
            on = fase < encendido and (math.sin(t * 4 + j * 1.7 + i) > -0.55)
            c = colores[(j + i) % len(colores)] if on else (70, 90, 80)
            r = 13 if on else 9
            d.ellipse([xx - r, yy - r, xx + r, yy + r], fill=c,
                      outline=(255, 255, 255) if on else None, width=2)
        # esfera con identidad del piso
        ex = cx + (semi * 0.52 if i % 2 == 0 else -semi * 0.52)
        ey = y_base - alto / pisos * 0.52
        d.line([ex, ey - 74, ex, ey - 44], fill=DORADO, width=4)
        d.ellipse([ex - 52, ey - 52, ex + 52, ey + 52], fill=mezcla(colores[i], (0, 0, 0), 0.25),
                  outline=(255, 255, 255), width=3)
        d.ellipse([ex - 34, ey - 38, ex - 8, ey - 16], fill=(255, 255, 255))
        if etiquetas:
            texto(d, ex, ey - 26, nombres[i], fuente(34 if len(nombres[i]) < 4 else 27, "ExtraBold"))
    estrella(d, cx, base - alto - 58, 74, giro=0.08 * math.sin(t * 1.6))
    # regalos
    for gx, gc, gw in [(cx - 330, CIAN, 150), (cx + 190, CORAL, 180), (cx - 90, DORADO, 120)]:
        gy = base + 210
        d.rounded_rectangle([gx, gy - gw * 0.72, gx + gw, gy], 12,
                            fill=mezcla(gc, (0, 0, 0), 0.35), outline=(255, 255, 255), width=3)
        d.rectangle([gx + gw / 2 - 13, gy - gw * 0.72, gx + gw / 2 + 13, gy], fill=AMARILLO)
        d.rectangle([gx, gy - gw * 0.42, gx + gw, gy - gw * 0.30], fill=AMARILLO)


def flecha(d, p, v, escala, color, ancho=7):
    """Dibuja flecha desde p en dirección v con longitud proporcional.

    Parámetros: punto, vector, escala px/unidad, color. Sin retorno.
    """
    x, y = p; vx, vy = v
    q = (x + vx * escala, y + vy * escala)
    d.line([p, q], fill=color, width=ancho)
    ang = math.atan2(q[1] - y, q[0] - x)
    for da in (2.65, -2.65):
        d.line([q, (q[0] + 26 * math.cos(ang + da), q[1] + 26 * math.sin(ang + da))],
               fill=color, width=ancho)


def panel(d, caja, titulo=None, alfa=205):
    """Dibuja panel translúcido con borde dorado y título opcional."""
    capa = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dc = ImageDraw.Draw(capa)
    dc.rounded_rectangle(caja, 34, fill=(10, 22, 42, alfa), outline=DORADO + (255,), width=3)
    img = Image.alpha_composite(d._image.convert("RGBA"), capa).convert("RGB")
    d._image.paste(img, (0, 0))
    if titulo:
        texto(d, (caja[0] + caja[2]) / 2, caja[1] + 24, titulo, fuente(40, "ExtraBold"), DORADO)


def medidor(d, x, y, ancho, etiqueta, valor, maximo, color, formato="{:.3f}"):
    """Barra viva con etiqueta y valor en coma decimal. Sin retorno."""
    texto(d, x + ancho / 2, y, etiqueta, fuente(34, "SemiBold"), GRIS)
    d.rounded_rectangle([x, y + 56, x + ancho, y + 104], 24, fill=(28, 42, 66))
    frac = max(0.0, min(1.0, valor / maximo))
    if frac > 0.02:
        d.rounded_rectangle([x, y + 56, x + ancho * frac, y + 104], 24, fill=color)
    s = formato.format(valor).replace(".", ",")
    texto(d, x + ancho / 2, y + 116, s, fuente(52, "ExtraBold"), color)


def titulo_acto(d, kicker, titulo, sub):
    """Encabezado de acto bajo la cabecera. Sin retorno."""
    texto(d, 540, 205, kicker, fuente(36, "ExtraBold"), DORADO)
    texto(d, 540, 252, titulo, fuente(72, "ExtraBold"))
    texto(d, 540, 340, sub, fuente(40, "SemiBold"), GRIS)


def escena_gradiente(img, d, t, u):
    """Acto gradiente: contornos, flechas cuesta arriba y dos caminos."""
    titulo_acto(d, "PISO 1 · GRADIENTE", "∇f apunta cuesta arriba",
                "y su integral no depende del camino")
    cx, cy, esc = 540, 920, 270
    # contornos de f
    for nivel in np.linspace(0.04, 0.62, 9):
        pts = []
        for ang in np.linspace(0, 2 * np.pi, 140):
            # radio aproximado del contorno en esa dirección
            dx, dy = math.cos(ang), math.sin(ang)
            a = potencial(dx, dy)
            r = math.sqrt(nivel / a) if a > 0 else 0
            pts.append((cx + r * dx * esc, cy - r * dy * esc * 0.82))
        d.line(pts + [pts[0]], fill=(52, 92, 120), width=3)
    for gx in np.linspace(-1.15, 1.15, 6):
        for gy in np.linspace(-0.95, 0.95, 5):
            v = gradiente(gx, gy)
            flecha(d, (cx + gx * esc, cy - gy * esc * 0.82),
                   (v[0], -v[1] * 0.82), 62, CIAN, 6)
    curvo, quebrado = caminos()
    for camino, color, nombre in [(curvo, CORAL, "camino A"), (quebrado, AMARILLO, "camino B")]:
        n = max(2, int(len(camino) * suave(u)))
        pts = [(cx + x * esc, cy - y * esc * 0.82) for x, y in camino[:n]]
        d.line(pts, fill=color, width=11, joint="curve")
        px, py = pts[-1]
        d.ellipse([px - 20, py - 20, px + 20, py + 20], fill=color, outline=BLANCO, width=4)
    for (x, y), lab in [((-1, -0.5), "a"), ((1, 0.8), "b")]:
        px, py = cx + x * esc, cy - y * esc * 0.82
        d.ellipse([px - 17, py - 17, px + 17, py + 17], fill=BLANCO)
        texto(d, px, py - 78, lab, fuente(46, "ExtraBold"), BLANCO)
    panel(d, [70, 1330, 1010, 1720])
    medidor(d, 120, 1362, 380, "∫ ∇f·dr · camino A", C["integral_curvo"] * suave(u), 0.20, CORAL)
    medidor(d, 580, 1362, 380, "∫ ∇f·dr · camino B", C["integral_quebrado"] * suave(u), 0.20, AMARILLO)
    texto(d, 540, 1612, "f(b) − f(a) = " + f"{C['delta_f']:.3f}".replace(".", ","),
          fuente(48, "ExtraBold"), CIAN)


def escena_campo(img, d, t, u, tipo):
    """Acto divergencia o rotacional con partículas y molinete.

    Parámetros: tipo «div» (F=(x,y)) o «rot» (F=(-y,x)).
    """
    if tipo == "div":
        titulo_acto(d, "PISO 2 · DIVERGENCIA", "∇·F mide lo que sale",
                    "F = (x, y): todo empuja hacia afuera")
        color = CORAL
    else:
        titulo_acto(d, "PISO 3 · ROTACIONAL", "∇×F mide lo que gira",
                    "F = (−y, x): todo da vueltas")
        color = AMARILLO
    cx, cy = 540, 920
    radio = 300 + 70 * math.sin(t * 1.4)
    d.ellipse([cx - radio, cy - radio, cx + radio, cy + radio],
              outline=BLANCO, width=6)
    # partículas advectadas analíticamente
    for k in range(90):
        ang0 = k * 2.399963
        r0 = 40 + (k * 37) % 330
        if tipo == "div":
            r = r0 * math.exp(0.16 * ((t * 1.6 + k * 0.13) % 3.2))
            ang = ang0
            if r > 430:
                continue
        else:
            r = r0
            ang = ang0 + t * 0.85
        x, y = cx + r * math.cos(ang), cy + r * math.sin(ang)
        d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=color)
    for k in range(12):
        ang = k * math.pi / 6 + (t * 0.85 if tipo == "rot" else 0)
        px, py = cx + radio * math.cos(ang), cy + radio * math.sin(ang)
        if tipo == "div":
            v = (math.cos(ang), math.sin(ang))
        else:
            v = (-math.sin(ang), math.cos(ang))
        flecha(d, (px, py), v, 92, color, 8)
    # molinete: gira solo si hay rotacional
    giro = t * 2.6 if tipo == "rot" else 0.35
    for k in range(4):
        ang = giro + k * math.pi / 2
        ex, ey = cx + 120 * math.cos(ang), cy + 120 * math.sin(ang)
        d.line([(cx, cy), (ex, ey)], fill=BLANCO, width=9)
        d.ellipse([ex - 30, ey - 30, ex + 30, ey + 30], fill=color, outline=BLANCO, width=3)
    d.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], fill=BLANCO)
    panel(d, [70, 1330, 1010, 1720])
    if tipo == "div":
        medidor(d, 150, 1362, 780, "flujo por unidad de área", 2.0 * suave(u), 2.4, CORAL)
        texto(d, 540, 1612, "∇·F = 2,000 en todo punto", fuente(48, "ExtraBold"), CORAL)
    else:
        medidor(d, 150, 1362, 780, "circulación por unidad de área", 2.0 * suave(u), 2.4, AMARILLO)
        texto(d, 540, 1612, "∇×F = 2,000 ẑ · el molinete gira", fuente(46, "ExtraBold"), AMARILLO)


def esfera(d, cx, cy, r, t, cupula=False):
    """Dibuja esfera o cúpula de alambre con meridianos animados."""
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(120, 190, 220), width=4)
    for k in range(7):
        fase = (k / 7 + t * 0.05) % 1.0
        ancho = abs(math.cos(fase * math.pi)) * r
        d.ellipse([cx - ancho, cy - r, cx + ancho, cy + r],
                  outline=(70, 120, 160), width=3)
    for frac in (-0.66, -0.33, 0.0, 0.33, 0.66):
        if cupula and frac > 0:
            continue
        yy = cy + frac * r
        semi = r * math.sqrt(1 - frac ** 2)
        d.ellipse([cx - semi, yy - semi * 0.24, cx + semi, yy + semi * 0.24],
                  outline=(70, 120, 160), width=3)
    if cupula:
        d.rectangle([cx - r - 6, cy, cx + r + 6, cy + r + 6], fill=(13, 20, 40))
        d.ellipse([cx - r, cy - r * 0.24, cx + r, cy + r * 0.24],
                  outline=ROSA, width=8)


def escena_stokes(img, d, t, u):
    """Acto Stokes: circulación del borde = flujo del rotacional."""
    titulo_acto(d, "PISO 4 · TEOREMA DE STOKES", "El borde lo sabe todo",
                "∮ F·dr  =  ∬ (∇×F)·dS")
    cx, cy, r = 540, 930, 360
    esfera(d, cx, cy, r, t, cupula=True)
    # flechas del rotacional saliendo de la cúpula
    for k in range(14):
        ang = k * 2 * math.pi / 14 + t * 0.4
        rr = r * (0.35 + 0.5 * ((k * 29) % 10) / 10)
        px = cx + rr * math.cos(ang)
        py = cy - math.sqrt(max(0.0, r ** 2 - rr ** 2)) * 0.92
        flecha(d, (px, py), (0.25 * math.cos(ang), -1), 74, ROSA, 7)
    # punto recorriendo el borde
    ang = t * 1.5
    px, py = cx + r * math.cos(ang), cy + r * 0.24 * math.sin(ang)
    d.ellipse([px - 24, py - 24, px + 24, py + 24], fill=AMARILLO, outline=BLANCO, width=4)
    flecha(d, (px, py), (-math.sin(ang), 0.24 * math.cos(ang)), 110, AMARILLO, 9)
    texto(d, 540, 1120, "F = (z − y³, x, xy) · cúpula unidad", fuente(40, "SemiBold"), GRIS)
    panel(d, [70, 1240, 1010, 1720])
    medidor(d, 120, 1272, 380, "∮ borde F·dr", C["stokes"] * suave(u), 6.4, AMARILLO)
    medidor(d, 580, 1272, 380, "∬ cúpula (∇×F)·dS", C["stokes"] * suave(u), 6.4, ROSA)
    texto(d, 540, 1522, "ambos = 7π/4 ≈ " + f"{C['stokes']:.3f}".replace(".", ","),
          fuente(52, "ExtraBold"), BLANCO)
    texto(d, 540, 1600, "solo el borde basta para saber el interior",
          fuente(38, "SemiBold"), GRIS)


def escena_gauss(img, d, t, u):
    """Acto Gauss: flujo por la superficie = divergencia en el volumen."""
    titulo_acto(d, "PISO 5 · TEOREMA DE GAUSS", "La superficie lo cuenta",
                "∯ F·dS  =  ∭ (∇·F) dV")
    cx, cy, r = 540, 920, 345
    esfera(d, cx, cy, r, t)
    for k in range(18):
        ang = k * 2 * math.pi / 18 + t * 0.25
        px, py = cx + r * math.cos(ang), cy + r * math.sin(ang) * 0.96
        flecha(d, (px, py), (math.cos(ang), math.sin(ang)), 84, (140, 230, 160), 8)
    for k in range(40):
        ang = k * 2.399963 + t * 0.3
        rr = r * math.sqrt(((k * 53) % 97) / 97)
        x, y = cx + rr * math.cos(ang), cy + rr * math.sin(ang) * 0.9
        d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(140, 230, 160))
    texto(d, 540, 1120, "F = (x³+yz, y³+xz, z+xy) · bola unidad", fuente(40, "SemiBold"), GRIS)
    panel(d, [70, 1240, 1010, 1720])
    medidor(d, 120, 1272, 380, "∯ superficie F·dS", C["gauss"] * suave(u), 10.6, (140, 230, 160))
    medidor(d, 580, 1272, 380, "∭ volumen (∇·F) dV", C["gauss"] * suave(u), 10.6, CIAN)
    texto(d, 540, 1522, "ambos = 44π/15 ≈ " + f"{C['gauss']:.3f}".replace(".", ","),
          fuente(52, "ExtraBold"), BLANCO)
    texto(d, 540, 1600, "lo que sale = lo que nace adentro", fuente(38, "SemiBold"), GRIS)


def codigo(d, t):
    """Fragmento breve de código a mitad del vídeo. Sin retorno."""
    panel(d, [70, 1330, 1010, 1720], "así se verifica", alfa=255)
    lineas = ["gy, gx = np.gradient(f, h, h)",
              "div = np.gradient(Fx, h, axis=1) \\",
              "    + np.gradient(Fy, h, axis=0)",
              "assert abs(div.mean() - 2) < 1e-9"]
    y = 1435
    for s in lineas:
        d.text((150, y), s, font=fuente(33, "SemiBold"), fill=(190, 240, 200))
        y += 46


def fotograma(t):
    """Compone el fotograma del instante t. Devuelve imagen RGB."""
    if t >= 57.0:
        return TARJETA.copy()
    img = FONDO.copy()
    d = ImageDraw.Draw(img)
    nieve(d, t)
    if t < 6:
        texto(d, 540, 205, "¿UN ÁRBOL HECHO DE", fuente(64, "ExtraBold"))
        texto(d, 540, 282, "CÁLCULO VECTORIAL?", fuente(64, "ExtraBold"), DORADO)
        arbol(d, t, base=1470, alto=1010, encendido=suave(t / 3.5))
        texto(d, 540, 1745, "cada piso es una identidad… y se comprueba",
              fuente(42, "SemiBold"), GRIS)
    elif t < 17:
        escena_gradiente(img, d, t, (t - 6) / 9)
    elif t < 27:
        escena_campo(img, d, t, (t - 17) / 8, "div")
    elif t < 37:
        escena_campo(img, d, t, (t - 27) / 8, "rot")
        if 31.5 < t < 36.5:
            codigo(d, t)
    elif t < 45:
        escena_stokes(img, d, t, (t - 37) / 6.5)
    elif t < 52:
        escena_gauss(img, d, t, (t - 45) / 5.5)
    elif t < 55:
        texto(d, 540, 205, "EL ÁRBOL COMPLETO", fuente(60, "ExtraBold"), DORADO)
        arbol(d, t, base=1470, alto=1010, encendido=1.0)
        texto(d, 540, 1745, "∇f · ∇·F · ∇×F · Stokes · Gauss: todo cuadra",
              fuente(42, "ExtraBold"), BLANCO)
    else:
        arbol(d, t, base=1420, alto=900, encendido=1.0, etiquetas=False)
        panel(d, [60, 1300, 1020, 1760])
        texto(d, 540, 1345, "Comenta", fuente(64, "ExtraBold"))
        texto(d, 540, 1430, "ARBOL", fuente(130, "ExtraBold"), DORADO)
        texto(d, 540, 1595, "y te compartimos la simulación", fuente(46, "SemiBold"))
        texto(d, 540, 1658, "y su código público en GitHub", fuente(46, "SemiBold"))
    cabecera(img, d)
    return img


def campanadas():
    """Genera campanadas de evento en los cambios de acto (wav 48 kHz).

    Devuelve la ruta del wav generado con NumPy.
    """
    sr = 48000
    audio = np.zeros(int(DUR * sr))
    for t0, f0 in [(0.2, 1568), (6, 1319), (17, 1175), (27, 1047),
                   (37, 1319), (45, 1568), (52, 2093), (55, 2637)]:
        n = int(1.4 * sr)
        tt = np.arange(n) / sr
        tono = (np.sin(2 * np.pi * f0 * tt) + 0.5 * np.sin(2 * np.pi * f0 * 2.76 * tt)) \
            * np.exp(-tt * 4.5) * 0.16
        i = int(t0 * sr)
        audio[i:i + n] += tono[:len(audio) - i]
    ruta = AQUI / "eventos.wav"
    import wave
    with wave.open(str(ruta), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return ruta


def main():
    """Renderiza vídeo sin música, mezcla ACE-Step y deja portada/mosaico.

    Argumento: ruta del wav ACE-Step. Sin retorno.
    """
    musica = sys.argv[1]
    sin = AQUI / "arbol-navidad-calculo-vectorial-9x16-v100-sin-musica.mp4"
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
         "-preset", "medium", str(sin)],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for i in range(int(DUR * FPS)):
        proc.stdin.write(fotograma(i / FPS).tobytes())
        if i % 300 == 0:
            print(f"fotograma {i}", flush=True)
    proc.stdin.close(); proc.wait()
    eventos = campanadas()
    salida = AQUI / "arbol-navidad-calculo-vectorial-9x16-v100.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(sin), "-i", musica, "-i", str(eventos),
         "-filter_complex",
         "[1:a]atrim=0:60,afade=t=out:st=57.5:d=2.5[m];"
         "[m][2:a]amix=inputs=2:duration=first:normalize=0,"
         "loudnorm=I=-14:TP=-1.5:LRA=11[a]",
         "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac",
         "-b:a", "192k", "-shortest", str(salida)], check=True,
        stderr=subprocess.DEVNULL)
    fotograma(2.5).save(AQUI / "arbol-navidad-calculo-vectorial-portada.png")
    tiempos = [2.5, 11, 22, 32, 41, 48.5, 53.5, 56, 58.5]
    mosaico = Image.new("RGB", (1080, 1920), (10, 10, 14))
    for i, tt in enumerate(tiempos):
        mini = fotograma(tt).resize((360, 640), Image.LANCZOS)
        mosaico.paste(mini, ((i % 3) * 360, (i // 3) * 640))
    mosaico.save(AQUI / "arbol-navidad-calculo-vectorial-mosaico.png")
    print("OK", salida)


if __name__ == "__main__":
    main()
