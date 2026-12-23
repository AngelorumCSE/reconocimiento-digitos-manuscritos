"""Las dos figuras de los resultados."""

import matplotlib

matplotlib.use("Agg")  # guarda las figuras en un archivo, sin abrir ninguna ventana
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

AZUL, NARANJA = "#2563eb", "#ea580c"
# GitHub tiene un tema claro y otro oscuro. Sin fondo y con este gris, se leen bien en los dos
GRIS = "#6e7781"
plt.rcParams.update({"savefig.transparent": True, "text.color": GRIS, "ytick.labelcolor": GRIS})


def dibujar_resultados(aciertos: dict, ruta) -> None:
    """Dos barras por método: con los dígitos normales y con los deformados."""
    figura, eje = plt.subplots(figsize=(9, 4.2))
    # Las barras se dibujan de abajo arriba, así que los métodos van al revés
    nombres = list(aciertos)[::-1]
    posiciones = np.arange(len(nombres))
    for tipo, color, separacion in (("normales", AZUL, 0.19), ("deformados", NARANJA, -0.19)):
        valores = [100 * aciertos[nombre][tipo] for nombre in nombres]
        barras = eje.barh(posiciones + separacion, valores, 0.34, color=color, label=tipo)
        textos = [f"{valor:.1f} %".replace(".", ",") for valor in valores]
        eje.bar_label(barras, textos, padding=4)
    eje.set_yticks(posiciones, nombres, fontsize=11)
    eje.set_xlim(0, 108)
    eje.set_xticks([])
    eje.tick_params(length=0)
    eje.spines[:].set_visible(False)
    eje.legend(title="Dígitos", loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False)
    figura.savefig(ruta, dpi=180, bbox_inches="tight")
    plt.close(figura)


def dibujar_fallos(imagenes, digitos, probabilidades, ruta) -> None:
    """Los 12 fallos en los que la red estaba más segura de su respuesta."""
    dice, seguridad = probabilidades.argmax(axis=1), probabilidades.max(axis=1)
    fallos = np.flatnonzero(dice != digitos)
    fallos = fallos[np.argsort(-seguridad[fallos])][:12]

    figura, ejes = plt.subplots(2, 6, figsize=(9, 3.6))
    for eje, i in zip(ejes.flat, fallos, strict=True):
        eje.imshow(imagenes[i], cmap="gray")
        eje.set_title(f"es un {digitos[i]}, dice {dice[i]}", fontsize=9)
        eje.set_axis_off()
    figura.tight_layout()
    figura.savefig(ruta, dpi=150)
    plt.close(figura)
