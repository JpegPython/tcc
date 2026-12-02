"""Gera as figuras do TCC (PNG, 300 dpi) na pasta figuras/.

Diagramas conceituais (seção 2) e gráficos de resultados (seção 5), a partir
de results/summary.csv (só execuções com tag "final").

    python scripts/make_figures.py
    python scripts/make_figures.py --only resultados
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figuras"

# Paleta categórica validada (mesma do src/analyze.py) + tinta neutra
FAMILIES = {
    "red": ("Red AI (CNN robusta)", "#eb6834", "s"),
    "green": ("Green AI (CNN leve)", "#2a78d6", "o"),
    "wnn": ("WNN (WiSARD)", "#1baf7a", "^"),
}
INK, MUTED, GRID, FAINT = "#0b0b0b", "#52514e", "#e4e3df", "#f3f2ef"
SHORT = {
    "vgg16": "VGG16", "resnet50": "ResNet50", "resnet18": "ResNet18",
    "mobilenet_v2": "MobileNetV2", "mobilenet_v3_large": "MobileNetV3-L",
    "mobilenet_v3_small": "MobileNetV3-S", "squeezenet1_1": "SqueezeNet",
    "wisard-n16-t8-rgb": "WiSARD",
}
DATASETS = {
    "plantvillage": "PlantVillage (laboratório)",
    "plantdoc": "PlantDoc ($\\mathit{in\\ loco}$)",
    "fieldplant-min30": "FieldPlant ($\\mathit{in\\ loco}$)",
    "cassava": "Cassava ($\\mathit{in\\ loco}$)",
}
WIDTH = 6.3  # polegadas: largura útil da página do modelo (~16 cm)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    # Tamanhos pensados para a figura ocupar a largura do texto (~15 cm) ao lado de
    # um corpo de 12 pt: nada abaixo de ~9 pt depois de impresso.
    "font.size": 10.5,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def br(v, _pos=None):
    """Número no formato brasileiro (vírgula decimal), sem zeros inúteis."""
    if v == 0:
        return "0"
    s = f"{v:.6g}"
    if "e" in s:
        s = f"{v:.10f}".rstrip("0").rstrip(".")
    return s.replace(".", ",")


def style(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print("  ", path.relative_to(ROOT))


# --------------------------------------------------------------------------- #
# Figuras conceituais (seção 2)
# --------------------------------------------------------------------------- #
def box(ax, x, y, w, h, text, fc="white", ec=MUTED, fs=8, lw=0.9, color=INK, weight="normal"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=color, weight=weight)


def arrow(ax, x0, y0, x1, y1, color=MUTED, lw=0.9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                 color=color, linewidth=lw, shrinkA=0, shrinkB=0))


def fig_conv_separavel():
    """Convolução comum × convolução separável em profundidade (MobileNet)."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def row(y, title, steps, cost):
        ax.text(0, y + 16, title, fontsize=11, color=INK, weight="bold", va="bottom")
        xs = [0, 26, 52, 78]
        for i, (lab, fc) in enumerate(steps):
            box(ax, xs[i], y, 22, 14, lab, fc=fc, fs=10)
            if i < len(steps) - 1:
                arrow(ax, xs[i] + 22.4, y + 7, xs[i + 1] - 0.4, y + 7)
        ax.text(100, y + 16, cost, fontsize=10.5, color=INK, ha="right", va="bottom")

    row(31, "(a) Convolução comum",
        [("Entrada\n$H \\times W \\times M$", "white"),
         ("$N$ filtros\n$k \\times k \\times M$", FAINT),
         ("Saída\n$H \\times W \\times N$", "white")],
        "custo: $H \\cdot W \\cdot k^2 \\cdot M \\cdot N$")
    row(0, "(b) Convolução separável em profundidade",
        [("Entrada\n$H \\times W \\times M$", "white"),
         ("Depthwise\n$M$ filtros $k \\times k \\times 1$", FAINT),
         ("Pointwise\n$N$ filtros $1 \\times 1 \\times M$", FAINT),
         ("Saída\n$H \\times W \\times N$", "white")],
        "custo: $H \\cdot W \\cdot M \\cdot (k^2 + N)$")
    save(fig, "fig_conv_separavel.png")


def fig_cnn_arquitetura():
    """Arquitetura geral de uma CNN: extração de características + classificação."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def stack(x, y, w, h, n, dx=0.9, dy=0.9, fc="white"):
        """Pilha de mapas de características desenhada em perspectiva."""
        for i in reversed(range(n)):
            ax.add_patch(Rectangle((x + i * dx, y + i * dy), w, h, facecolor=fc,
                                   edgecolor=MUTED, linewidth=0.7))
        return x + (n - 1) * dx + w, y + h / 2 + (n - 1) * dy / 2

    # Entrada: imagem RGB (3 canais), com uma "folha" estilizada
    rgb = ["#d9d8d3", "#c9c8c3", "#b9b8b3"]
    for i in reversed(range(3)):
        ax.add_patch(Rectangle((2 + i * 1.2, 14 + i * 1.2), 13, 20, facecolor=rgb[i],
                               edgecolor=MUTED, linewidth=0.7))
    ax.text(10.5, 9.5, "Imagem\n224 × 224 × 3", ha="center", va="top", fontsize=7.5, color=INK)

    blocks = [  # (x, y, w, h, n, rótulo)
        (23, 15, 8, 16, 6, "Convolução\n+ ReLU"),
        (40, 18, 5.5, 10, 6, "Agrupamento\n(pooling)"),
        (54.5, 18, 5.5, 10, 8, "Convolução\n+ ReLU"),
        (71, 20.5, 3.5, 6, 8, "Agrupamento\n(pooling)"),
    ]
    ya = 23  # altura comum das setas, dentro de todas as pilhas
    prev = 17.5
    for x, y, w, h, n, lab in blocks:
        ax.add_patch(FancyArrowPatch((prev, ya), (x - 0.6, ya), arrowstyle="-|>",
                                     mutation_scale=7, color=MUTED, linewidth=0.8))
        right, _ = stack(x, y, w, h, n)
        ax.text(x + w / 2 + n * 0.45, 9.5, lab, ha="center", va="top", fontsize=7.2, color=INK)
        prev = right + 0.5

    # Vetor achatado + camadas totalmente conectadas + saída
    fx = 86
    ax.add_patch(FancyArrowPatch((prev, ya), (fx - 0.6, ya), arrowstyle="-|>", mutation_scale=7,
                                 color=MUTED, linewidth=0.8))
    for k, yy in enumerate(np.linspace(14, 36, 9)):
        ax.add_patch(Rectangle((fx, yy), 2.2, 2.2, facecolor=FAINT, edgecolor=MUTED, linewidth=0.6))
    for yy in np.linspace(19, 31, 4):
        ax.add_patch(Rectangle((fx + 7, yy), 2.2, 2.2, facecolor="#c9c8c3", edgecolor=MUTED,
                               linewidth=0.6))
    for y1 in np.linspace(15.1, 37.1, 9):
        for y2 in np.linspace(20.1, 32.1, 4):
            ax.plot([fx + 2.2, fx + 7], [y1, y2], color=GRID, linewidth=0.4, zorder=0)
    ax.text(fx + 4.6, 9.5, "Totalmente\nconectada", ha="center", va="top", fontsize=7.2, color=INK)
    ax.text(fx + 10.2, 25.6, "classe 1\nclasse 2\n...\nclasse K", ha="left", va="center",
            fontsize=6.5, color=MUTED)

    # Chaves das duas partes
    for x0, x1, lab in ((21.5, 81.5, "Extração de características"), (84.5, 101, "Classificação")):
        ax.plot([x0, x0, x1, x1], [43, 44.5, 44.5, 43], color=INK, linewidth=0.8)
        ax.text((x0 + x1) / 2, 45.5, lab, ha="center", va="bottom", fontsize=8, color=INK,
                weight="bold")
    save(fig, "fig_cnn_arquitetura.png")


def fig_termometro():
    """Termômetro linear × distribuído sobre uma distribuição concentrada de pixels."""
    rng = np.random.default_rng(7)
    # Distribuição ilustrativa de um canal de cor de fotos de folhas:
    # concentrada numa faixa estreita, com cauda para tons claros.
    px = np.concatenate([rng.normal(95, 18, 70_000), rng.normal(160, 25, 20_000),
                         rng.uniform(0, 255, 10_000)])
    px = np.clip(px, 0, 255)
    bits = 8
    linear = np.arange(1, bits + 1) * 256 / (bits + 1)
    distrib = np.quantile(px, np.arange(1, bits + 1) / (bits + 1))

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.4), sharex=True)
    for ax, thr, name in ((axes[0], linear, "(a) Termômetro linear"),
                          (axes[1], distrib, "(b) Termômetro distribuído")):
        ax.hist(px, bins=128, range=(0, 255), color="#c9c8c3", edgecolor="none")
        for t in thr:
            ax.axvline(t, color=INK, linewidth=1.1)
        ax.set_title(name, loc="left", color=INK, fontsize=11, weight="bold")
        ax.set_yticks([])
        style(ax, "x")
        ax.spines["left"].set_visible(False)
    axes[1].set_xlabel("Valor do pixel no canal de cor (0 a 255)", color=INK)
    axes[1].set_xlim(0, 255)
    axes[1].xaxis.set_major_formatter(FuncFormatter(br))
    fig.tight_layout(h_pad=1.0)
    save(fig, "fig_termometro.png")


def fig_wisard():
    """Treino e classificação da WiSARD com 2 classes, 16 bits e tuplas de 4."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(-5, 62)
    ax.axis("off")
    hit_fc = "#c9c8c3"

    # Entrada binarizada 4x4; cada célula mostra o bit e a tupla (t1 a t4)
    bits = np.array([[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 0], [0, 1, 0, 1]])
    tuple_of = np.array([[1, 3, 2, 4], [2, 4, 1, 3], [3, 1, 4, 2], [4, 2, 3, 1]])
    cell, x0, y0 = 5.4, 0.5, 15
    ax.text(x0 + 2 * cell, y0 + 4 * cell + 3, "Entrada binarizada\n(16 bits)",
            ha="center", va="bottom", fontsize=10.5, color=INK, weight="bold")
    for r in range(4):
        for c in range(4):
            b = bits[r, c]
            cx, cy = x0 + c * cell, y0 + (3 - r) * cell
            ax.add_patch(Rectangle((cx, cy), cell, cell, facecolor=hit_fc if b else "white",
                                   edgecolor=MUTED, lw=0.7))
            ax.text(cx + cell * 0.38, cy + cell * 0.55, str(b), ha="center", va="center",
                    fontsize=10.5, color=INK)
            ax.text(cx + cell - 0.4, cy + 0.4, f"t{tuple_of[r, c]}", ha="right", va="bottom",
                    fontsize=7.5, color=MUTED)
    ax.text(x0 + 2 * cell, y0 - 1.5, "t1 a t4: tupla de\ncada bit (sorteada)",
            ha="center", va="top", fontsize=9, color=MUTED)

    # Endereços formados por tupla
    addr = {k: "".join(str(bits[r, c]) for r in range(4) for c in range(4) if tuple_of[r, c] == k)
            for k in range(1, 5)}
    ax_x, aw, bh = 28, 14, 6
    ys = [45, 36, 27, 18]
    ax.text(ax_x + aw / 2, 53, "Endereços", ha="center", va="bottom", fontsize=10.5, color=INK,
            weight="bold")
    for k, y in zip(range(1, 5), ys):
        box(ax, ax_x, y, aw, bh, f"t{k}: {addr[k]}", fs=10)
    arrow(ax, x0 + 4 * cell + 0.8, y0 + 2 * cell, ax_x - 0.8, 34.5)

    # Discriminadores: 4 RAMs cada; cinza = endereço visto no treino (responde 1)
    hits = {"Classe A": [1, 1, 0, 1], "Classe B": [0, 1, 0, 0]}
    dx = {"Classe A": 52, "Classe B": 77}
    rw = 18
    for y in ys:  # os mesmos endereços consultam todos os discriminadores
        ax.plot([ax_x + aw, dx["Classe B"]], [y + bh / 2] * 2, color=GRID, lw=0.9, zorder=0)
        for name in hits:
            arrow(ax, dx[name] - 3, y + bh / 2, dx[name] - 0.3, y + bh / 2, color=MUTED)
    for name, h in hits.items():
        x = dx[name]
        ax.add_patch(Rectangle((x - 1.5, 16.5), rw + 3, 36.5, facecolor="none", edgecolor=GRID, lw=1))
        ax.text(x + rw / 2, 53, f"Discriminador\n{name}", ha="center", va="bottom", fontsize=10.5,
                color=INK, weight="bold")
        for k, (y, hit) in enumerate(zip(ys, h), start=1):
            box(ax, x, y, rw, bh, f"RAM {k}: {'1' if hit else '0'}",
                fc=hit_fc if hit else "white", fs=10)
        box(ax, x, 4, rw, 7, f"soma = {sum(h)}", fs=10.5, weight="bold")
        arrow(ax, x + rw / 2, 16.3, x + rw / 2, 11.3)
    ax.text((dx["Classe A"] + dx["Classe B"] + rw) / 2, -1.5, "maior soma: Classe A",
            ha="center", va="center", fontsize=10.5, color=INK, weight="bold")
    save(fig, "fig_wisard.png")


def fig_pareto_exemplo():
    """Esquema de dominância, fronteira de Pareto e sweet spot (dados ilustrativos)."""
    cost = np.array([0.5, 1.0, 1.6, 2.2, 3.0, 4.2, 5.5, 7.5, 2.6, 6.0])
    qual = np.array([0.55, 0.70, 0.78, 0.82, 0.835, 0.845, 0.85, 0.855, 0.74, 0.80])
    fig, ax = plt.subplots(figsize=(WIDTH * 0.8, 3.3))
    order = np.argsort(cost)
    best, front = -1, []
    for i in order:
        if qual[i] > best:
            front.append(i)
            best = qual[i]
    tol = 0.02
    ax.axhspan(qual.max() - tol, qual.max() + 0.01, color="#e9e8e3", zorder=0,
               label="Tolerância (2 pontos)")
    f = np.array(front)
    ax.step(cost[f], qual[f], where="post", color=MUTED, linestyle="--", linewidth=1,
            label="Fronteira de Pareto")
    dominated = np.setdiff1d(np.arange(len(cost)), f)
    ax.scatter(cost[f], qual[f], s=40, color=INK, zorder=3, label="Não dominado")
    ax.scatter(cost[dominated], qual[dominated], s=40, facecolors="white", edgecolors=INK,
               zorder=3, label="Dominado")
    ok = [i for i in f if qual[i] >= qual.max() - tol]
    sweet = min(ok, key=lambda i: cost[i])
    ax.scatter(cost[sweet], qual[sweet], s=200, facecolors="none", edgecolors=INK, linewidths=1.3,
               zorder=4, label="Sweet spot")
    a, b = 3, 8  # A domina B: mais barato e melhor
    ax.annotate("", xy=(cost[b], qual[b]), xytext=(cost[a], qual[a]),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
    ax.text(cost[a] - 0.15, qual[a] + 0.008, "A", fontsize=11, color=INK, ha="right", weight="bold")
    ax.text(cost[b] + 0.15, qual[b] - 0.014, "B (dominado por A)", fontsize=10.5, color=INK)
    ax.set_xlabel("Custo (menor é melhor)", color=INK)
    ax.set_ylabel("Qualidade (maior é melhor)", color=INK)
    ax.set_xticks([])
    ax.yaxis.set_major_formatter(FuncFormatter(br))
    ax.set_ylim(0.5, 0.88)
    style(ax)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    save(fig, "fig_pareto_exemplo.png")


# --------------------------------------------------------------------------- #
# Resultados (seção 5)
# --------------------------------------------------------------------------- #
def load_results():
    df = pd.read_csv(ROOT / "results" / "summary.csv")
    df = df[df["tag"] == "final"].copy()
    df["family"] = np.where(df["model"].str.startswith("wisard"), "wnn", df["paradigm"])
    cols = ["test_f1_macro", "train_net_energy_kwh", "cpu_latency_ms", "test_energy_per_image_j",
            "model_size_mb"]
    g = df.groupby(["dataset", "model", "family"])[cols]
    agg = g.mean().join(g.std()[["test_f1_macro"]].rename(columns={"test_f1_macro": "f1_std"}))
    return agg.reset_index()


def pareto(cost, qual):
    mask = np.zeros(len(cost), bool)
    best = -np.inf
    for i in np.lexsort((-qual, cost)):
        if qual[i] > best:
            mask[i], best = True, qual[i]
    return mask


def place_labels(ax, xs, ys, yerr, labels, fig, line=None):
    """Rótulos diretos sem sobreposição: testa posições em volta de cada ponto, em
    distâncias crescentes, e escolhe a que menos colide com outros rótulos,
    marcadores, barras de erro e bordas. Rótulos afastados ganham linha-guia."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    axbb = ax.get_window_extent(r)
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    k = fig.dpi / 72  # pontos tipográficos -> pixels
    obstacles = [Bbox.from_extents(px - 5 * k, py - 5 * k, px + 5 * k, py + 5 * k) for px, py in pts]
    for x, y, e in zip(xs, ys, yerr):
        (_, lo), (_, hi) = ax.transData.transform([(x, y - e), (x, y + e)])
        px = ax.transData.transform((x, y))[0]
        obstacles.append(Bbox.from_extents(px - 1.5 * k, lo, px + 1.5 * k, hi))
    if line is not None and len(line[0]) > 1:  # linha em degraus da fronteira
        lx, ly = line
        sx, sy = [lx[0]], [ly[0]]
        for j in range(1, len(lx)):
            sx += [lx[j], lx[j]]
            sy += [ly[j - 1], ly[j]]
        d = ax.transData.transform(np.column_stack([sx, sy]))
        for (x0, y0), (x1, y1) in zip(d[:-1], d[1:]):
            n = max(2, int(np.hypot(x1 - x0, y1 - y0) / (3 * k)))
            for t in np.linspace(0, 1, n):
                cx, cy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                obstacles.append(Bbox.from_extents(cx - 1.5 * k, cy - 1.5 * k, cx + 1.5 * k, cy + 1.5 * k))
    placed = []
    dirs = [(1, 0.35), (1, -0.9), (-1, 0.35), (-1, -0.9), (0, 1), (0, -1.4)]
    dirs += [(np.cos(a), np.sin(a)) for a in np.deg2rad(np.arange(15, 360, 30))]
    crowd = [sum(np.hypot(*(pts[i] - pts[j])) < 60 * k for j in range(len(pts))) for i in range(len(pts))]
    for i in sorted(range(len(pts)), key=lambda i: -crowd[i]):
        best = None
        for dist in (7, 13, 20, 28, 38):
            for dx, dy in dirs:
                off = (dx * dist, dy * dist)
                ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
                t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=off, textcoords="offset points",
                                fontsize=8.5, color=INK, ha=ha, va="center")
                bb = t.get_window_extent(r).expanded(1.06, 1.25)
                score = 10 * sum(bb.overlaps(p) for p in placed)
                score += sum(bb.overlaps(o) for o in obstacles[:len(pts)])
                score += 0.25 * sum(bb.overlaps(o) for o in obstacles[len(pts):])
                if bb.x0 < axbb.x0 or bb.x1 > axbb.x1 or bb.y0 < axbb.y0 or bb.y1 > axbb.y1:
                    score += 10
                score += dist / 60  # prefere ficar perto do ponto
                if best is None or score < best[0]:
                    if best is not None:
                        best[1].remove()
                    best = (score, t, bb, dist)
                else:
                    t.remove()
            if best[0] < 1:
                break
        _, t, bb, dist = best
        if dist > 7:
            t.remove()
            t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=t.xyann, textcoords="offset points",
                            fontsize=8.5, color=INK, ha=t.get_ha(), va="center",
                            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=4))
        placed.append(bb)


def fig_tradeoff(agg, cost, xlabel, circle_label, name, tol=0.02):
    """Qualidade × custo, um painel por dataset. Só as CNNs: a WiSARD fica fora da
    escala (F1 muito menor) e seus valores vão para a legenda da figura no texto."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 6.6))
    for ax, (ds, title) in zip(axes.flat, DATASETS.items()):
        d = agg[agg["dataset"] == ds]
        cnn = d[d["family"] != "wnn"].reset_index(drop=True)
        wnn = d[d["family"] == "wnn"]
        mask = pareto(cnn[cost].to_numpy(), cnn["test_f1_macro"].to_numpy())
        front = cnn[mask].sort_values(cost)
        best = cnn["test_f1_macro"].max()
        ax.axhspan(best - tol, best + 0.004, color="#ebeae5", zorder=0)
        if len(front) > 1:
            ax.step(front[cost], front["test_f1_macro"], where="post", color=MUTED,
                    linestyle="--", linewidth=0.9, zorder=1)
        for fam in ("red", "green"):
            f = cnn[cnn["family"] == fam]
            _, color, marker = FAMILIES[fam]
            ax.errorbar(f[cost], f["test_f1_macro"], yerr=f["f1_std"], fmt="none",
                        ecolor=color, elinewidth=0.8, alpha=0.6, zorder=2)
            ax.scatter(f[cost], f["test_f1_macro"], s=34, color=color, marker=marker,
                       edgecolors="white", linewidths=1.2, zorder=3)
        ok = cnn[cnn["test_f1_macro"] >= best - tol]
        s = ok.loc[ok[cost].idxmin()]
        ax.scatter([s[cost]], [s["test_f1_macro"]], s=170, facecolors="none", edgecolors=INK,
                   linewidths=1.1, zorder=4)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(br))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, p: ""))
        ax.yaxis.set_major_formatter(FuncFormatter(br))
        lo = cnn["test_f1_macro"].min()
        ax.set_ylim(lo - (best - lo) * 0.25 - 0.005, best + (best - lo) * 0.12 + 0.006)
        xmin, xmax = cnn[cost].min(), cnn[cost].max()
        ax.set_xlim(xmin / 1.8, xmax * 2.2)
        ax.set_title(title, loc="left", color=INK, weight="bold")
        style(ax)
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        place_labels(ax, cnn[cost].to_numpy(), cnn["test_f1_macro"].to_numpy(),
                     cnn["f1_std"].fillna(0).to_numpy(), [SHORT[m] for m in cnn["model"]], fig,
                     line=(front[cost].to_numpy(), front["test_f1_macro"].to_numpy()))
    for ax in axes[1]:
        ax.set_xlabel(xlabel, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("F1 macro no teste", color=INK)
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="", markersize=7, label=l)
               for k, (l, c, m) in FAMILIES.items() if k != "wnn"]
    handles += [plt.Line2D([], [], color=MUTED, linestyle="--", linewidth=1, label="Fronteira de Pareto"),
                Rectangle((0, 0), 1, 1, facecolor="#ebeae5", edgecolor="none",
                          label="F1 até 2 pontos abaixo do melhor"),
                plt.Line2D([], [], color=INK, marker="o", markerfacecolor="none", linestyle="",
                           markersize=11, label=circle_label)]
    fig.tight_layout(h_pad=1.4, w_pad=1.2, rect=(0, 0.07, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0), fontsize=9, columnspacing=1.2, handletextpad=0.5)
    save(fig, name)


def fig_resultados():
    agg = load_results()
    fig_tradeoff(agg, "train_net_energy_kwh", "Energia de treino líquida (kWh)",
                 "Sweet spot (menor energia na faixa)", "fig_f1_energia_treino.png")
    fig_tradeoff(agg, "cpu_latency_ms", "Latência em CPU por imagem (ms)",
                 "Menor latência na faixa", "fig_f1_latencia_cpu.png")
    fig_tradeoff(agg, "test_energy_per_image_j", "Energia de inferência por imagem (J)",
                 "Menor energia na faixa", "fig_f1_energia_inferencia.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=["conceituais", "resultados"])
    args = p.parse_args()
    if args.only != "resultados":
        print("Figuras conceituais:")
        fig_conv_separavel()
        fig_termometro()
        fig_wisard()
        fig_pareto_exemplo()
    if args.only != "conceituais":
        print("Figuras de resultados:")
        fig_resultados()


if __name__ == "__main__":
    main()
