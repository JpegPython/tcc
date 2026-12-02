"""Figura com exemplos de imagens de cada conjunto de dados (laboratório x in loco).

Roda onde estão as imagens (na DGX), dentro do container:
    bash scripts/dgx.sh cpu python scripts/make_dataset_grid.py

Gera figuras/fig_exemplos_datasets.png: uma linha por conjunto, com uma imagem de
cada uma de 4 classes diferentes (sorteadas com semente fixa, para ser reproduzível).

Versão usada no TCC (troca duas fotos do PlantDoc que tinham marca d'água):
    bash scripts/dgx.sh cpu python scripts/make_dataset_grid.py --seed 3 \
        --trocar plantdoc:tomato_leaf:2 plantdoc:apple_scab_leaf
"""

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# (pasta em data/, rótulo da linha, classes preferidas: uma saudável + doenças visíveis)
DATASETS = [
    ("plantvillage", "PlantVillage\n(laboratório)",
     ["tomato_healthy", "tomato_late_blight", "potato_early_blight", "pepper_bell_bacterial_spot"]),
    ("plantdoc", "PlantDoc\n(in loco)",
     ["tomato_leaf", "tomato_leaf_late_blight", "corn_rust_leaf", "apple_scab_leaf"]),
    ("fieldplant", "FieldPlant\n(in loco)",
     ["tomato_healthy", "tomato_blight_leaf", "corn_rust_leaf", "cassava_mosaic"]),
    ("cassava", "Cassava\n(in loco)",
     ["healthy", "cassava_mosaic_disease_cmd", "cassava_brown_streak_disease_cbsd",
      "cassava_bacterial_blight_cbb"]),
]


def classes_of(root):
    """{classe: [imagens]} varrendo <root>/<split>/<classe>/ ou <root>/<classe>/."""
    out = {}
    for img in root.rglob("*"):
        if img.suffix.lower() in EXT:
            out.setdefault(img.parent.name, []).append(img)
    return out


def pick(classes, preferred, n, rng):
    names = [c for c in preferred if c in classes]
    others = sorted(set(classes) - set(names))
    rng.shuffle(others)
    names = (names + others)[:n]
    return [(c, rng.choice(sorted(classes[c]))) for c in names]


def square(path, size=320):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    return img.resize((size, size), Image.BILINEAR)


# Rótulos em português para as classes mostradas (as demais usam o nome original)
PT = {
    "tomato_healthy": "tomate, saudável",
    "tomato_leaf": "tomate, saudável",
    "tomato_late_blight": "tomate, requeima",
    "tomato_leaf_late_blight": "tomate, requeima",
    "tomato_blight_leaf": "tomate, crestamento",
    "potato_early_blight": "batata, pinta-preta",
    "pepper_bell_bacterial_spot": "pimentão, mancha bact.",
    "corn_rust_leaf": "milho, ferrugem",
    "apple_scab_leaf": "maçã, sarna",
    "cassava_mosaic": "mandioca, mosaico",
    "healthy": "mandioca, saudável",
    "cassava_mosaic_disease_cmd": "mandioca, mosaico",
    "cassava_brown_streak_disease_cbsd": "mandioca, estria-marrom",
    "cassava_bacterial_blight_cbb": "mandioca, bacteriose",
}


def label(cls):
    return PT.get(cls, cls.replace("_", " "))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--n", type=int, default=4, help="imagens por conjunto")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=str(ROOT / "figuras" / "fig_exemplos_datasets.png"))
    p.add_argument("--trocar", nargs="*", default=[], metavar="CONJUNTO:CLASSE[:N]",
                   help="sorteia de novo só estas células, mantendo as demais iguais "
                        "(ex.: plantdoc:tomato_leaf plantdoc:apple_scab_leaf:2). "
                        "N muda a tentativa (1, 2, 3...) se a nova foto também não servir")
    args = p.parse_args()

    trocar = {}
    for spec in args.trocar:
        parts = spec.split(":")
        trocar[(parts[0], parts[1])] = int(parts[2]) if len(parts) > 2 else 1

    rng = random.Random(args.seed)
    rows = []
    for folder, title, preferred in DATASETS:
        root = Path(args.data) / folder
        if not root.is_dir():
            print(f"  aviso: {root} não existe, linha ignorada")
            continue
        classes = classes_of(root)
        items = pick(classes, preferred, args.n, rng)
        for i, (cls, path) in enumerate(items):
            if (folder, cls) in trocar:  # sorteio próprio da célula: não altera as outras
                k = trocar.pop((folder, cls))
                cell_rng = random.Random(f"{args.seed}:{folder}:{cls}:{k}")
                options = [f for f in sorted(classes[cls]) if f != path]
                items[i] = (cls, cell_rng.choice(options))
        rows.append((title, items))
    for folder, cls in trocar:
        print(f"  aviso: célula {folder}:{cls} não está na figura")

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"]})
    fig, axes = plt.subplots(len(rows), args.n, figsize=(6.3, 1.75 * len(rows) + 0.2),
                             squeeze=False)
    for r, (title, items) in enumerate(rows):
        for c in range(args.n):
            ax = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
            if c < len(items):
                cls, path = items[c]
                ax.imshow(square(path))
                ax.set_xlabel(label(cls), fontsize=8.5, labelpad=2)
                print(f"  {title.splitlines()[0]:<13} {cls:<40} {path.name}")
        axes[r][0].set_ylabel(title, fontsize=10, rotation=90, labelpad=6)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    Path(args.out).parent.mkdir(exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"figura salva em {args.out}")


if __name__ == "__main__":
    main()
