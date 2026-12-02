"""Converte os datasets brutos (como vêm do Kaggle) para pastas por classe.

Saída, lida diretamente por src/train.py e src/train_wnn.py:
    data/<dataset>/<classe>/*.jpg                  (sem divisão oficial)
    data/<dataset>/{train,val,test}/<classe>/*.jpg (com divisão oficial)

Uso:
    python scripts/prepare_datasets.py plantvillage
    python scripts/prepare_datasets.py all
    python scripts/prepare_datasets.py fieldplant --raw raw/fieldplant --out data/fieldplant

Por padrão lê de raw/<dataset> e grava em data/<dataset>. As imagens são
ligadas por *hard link* quando possível (sem ocupar espaço extra); se o sistema
de arquivos não permitir, são copiadas.
"""

import argparse
import csv
import json
import os
import random
import re
import shutil
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_ALIASES = {"train": "train", "training": "train",
                 "val": "val", "valid": "val", "validation": "val",
                 "test": "test", "testing": "test"}


# --------------------------------------------------------------------------- #
# Utilitários
# --------------------------------------------------------------------------- #
def slug(name):
    """'Tomato___Late_blight' → 'tomato_late_blight' (nomes de classe consistentes entre splits)."""
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def is_image(p):
    return p.is_file() and p.suffix.lower() in IMG_EXT


def place(src, dst):
    """Hard link (sem espaço extra); se não der, copia."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def class_dirs(d):
    """Subpastas de `d` que contêm imagens diretamente."""
    return [c for c in sorted(d.iterdir()) if c.is_dir() and any(is_image(f) for f in c.iterdir())]


def bfs_dirs(root, max_depth=5):
    frontier = [(root, 0)]
    while frontier:
        d, depth = frontier.pop(0)
        yield d, depth
        if depth < max_depth:
            frontier += [(c, depth + 1) for c in sorted(d.iterdir()) if c.is_dir()]


def find_split_dirs(raw):
    """Procura uma pasta com subpastas train/val/test que tenham classes dentro."""
    for d, _ in bfs_dirs(raw):
        splits = {}
        for c in d.iterdir():
            if c.is_dir() and c.name.lower() in SPLIT_ALIASES and len(class_dirs(c)) >= 2:
                splits[SPLIT_ALIASES[c.name.lower()]] = c
        if "train" in splits:
            return splits
    return None


def find_class_root(raw, min_classes=2):
    """Primeira pasta (busca em largura) que tem >= min_classes subpastas de imagens."""
    for d, _ in bfs_dirs(raw):
        if len(class_dirs(d)) >= min_classes:
            return d
    raise FileNotFoundError(f"Nenhuma pasta com subpastas de classes encontrada em {raw}")


def write_stats(out):
    """Conta imagens por split e classe, grava stats.json e imprime um resumo."""
    stats = defaultdict(dict)
    split_dirs = [d for d in out.iterdir() if d.is_dir() and d.name in ("train", "val", "test")]
    for split_dir in split_dirs or [out]:
        split = split_dir.name if split_dirs else "all"
        for cls in class_dirs(split_dir):
            stats[split][cls.name] = sum(1 for f in cls.iterdir() if is_image(f))
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    all_classes = sorted({c for s in stats.values() for c in s})
    print(f"\n{out}: {len(all_classes)} classes")
    header = "".join(f"{s:>8}" for s in stats)
    print(f"  {'classe':<45}{header}")
    for c in all_classes:
        print(f"  {c[:45]:<45}" + "".join(f"{stats[s].get(c, 0):>8}" for s in stats))
    print(f"  {'TOTAL':<45}" + "".join(f"{sum(stats[s].values()):>8}" for s in stats))

    if len(stats) > 1:
        for s in stats:
            missing = set(all_classes) - set(stats[s])
            if missing:
                print(f"  ⚠ classes ausentes em '{s}': {sorted(missing)}")
    small = [c for c in all_classes if sum(stats[s].get(c, 0) for s in stats) < 20]
    if small:
        print(f"  ⚠ classes com menos de 20 imagens (considere remover ou agrupar): {small}")


# --------------------------------------------------------------------------- #
# Pastas por classe (PlantVillage, PlantDoc)
# --------------------------------------------------------------------------- #
def prepare_imagefolder(raw, out):
    splits = find_split_dirs(raw)
    if splits:
        print(f"divisão oficial encontrada: {', '.join(f'{k}={v}' for k, v in splits.items())}")
        for split, split_dir in splits.items():
            for cls in class_dirs(split_dir):
                for img in cls.iterdir():
                    if is_image(img):
                        place(img, out / split / slug(cls.name) / img.name)
    else:
        root = find_class_root(raw)
        print(f"pasta de classes encontrada: {root}")
        for cls in class_dirs(root):
            for img in cls.iterdir():
                if is_image(img):
                    place(img, out / slug(cls.name) / img.name)


# --------------------------------------------------------------------------- #
# Cassava (train_images/ + train.csv + label_num_to_disease_map.json)
# --------------------------------------------------------------------------- #
def prepare_cassava(raw, out):
    csv_path = next(raw.rglob("train.csv"), None)
    map_path = next(raw.rglob("label_num_to_disease_map.json"), None)
    if csv_path is None:
        raise FileNotFoundError(f"train.csv não encontrado em {raw}")
    img_dir = next((d for d in raw.rglob("train_images") if d.is_dir()), csv_path.parent / "train_images")

    names = {}
    if map_path:
        with open(map_path, encoding="utf-8") as f:
            names = {int(k): slug(v) for k, v in json.load(f).items()}

    missing = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = int(row["label"])
            src = img_dir / row["image_id"]
            if not src.exists():
                missing += 1
                continue
            place(src, out / names.get(label, f"class_{label}") / src.name)
    if missing:
        print(f"⚠ {missing} imagens do CSV não encontradas em {img_dir}")


# --------------------------------------------------------------------------- #
# Detecção → classificação (FieldPlant): recorta cada folha anotada
# --------------------------------------------------------------------------- #
def split_of(path):
    for part in reversed(path.parts):
        if part.lower() in SPLIT_ALIASES:
            return SPLIT_ALIASES[part.lower()]
    return None


def find_image(folder, name):
    p = folder / name
    if p.exists():
        return p
    return next((q for q in folder.rglob(Path(name).name) if is_image(q)), None)


def read_coco(raw):
    records = []
    for jp in raw.rglob("*.json"):
        try:
            with open(jp, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(data, dict) or not {"images", "annotations", "categories"} <= data.keys():
            continue
        cats = {c["id"]: c["name"] for c in data["categories"]}
        boxes = defaultdict(list)
        for a in data["annotations"]:
            x, y, w, h = a["bbox"]
            boxes[a["image_id"]].append((cats[a["category_id"]], x, y, x + w, y + h))
        for im in data["images"]:
            path = find_image(jp.parent, im["file_name"])
            if path and boxes.get(im["id"]):
                records.append((path, split_of(jp), boxes[im["id"]]))
    return records


def read_yolo_names(raw):
    yaml_path = next(raw.rglob("data.yaml"), None)
    if yaml_path is None:
        return None
    text = yaml_path.read_text(encoding="utf-8")
    try:
        import yaml
        names = yaml.safe_load(text)["names"]
        return list(names.values()) if isinstance(names, dict) else list(names)
    except ImportError:
        m = re.search(r"names:\s*\[(.*?)\]", text, re.S)
        if m:
            return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
        return re.findall(r"^\s*(?:-|\d+:)\s*['\"]?(.+?)['\"]?\s*$",
                          text.split("names:", 1)[1], re.M)


def read_yolo(raw):
    names = read_yolo_names(raw)
    if not names:
        return []
    records = []
    for lbl in raw.rglob("*.txt"):
        if lbl.parent.name != "labels":
            continue
        img_dir = lbl.parent.parent / "images"
        img = next((img_dir / f"{lbl.stem}{e}" for e in IMG_EXT if (img_dir / f"{lbl.stem}{e}").exists()), None)
        if img is None:
            continue
        with Image.open(img) as im:
            W, H = im.size
        boxes = []
        for line in lbl.read_text().split("\n"):
            parts = line.split()
            if len(parts) != 5:  # ignora polígonos/segmentação
                continue
            c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
            boxes.append((names[c], (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
        if boxes:
            records.append((img, split_of(lbl), boxes))
    return records


def read_voc(raw):
    records = []
    for xp in raw.rglob("*.xml"):
        try:
            root = ET.parse(xp).getroot()
        except ET.ParseError:
            continue
        if root.tag != "annotation":
            continue
        fname = root.findtext("filename") or f"{xp.stem}.jpg"
        img = find_image(xp.parent, fname)
        boxes = []
        for obj in root.iter("object"):
            bb = obj.find("bndbox")
            boxes.append((obj.findtext("name"), *(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))))
        if img and boxes:
            records.append((img, split_of(xp), boxes))
    return records


def read_csv_boxes(raw):
    """CSV com uma linha por caixa, como o export "TensorFlow CSV" do Roboflow:
    filename,width,height,class,xmin,ymin,xmax,ymax (coordenadas em pixels)."""
    records = []
    for cp in raw.rglob("*.csv"):
        with open(cp, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            cols = {c.strip().lower(): c for c in (reader.fieldnames or [])}
            fcol = next((cols[c] for c in ("filename", "file_name", "image", "image_id", "file") if c in cols), None)
            ccol = next((cols[c] for c in ("class", "label", "class_name", "category", "name") if c in cols), None)
            if not fcol or not ccol or not {"xmin", "ymin", "xmax", "ymax"} <= cols.keys():
                continue
            boxes = defaultdict(list)
            for row in reader:
                boxes[row[fcol]].append(
                    (row[ccol], *(float(row[cols[k]]) for k in ("xmin", "ymin", "xmax", "ymax"))))
        for fname, b in boxes.items():
            img = find_image(cp.parent, fname)
            if img:
                records.append((img, split_of(cp), b))
    return records


def prepare_detection(raw, out, margin=0.05, min_size=32, seed=42):
    readers = (("COCO", read_coco), ("YOLO", read_yolo), ("Pascal VOC", read_voc), ("CSV", read_csv_boxes))
    for fmt, reader in readers:
        records = reader(raw)
        if records:
            print(f"anotações no formato {fmt}: {len(records)} imagens")
            break
    else:
        raise FileNotFoundError(f"Nenhuma anotação COCO/YOLO/VOC/CSV encontrada em {raw}")

    # Sem divisão oficial — ou só uma pasta "train" (ex.: export do FieldPlant) —:
    # divide POR IMAGEM (70/15/15) antes de recortar, para que folhas da mesma
    # foto não caiam em treino e teste ao mesmo tempo.
    if {s for _, s, _ in records} <= {None, "train"}:
        # Estratificado pela classe predominante de cada foto, para que classes
        # raras também apareçam em validação e teste.
        rng = random.Random(seed)
        by_class = defaultdict(list)
        for i, (_, _, boxes) in enumerate(records):
            by_class[Counter(slug(b[0]) for b in boxes).most_common(1)[0][0]].append(i)
        split_by_idx = {}
        for idx in by_class.values():
            rng.shuffle(idx)
            n_test = round(0.15 * len(idx))
            n_val = round(0.15 * len(idx))
            split_by_idx.update({i: "test" for i in idx[:n_test]})
            split_by_idx.update({i: "val" for i in idx[n_test:n_test + n_val]})
        records = [(p, split_by_idx.get(i, "train"), b) for i, (p, _, b) in enumerate(records)]
        print("sem divisão oficial: dividido 70/15/15 por imagem, estratificado pela classe predominante")

    skipped = Counter()
    for img_path, split, boxes in records:
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            W, H = im.size
            for i, (cls, x1, y1, x2, y2) in enumerate(boxes):
                mx, my = (x2 - x1) * margin, (y2 - y1) * margin
                box = (max(0, int(x1 - mx)), max(0, int(y1 - my)), min(W, int(x2 + mx)), min(H, int(y2 + my)))
                if min(box[2] - box[0], box[3] - box[1]) < min_size:
                    skipped["pequena demais"] += 1
                    continue
                dst = out / (split or "train") / slug(cls) / f"{img_path.stem}_{i}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.crop(box).save(dst, quality=95)
    if skipped:
        print(f"recortes ignorados: {dict(skipped)} (lado < {min_size}px)")


# --------------------------------------------------------------------------- #
DATASETS = {
    "plantvillage": prepare_imagefolder,
    "plantdoc": prepare_imagefolder,
    "cassava": prepare_cassava,
    "fieldplant": prepare_detection,
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=[*DATASETS, "all"])
    p.add_argument("--raw", help="pasta com o download bruto (padrão: raw/<dataset>)")
    p.add_argument("--out", help="pasta de saída (padrão: data/<dataset>)")
    p.add_argument("--overwrite", action="store_true", help="apaga a saída antes de preparar")
    args = p.parse_args()

    names = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for name in names:
        raw = Path(args.raw or f"raw/{name}")
        out = Path(args.out or f"data/{name}")
        if not raw.exists():
            print(f"[{name}] pulando: {raw} não existe (rode scripts/download_datasets.sh)")
            continue
        if out.exists() and args.overwrite:
            shutil.rmtree(out)
        print(f"\n[{name}] {raw} → {out}")
        DATASETS[name](raw, out)
        write_stats(out)


if __name__ == "__main__":
    main()
