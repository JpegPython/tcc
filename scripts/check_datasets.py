"""Confere se os datasets em data/ foram baixados e preparados corretamente.

Uso (na DGX, pelo container):
    bash scripts/dgx.sh cpu python scripts/check_datasets.py
    bash scripts/dgx.sh cpu python scripts/check_datasets.py plantdoc

Para cada dataset, verifica:
  1. nº de classes e de imagens contra o tamanho oficial do dataset;
  2. se todas as imagens abrem (arquivos corrompidos / download incompleto);
  3. se toda classe aparece em todos os splits;
  4. vazamento: imagens idênticas (mesmo conteúdo) em splits diferentes;
  5. classes pequenas;
  6. se o loader do treino (src/common.load_splits) consegue montar os splits.
Termina com OK / AVISO / ERRO por dataset.
"""

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Tamanho oficial: (nº de classes, nº(s) de imagens aceitos). None = sem valor de referência exato.
# O segundo valor é a contagem depois de --dedupe (medida na DGX em 17/11/2026).
EXPECTED = {
    "plantvillage": (15, (20638, 20624)),  # emmarex/plantdisease; 14 duplicatas
    "plantdoc": (27, (2552, 2540)),        # 2.316 treino + 236 teste; 12 cópias removidas do treino
    "cassava": (5, (21397,)),              # train.csv da competição; sem duplicatas
    "fieldplant": (27, None),              # 27 classes no artigo; nº de recortes depende do filtro
}
SMALL_CLASS = 20


def collect(root):
    """Lista (split, classe, caminho) de um dataset preparado."""
    splits = [d for d in sorted(root.iterdir()) if d.is_dir() and d.name in ("train", "val", "test")]
    items = []
    for split_dir in splits or [root]:
        split = split_dir.name if splits else "all"
        for cls in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            items += [(split, cls.name, p) for p in cls.iterdir() if p.suffix.lower() in IMG_EXT]
    return items


def inspect(path):
    """(hash do conteúdo, tamanho da imagem ou None se corrompida)."""
    data = path.read_bytes()
    digest = hashlib.md5(data).hexdigest()
    try:
        with Image.open(path) as im:
            im.verify()  # checa a integridade do arquivo
        with Image.open(path) as im:
            im.load()    # decodifica de fato (pega JPEG truncado)
            return digest, im.size
    except Exception:
        return digest, None


SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2, "all": 3}


def remove_duplicates(items, results):
    """Mantém UMA cópia de cada conteúdo, preferindo test > val > train.

    Assim o teste oficial fica intacto e as cópias somem do treino (sem
    vazamento). Em datasets sem divisão ("all"), remove as cópias extras, que
    poderiam cair em treino e teste na divisão aleatória do loader.
    As imagens em data/ são hard links: apagar aqui não afeta nada fora de data/.
    """
    groups = defaultdict(list)
    for (split, _, path), (digest, _) in zip(items, results):
        groups[digest].append((SPLIT_PRIORITY.get(split, 9), str(path), path))
    removed = 0
    for copies in groups.values():
        for _, _, path in sorted(copies)[1:]:
            path.unlink()
            removed += 1
    return removed


def check(name, root, workers, dedupe=False):
    print(f"\n{'=' * 70}\n{name}  ({root})\n{'=' * 70}")
    if not root.is_dir():
        print("  ERRO: pasta não existe (dataset não baixado/preparado)")
        return "ERRO"
    items = collect(root)
    if not items:
        print("  ERRO: nenhuma imagem encontrada")
        return "ERRO"

    status = "OK"
    classes = sorted({c for _, c, _ in items})
    splits = sorted({s for s, _, _ in items})

    # 1. tamanho
    exp_classes, exp_total = EXPECTED.get(name, (None, None))
    print(f"  [1] {len(classes)} classes, {len(items)} imagens, splits: {', '.join(splits)}")
    if exp_classes is not None and len(classes) != exp_classes:
        print(f"      AVISO: esperado {exp_classes} classes")
        status = "AVISO"
    if exp_total is not None and len(items) not in exp_total:
        print(f"      AVISO: esperado {' ou '.join(map(str, exp_total))} imagens "
              f"(diferença de {len(items) - exp_total[0]:+d} em relação ao original)")
        status = "AVISO"

    # 2. integridade + hashes
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(inspect, (p for _, _, p in items)))
    bad = [p for (_, _, p), (_, size) in zip(items, results) if size is None]
    sizes = [size for _, size in results if size]
    print(f"  [2] imagens corrompidas: {len(bad)}", end="")
    if sizes:
        widths = sorted(w for w, _ in sizes)
        print(f" | largura min/mediana/max: {widths[0]}/{widths[len(widths) // 2]}/{widths[-1]} px")
    else:
        print()
    if bad:
        status = "ERRO"
        for p in bad[:5]:
            print(f"      ERRO: {p}")

    # 3. classes em todos os splits
    per_split = defaultdict(Counter)
    for s, c, _ in items:
        per_split[s][c] += 1
    missing = {s: sorted(set(classes) - set(per_split[s])) for s in splits}
    missing = {s: m for s, m in missing.items() if m}
    print(f"  [3] classes ausentes em algum split: {missing or 'nenhuma'}")
    if missing:
        status = "AVISO" if status == "OK" else status

    # 4. vazamento entre splits (conteúdo idêntico)
    where = defaultdict(set)
    for (s, _, _), (digest, _) in zip(items, results):
        where[digest].add(s)
    leaks = sum(1 for v in where.values() if len(v) > 1)
    dups = len(items) - len(where)
    print(f"  [4] imagens idênticas em splits diferentes: {leaks} | duplicatas no total: {dups}")
    if dedupe and dups:
        removed = remove_duplicates(items, results)
        print(f"      --dedupe: {removed} cópias removidas (mantida 1 por conteúdo, preferindo o teste)."
              f" Rode de novo para conferir.")
    elif leaks:
        print("      AVISO: o mesmo conteúdo em treino e teste infla a acurácia (corrija com --dedupe)")
        status = "AVISO" if status == "OK" else status

    # 5. classes pequenas
    totals = Counter(c for _, c, _ in items)
    small = {c: n for c, n in sorted(totals.items(), key=lambda kv: kv[1]) if n < SMALL_CLASS}
    smallest = ", ".join(f"{c}={n}" for c, n in sorted(totals.items(), key=lambda kv: kv[1])[:3])
    print(f"  [5] classes com < {SMALL_CLASS} imagens: {small or 'nenhuma'} | menores: {smallest}")
    if small:
        status = "AVISO" if status == "OK" else status

    # 6. loader do treino
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
        from common import load_splits
        tr, va, te, cl = load_splits(root)
        print(f"  [6] loader do treino: treino={len(tr)} val={len(va)} teste={len(te)} classes={len(cl)}")
    except ImportError:
        print("  [6] loader do treino: pulado (rode pelo container: bash scripts/dgx.sh cpu ...)")
    except Exception as e:
        print(f"  [6] ERRO no loader do treino: {e}")
        status = "ERRO"

    print(f"  => {status}")
    return status


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="*", default=list(EXPECTED))
    p.add_argument("--data-dir", default="data")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--dedupe", action="store_true",
                   help="remove imagens duplicadas, mantendo 1 cópia (preferindo o teste)")
    args = p.parse_args()

    summary = {name: check(name, Path(args.data_dir) / name, args.workers, args.dedupe)
               for name in args.datasets}
    print(f"\n{'=' * 70}\nRESUMO")
    for name, status in summary.items():
        print(f"  {name:<14} {status}")


if __name__ == "__main__":
    main()
