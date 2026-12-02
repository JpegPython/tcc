"""Fase 3: busca de ajustes (tuning) dos candidatos e confirmação das vencedoras.

Uso (na DGX, com a GPU 3 reservada):
    bash scripts/dgx.sh -d f3-busca 3 python src/tune.py search
    bash scripts/dgx.sh -d f3-confirma 3 python src/tune.py confirm
    bash scripts/dgx.sh cpu python src/tune.py report

    python src/tune.py search --dry-run            # só lista o que rodaria
    python src/tune.py search --only wnn            # só a WiSARD
    python src/tune.py search --datasets plantdoc   # só um dataset

Etapas:
  search   roda a grade de ajustes com UMA seed (tag "tuning").
  confirm  para cada candidato, escolhe na VALIDAÇÃO duas vencedoras:
             - "melhor": maior F1 de validação;
             - "barata": menor energia líquida de treino entre as que ficam a até
               --tolerance pontos da melhor (o critério do sweet spot);
           e roda cada uma com 3 seeds (tag "final"), para entrar na análise ao
           lado da fase 1. A configuração original da fase 1 também concorre;
           se ela vencer, não precisa rodar de novo (já tem 3 seeds).
  report   resume o custo da busca e as vencedoras.

Retoma de onde parou: execuções que já estão no results/summary.csv são puladas.
Argumentos desconhecidos são repassados aos scripts de treino
(ex.: --gpu-mem-fraction 0.35, --idle-seconds 10).
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "results" / "summary.csv"

# Candidatos escolhidos na análise da fase 1 (docs/plano-experimental.md):
# perto do melhor F1, com bem menos energia. No PlantVillage as CNNs saturaram,
# então só a WiSARD é ajustada lá.
CNN_CANDIDATES = {
    "plantdoc": ["mobilenet_v2", "mobilenet_v3_large", "resnet18"],
    "fieldplant": ["resnet18", "mobilenet_v2", "mobilenet_v3_large"],
    "cassava": ["mobilenet_v2", "mobilenet_v3_large", "mobilenet_v3_small"],
}
WNN_DATASETS = ["plantdoc", "fieldplant", "cassava", "plantvillage"]

# pasta e argumentos de dados de cada dataset; nome com que aparece no summary
DATA = {
    "plantdoc": ("data/plantdoc", []),
    "fieldplant": ("data/fieldplant", ["--min-class-images", "30"]),
    "cassava": ("data/cassava", []),
    "plantvillage": ("data/plantvillage", []),
}
RESULT_NAME = {"fieldplant": "fieldplant-min30"}

CNN_EPOCHS = 30  # todas as configurações da fase 3; a fase 1 usou 20
# Backbone congelado treina só a última camada: lr maior (1e-3) é o adequado.
CNN_GRID = [
    {"img_size": size, "freeze": freeze, "lr": lr}
    for size in (224, 160, 128)
    for freeze, lr in ((False, 1e-4), (False, 3e-4), (True, 1e-3))
]
WNN_GRID = [
    {"tuple_size": n, "color": color, "img_size": size}
    for n in (8, 12, 16, 24)
    for color in ("rgb", "hsv")
    for size in (32, 64)
]
SEARCH_SEED = 1
CONFIRM_SEEDS = (1, 2, 3)
COMMON = ["--workers", "8"]


# --------------------------------------------------------------------------- #
# Identificação das execuções
# --------------------------------------------------------------------------- #
def wnn_model_name(cfg):
    return f"wisard-n{cfg['tuple_size']}-t8-{cfg['color']}"


def cnn_key(tag, dataset, model, cfg, seed):
    return ("cnn", tag, RESULT_NAME.get(dataset, dataset), model,
            int(cfg["img_size"]), bool(cfg["freeze"]), float(cfg["lr"]), CNN_EPOCHS, int(seed))


def wnn_key(tag, dataset, cfg, seed):
    return ("wnn", tag, RESULT_NAME.get(dataset, dataset), wnn_model_name(cfg),
            int(cfg["img_size"]), int(seed))


def load_summary():
    if not SUMMARY.exists():
        return pd.DataFrame()
    df = pd.read_csv(SUMMARY)
    for col in ("lr", "epochs_max"):
        if col not in df.columns:
            df[col] = float("nan")
    return df


def done_keys(df):
    keys = set()
    for r in df.itertuples(index=False):
        if str(r.model).startswith("wisard"):
            keys.add(("wnn", r.tag, r.dataset, r.model, int(r.img_size), int(r.seed)))
        elif pd.notna(r.lr) and pd.notna(r.epochs_max):
            keys.add(("cnn", r.tag, r.dataset, r.model, int(r.img_size),
                      str(r.freeze_backbone) in ("True", "true", "1"), float(r.lr),
                      int(r.epochs_max), int(r.seed)))
    return keys


# --------------------------------------------------------------------------- #
# Comandos
# --------------------------------------------------------------------------- #
def cnn_cmd(dataset, model, cfg, seed, tag, extra):
    path, data_args = DATA[dataset]
    cmd = [sys.executable, "src/train.py", "--data-dir", path, *data_args, "--model", model,
           "--img-size", str(cfg["img_size"]), "--lr", f"{cfg['lr']:g}", "--epochs", str(CNN_EPOCHS),
           "--seed", str(seed), "--tag", tag, *COMMON]
    if cfg["freeze"]:
        cmd.append("--freeze-backbone")
    return cmd + extra


def wnn_cmd(dataset, cfg, seed, tag, extra):
    path, data_args = DATA[dataset]
    return [sys.executable, "src/train_wnn.py", "--data-dir", path, *data_args,
            "--tuple-size", str(cfg["tuple_size"]), "--color", cfg["color"],
            "--img-size", str(cfg["img_size"]), "--seed", str(seed), "--tag", tag, *COMMON] + extra


def run_all(jobs, dry_run):
    """jobs: lista de (descrição, chave, comando). Pula o que já está no summary."""
    done = done_keys(load_summary())
    pending = [(d, k, c) for d, k, c in jobs if k not in done]
    print(f"{len(jobs)} execuções na lista | {len(jobs) - len(pending)} já feitas | {len(pending)} a rodar")
    failed = []
    for i, (desc, _, cmd) in enumerate(pending, 1):
        print(f"\n[{i}/{len(pending)}] {desc}", flush=True)
        if dry_run:
            print("   " + " ".join(cmd[1:]))
            continue
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            print(f"!!! falhou: {desc}", flush=True)
            failed.append(desc)
    if failed:
        print(f"\n{len(failed)} falhas (rode de novo para tentar só elas):")
        for desc in failed:
            print(f"  - {desc}")


# --------------------------------------------------------------------------- #
# Etapas
# --------------------------------------------------------------------------- #
def search_jobs(args, extra):
    jobs = []
    if args.only in (None, "cnn"):
        for ds, models in CNN_CANDIDATES.items():
            if args.datasets and ds not in args.datasets:
                continue
            for model in models:
                for cfg in CNN_GRID:
                    desc = f"busca {ds} {model} {cfg}"
                    jobs.append((desc, cnn_key("tuning", ds, model, cfg, SEARCH_SEED),
                                 cnn_cmd(ds, model, cfg, SEARCH_SEED, "tuning", extra)))
    if args.only in (None, "wnn"):
        for ds in WNN_DATASETS:
            if args.datasets and ds not in args.datasets:
                continue
            for cfg in WNN_GRID:
                desc = f"busca {ds} wisard {cfg}"
                jobs.append((desc, wnn_key("tuning", ds, cfg, SEARCH_SEED),
                             wnn_cmd(ds, cfg, SEARCH_SEED, "tuning", extra)))
    return jobs


def candidate_rows(df, dataset, model):
    """Execuções seed 1 que concorrem: a busca (tuning) e a configuração original
    da fase 1 (tag final, sem lr gravado). Uma linha por configuração."""
    name = RESULT_NAME.get(dataset, dataset)
    d = df[(df["dataset"] == name) & (df["seed"] == SEARCH_SEED)]
    if model == "wisard":
        d = d[d["model"].astype(str).str.startswith("wisard")]
    else:
        d = d[d["model"] == model]
    phase1 = (d["tag"] == "final") & d["lr"].isna()
    return d[(d["tag"] == "tuning") | phase1].assign(fase1=phase1)


def pick_winners(rows, tolerance):
    rows = rows.dropna(subset=["val_f1_macro"])
    if rows.empty:
        return {}
    best = rows.loc[rows["val_f1_macro"].idxmax()]
    energy = "train_net_energy_kwh" if rows["train_net_energy_kwh"].notna().all() else "train_energy_kwh"
    ok = rows[rows["val_f1_macro"] >= best["val_f1_macro"] - tolerance]
    cheap = ok.loc[ok[energy].idxmin()]
    return {"melhor": best, "barata": cheap}


def describe(r):
    base = f"{r['model']} {int(r['img_size'])}px"
    if r.get("fase1"):
        return base + " (config. da fase 1)"
    if str(r["model"]).startswith("wisard"):
        return base
    frozen = " congelado" if str(r["freeze_backbone"]) in ("True", "true", "1") else ""
    return f"{base}{frozen} lr={r['lr']:g}"


def row_to_cfg(r):
    if str(r["model"]).startswith("wisard"):
        n = int(str(r["model"]).split("-n")[1].split("-")[0])
        color = str(r["model"]).rsplit("-", 1)[1]
        return {"tuple_size": n, "color": color, "img_size": int(r["img_size"])}
    return {"img_size": int(r["img_size"]), "freeze": str(r["freeze_backbone"]) in ("True", "true", "1"),
            "lr": float(r["lr"])}


def winners(df, tolerance):
    """{(dataset, modelo): {"melhor": linha, "barata": linha}}"""
    out = {}
    for ds, models in CNN_CANDIDATES.items():
        for model in models:
            out[(ds, model)] = pick_winners(candidate_rows(df, ds, model), tolerance)
    for ds in WNN_DATASETS:
        out[(ds, "wisard")] = pick_winners(candidate_rows(df, ds, "wisard"), tolerance)
    return out


def confirm_jobs(args, extra):
    df = load_summary()
    jobs = []
    for (ds, model), wins in winners(df, args.tolerance).items():
        if args.datasets and ds not in args.datasets:
            continue
        if args.only and (model == "wisard") != (args.only == "wnn"):
            continue
        seen = set()
        for kind, r in wins.items():
            if r.get("fase1"):
                print(f"  {ds} {model} [{kind}]: venceu a config. da fase 1 (já tem 3 seeds)")
                continue
            cfg = row_to_cfg(r)
            if str(cfg) in seen:  # melhor e barata são a mesma configuração
                continue
            seen.add(str(cfg))
            for seed in CONFIRM_SEEDS:
                desc = f"confirma {ds} [{kind}] {describe(r)} seed {seed}"
                if model == "wisard":
                    jobs.append((desc, wnn_key("final", ds, cfg, seed), wnn_cmd(ds, cfg, seed, "final", extra)))
                else:
                    jobs.append((desc, cnn_key("final", ds, model, cfg, seed),
                                 cnn_cmd(ds, model, cfg, seed, "final", extra)))
    return jobs


def report(args):
    df = load_summary()
    if df.empty:
        print("results/summary.csv não existe")
        return
    tuning = df[df["tag"] == "tuning"]
    print("=== custo da busca (tag tuning) ===")
    if tuning.empty:
        print("  nenhuma execução de busca ainda")
    else:
        cost = tuning.groupby("dataset").agg(
            execucoes=("run_id", "count"), horas=("train_time_s", lambda s: s.sum() / 3600),
            kWh=("train_energy_kwh", "sum"), kWh_liq=("train_net_energy_kwh", "sum"),
            gCO2=("train_emissions_kg", lambda s: s.sum() * 1000))
        print(cost.to_string(float_format=lambda x: f"{x:.3f}"))
        print(f"  TOTAL: {len(tuning)} execuções, {tuning['train_time_s'].sum() / 3600:.1f} h, "
              f"{tuning['train_energy_kwh'].sum():.3f} kWh")

    print(f"\n=== vencedoras (validação, tolerância {args.tolerance:.2f}) ===")
    for (ds, model), wins in winners(df, args.tolerance).items():
        if not wins:
            print(f"  {ds:13s} {model:20s} sem execuções")
            continue
        for kind, r in wins.items():
            print(f"  {ds:13s} [{kind:6s}] {describe(r):45s} val_f1={r['val_f1_macro']:.4f} "
                  f"energia_liq={r['train_net_energy_kwh'] * 1000:.2f} Wh")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["search", "confirm", "report"])
    p.add_argument("--datasets", nargs="*", choices=list(DATA), help="limita a esses datasets")
    p.add_argument("--only", choices=["cnn", "wnn"], help="só CNNs ou só a WiSARD")
    p.add_argument("--tolerance", type=float, default=0.02,
                   help="perda de F1 de validação aceita para a vencedora 'barata' (padrão 0.02)")
    p.add_argument("--dry-run", action="store_true", help="só mostra o que rodaria")
    args, extra = p.parse_known_args()

    if args.step == "report":
        report(args)
    elif args.step == "search":
        run_all(search_jobs(args, extra), args.dry_run)
    else:
        run_all(confirm_jobs(args, extra), args.dry_run)


if __name__ == "__main__":
    main()
