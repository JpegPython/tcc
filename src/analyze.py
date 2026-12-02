"""Análise custo × qualidade: fronteira de Pareto e escolha do "sweet spot".

Lê results/summary.csv (gerado pelo train.py e, futuramente, pelo train_wnn.py),
agrega as seeds de cada configuração (média ± desvio) e, para cada dataset:
  - marca as configurações na fronteira de Pareto (nenhuma outra é ao mesmo
    tempo mais barata E melhor);
  - gera um gráfico qualidade × custo por métrica de custo;
  - escolhe o sweet spot segundo o critério definido em docs/plano-experimental.md.

Exemplos:
    python src/analyze.py
    python src/analyze.py --tag all --cost train_energy_kwh latency_ms_bs1
    python src/analyze.py --sweet-cost test_energy_kwh --max-size-mb 20
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

QUALITY = "test_f1_macro"  # sobrescrito por --quality
QUALITY_LABELS = {
    "test_f1_macro": "F1 macro no teste (maior é melhor)",
    "val_f1_macro": "F1 macro na validação (maior é melhor)",
    "test_accuracy": "Acurácia no teste (maior é melhor)",
}

# coluna → rótulo do eixo
COSTS = {
    # medidos na GPU da DGX (métricas principais)
    "train_energy_kwh": "Energia de treino na GPU (kWh, escala log)",
    "train_net_energy_kwh": "Energia de treino líquida, sem o consumo ocioso (kWh, escala log)",
    "train_time_s": "Tempo de treino na GPU (s, escala log)",
    "test_energy_per_image_j": "Energia de inferência por imagem (J, escala log)",
    "test_energy_kwh": "Energia de inferência no teste (kWh, escala log)",
    "latency_ms_bs1": "Latência na GPU por imagem (ms, escala log)",
    # intrínsecos ao modelo (independem do hardware)
    "model_size_mb": "Tamanho do modelo (MB, escala log)",
    "macs": "MACs por inferência (escala log)",
    "params_total": "Nº de parâmetros (escala log)",
    # complementar: proxy de dispositivo sem GPU
    "cpu_latency_ms": "Latência em CPU por imagem (ms, escala log)",
}

# Família → (rótulo, cor, marcador). Três primeiros slots da paleta categórica
# validada (seguros para daltonismo em dispersão), com marcador distinto como
# codificação secundária. Vermelho/verde evitados de propósito apesar dos nomes.
FAMILIES = {
    "red": ("Red AI (CNN robusta)", "#eb6834", "s"),
    "green": ("Green AI (CNN leve)", "#2a78d6", "o"),
    "wnn": ("WNN (sem pesos)", "#1baf7a", "^"),
}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# lr e epochs_max distinguem as configurações da fase 3 (a fase 1 não as gravava:
# preenchidas com o protocolo da fase 1, lr 1e-4 e até 20 épocas)
VARIANT_COLS = ["dataset", "model", "paradigm", "pretrained", "freeze_backbone", "img_size",
                "lr", "epochs_max"]
PHASE1_DEFAULTS = {"lr": 1e-4, "epochs_max": 20}


# --------------------------------------------------------------------------- #
def load(summary_path, tag):
    df = pd.read_csv(summary_path)
    if tag != "all":
        if "tag" not in df.columns:
            raise SystemExit("summary.csv não tem a coluna 'tag'. Use --tag all.")
        df = df[df["tag"] == tag]
    if df.empty:
        raise SystemExit(f"Nenhuma execução com tag={tag!r} em {summary_path}")
    for col in VARIANT_COLS:
        if col not in df.columns:
            df[col] = np.nan
    df["family"] = np.where(df["model"].astype(str).str.startswith("wisard"), "wnn", df["paradigm"])
    cnn = df["family"] != "wnn"
    for col, default in PHASE1_DEFAULTS.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[cnn, col] = df.loc[cnn, col].fillna(default)
    return df


def variant_label(row):
    parts = [row["model"]]
    if row.get("freeze_backbone") in (True, "True"):
        parts.append("frozen")
    if row.get("pretrained") in (False, "False"):
        parts.append("scratch")
    if pd.notna(row.get("img_size")) and int(row["img_size"]) != 224:
        parts.append(f"{int(row['img_size'])}px")
    if pd.notna(row.get("lr")) and row["lr"] != PHASE1_DEFAULTS["lr"]:
        parts.append(f"lr{row['lr']:g}")
    if pd.notna(row.get("epochs_max")) and row["epochs_max"] != PHASE1_DEFAULTS["epochs_max"]:
        parts.append(f"{int(row['epochs_max'])}ep")
    return " · ".join(parts)


def aggregate(df, cost_cols):
    """Média e desvio padrão entre seeds de cada configuração."""
    metrics = [QUALITY, "test_f1_macro", "test_accuracy", *cost_cols]
    metrics = [m for m in dict.fromkeys(metrics) if m in df.columns]
    keys = VARIANT_COLS + ["family"]
    g = df.groupby(keys, dropna=False)[metrics]
    agg = g.mean()
    std = g.std().add_suffix("_std")
    n = g.size().rename("n_seeds")
    out = pd.concat([agg, std, n], axis=1).reset_index()
    out["variant"] = out.apply(variant_label, axis=1)
    return out


def pareto_mask(cost, quality):
    """True para os pontos não dominados (menor custo, maior qualidade)."""
    cost, quality = np.asarray(cost, float), np.asarray(quality, float)
    mask = np.zeros(len(cost), bool)
    best = -np.inf
    for i in np.lexsort((-quality, cost)):  # custo crescente, qualidade decrescente
        if np.isnan(cost[i]) or np.isnan(quality[i]):
            continue
        if quality[i] > best:
            mask[i], best = True, quality[i]
    return mask


def pick_sweet_spot(d, args):
    """Critério do plano experimental.

    1. Restrições opcionais (latência, tamanho), se informadas.
    2. Entre os que passam: qualidade dentro de `tolerance` pontos da melhor.
    3. Desses, o de menor custo em `--sweet-cost` (padrão: energia de treino na GPU).
    """
    ok = d.copy()
    if args.max_cpu_latency is not None and "cpu_latency_ms" in ok:
        ok = ok[ok["cpu_latency_ms"] <= args.max_cpu_latency]
    if args.max_size_mb is not None and "model_size_mb" in ok:
        ok = ok[ok["model_size_mb"] <= args.max_size_mb]
    if ok.empty:
        return None
    ok = ok[ok[QUALITY] >= ok[QUALITY].max() - args.tolerance]
    tie_break = args.sweet_cost if args.sweet_cost in ok else "model_size_mb"
    return ok.sort_values([tie_break, QUALITY], ascending=[True, False]).iloc[0]


# --------------------------------------------------------------------------- #
def plot(d, cost, dataset, sweet, out_path):
    d = d.dropna(subset=[cost, QUALITY])
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)

    # Fronteira de Pareto: degraus em cinza, atrás dos pontos
    front = d[d[f"pareto_{cost}"]].sort_values(cost)
    if len(front) > 1:
        ax.step(front[cost], front[QUALITY], where="post", color=INK_MUTED,
                linewidth=1.5, linestyle="--", zorder=1, label="Fronteira de Pareto")

    for fam, (label, color, marker) in FAMILIES.items():
        f = d[d["family"] == fam]
        if f.empty:
            continue
        yerr = f.get(f"{QUALITY}_std")
        ax.errorbar(f[cost], f[QUALITY], yerr=yerr, fmt="none", ecolor=color,
                    elinewidth=1, alpha=0.6, zorder=2)
        ax.scatter(f[cost], f[QUALITY], s=64, color=color, marker=marker,
                   edgecolors="white", linewidths=2, zorder=3, label=label)

    # Rótulos diretos só nos pontos da fronteira (seletivo, sem poluir)
    for _, r in front.iterrows():
        ax.annotate(r["variant"], (r[cost], r[QUALITY]), xytext=(6, -12),
                    textcoords="offset points", fontsize=8, color=INK_MUTED)

    if sweet is not None and pd.notna(sweet.get(cost)):
        ax.scatter([sweet[cost]], [sweet[QUALITY]], s=260, facecolors="none",
                   edgecolors=INK, linewidths=1.5, zorder=4, label="Sweet spot")

    ax.set_xscale("log")
    ax.set_xlabel(COSTS[cost], color=INK_MUTED)
    ax.set_ylabel(QUALITY_LABELS[QUALITY], color=INK_MUTED)
    ax.set_title(f"{dataset}: qualidade × custo", loc="left", color=INK, fontsize=12)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK_MUTED)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", default="results/summary.csv")
    p.add_argument("--out-dir", default="results/analysis")
    p.add_argument("--tag", default="final", help="filtra execuções por tag ('all' para todas)")
    p.add_argument("--cost", nargs="+", default=list(COSTS), choices=list(COSTS))
    p.add_argument("--sweet-cost", default="train_energy_kwh", choices=list(COSTS),
                   help="custo usado para desempatar o sweet spot (padrão: energia de treino)")
    p.add_argument("--max-cpu-latency", type=float, help="restrição opcional: latência máx. em CPU (ms)")
    p.add_argument("--max-size-mb", type=float, help="restrição de campo: tamanho máx. do modelo (MB)")
    p.add_argument("--tolerance", type=float, default=0.02,
                   help="perda de F1 aceitável em relação ao melhor (padrão: 0.02 = 2 pontos)")
    p.add_argument("--quality", default="test_f1_macro", choices=list(QUALITY_LABELS),
                   help="métrica de qualidade. Use val_f1_macro para ESCOLHER configurações no "
                        "fine-tuning (fase 3) e test_f1_macro só para o relato final")
    args = p.parse_args()

    global QUALITY
    QUALITY = args.quality
    df = load(args.summary, args.tag)
    costs = [c for c in args.cost if c in df.columns and df[c].notna().any()]
    agg = aggregate(df, costs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = []
    for dataset, d in agg.groupby("dataset"):
        d = d.copy()
        for cost in costs:
            d[f"pareto_{cost}"] = pareto_mask(d[cost], d[QUALITY])
        sweet = pick_sweet_spot(d, args)
        d["sweet_spot"] = False
        if sweet is not None:
            d.loc[sweet.name, "sweet_spot"] = True
        for cost in costs:
            plot(d, cost, dataset, sweet, out_dir / f"{dataset}_{cost}.png")
        tables.append(d)

        cols = ["variant", "family", QUALITY, *costs, "n_seeds"]
        print(f"\n=== {dataset} ===")
        print(d.sort_values(QUALITY, ascending=False)[cols].to_string(index=False, float_format="%.4g"))
        if sweet is None:
            print("-> nenhuma configuração atende às restrições")
        else:
            print(f"-> sweet spot: {sweet['variant']} ({QUALITY}={sweet[QUALITY]:.4f})")

    result = pd.concat(tables)
    result.to_csv(out_dir / "pareto.csv", index=False)
    print(f"\nTabela: {out_dir / 'pareto.csv'} | gráficos: {out_dir}/<dataset>_<custo>.png")


if __name__ == "__main__":
    main()
