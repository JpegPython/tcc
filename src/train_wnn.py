"""Treino e avaliação da WiSARD (Weightless Neural Network) com CodeCarbon.

A WiSARD não tem pesos nem backpropagation. Cada classe tem um *discriminador*
formado por várias RAMs; cada RAM olha uma tupla de n bits da imagem binarizada
(escolhidos por um mapeamento aleatório fixo) e usa esses bits como endereço.

- Treino: numa única passada, cada imagem "escreve" (incrementa) os endereços
  que ela produz nas RAMs do discriminador da sua classe.
- Inferência: cada discriminador conta quantas RAMs reconhecem o endereço da
  imagem (contador > b, o *bleaching*); vence a classe com maior resposta.

Implementação vetorizada em PyTorch: roda em GPU ou CPU. As RAMs são esparsas
(só os endereços escritos, ordenados; consulta por busca binária), porque uma
tabela densa com tuplas de 16 bits não caberia em memória.

Exemplos:
    python src/train_wnn.py --data-dir data/plantvillage
    python src/train_wnn.py --data-dir data/plantdoc --img-size 64 --tuple-size 24 --color hsv

Saídas em <output-dir>/<run_id>/ (mesmo formato do train.py) e uma linha em
<output-dir>/summary.csv, para comparar direto com as CNNs no analyze.py.
"""

import argparse
import copy
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import (
    add_net_energy,
    append_summary,
    classification_metrics,
    energy_columns,
    load_splits,
    make_run_id,
    measure,
    measure_idle,
    save_confusion_matrix,
    save_history,
    save_json,
    set_seed,
)


# --------------------------------------------------------------------------- #
# Dados e binarização
# --------------------------------------------------------------------------- #
def load_images(samples, img_size, color, workers):
    """Carrega e redimensiona as imagens para um array uint8 (N, H, W, C)."""
    mode = {"rgb": "RGB", "hsv": "HSV", "gray": "L"}[color]

    def _load(sample):
        img = Image.open(sample[0]).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        if mode != "RGB":
            img = img.convert(mode)
        arr = np.asarray(img, dtype=np.uint8)
        return arr if arr.ndim == 3 else arr[..., None]

    with ThreadPoolExecutor(max(1, workers)) as ex:
        x = np.stack(list(ex.map(_load, samples)))
    y = np.array([label for _, label in samples], dtype=np.int64)
    return x, y


class Thermometer:
    """Codificação termômetro: cada valor de pixel vira `bits` bits (valor > limiar_i).

    - linear: limiares igualmente espaçados em [0, 255];
    - distributive: limiares nos quantis do treino, por canal, de modo que cada
      bit seja 1 em ~ a mesma fração dos pixels (costuma ser melhor).
    """

    def __init__(self, bits, kind="distributive"):
        self.bits, self.kind = bits, kind
        self.thresholds = None  # (C, bits)

    def fit(self, x, max_pixels=2_000_000, seed=0):
        channels = x.shape[-1]
        if self.kind == "linear":
            thr = np.tile(np.arange(1, self.bits + 1) * 256 / (self.bits + 1), (channels, 1))
        else:
            flat = x.reshape(-1, channels)
            if len(flat) > max_pixels:
                idx = np.random.default_rng(seed).choice(len(flat), max_pixels, replace=False)
                flat = flat[idx]
            levels = np.arange(1, self.bits + 1) / (self.bits + 1)
            thr = np.quantile(flat, levels, axis=0).T
        self.thresholds = torch.tensor(thr, dtype=torch.float32)
        return self

    def encode(self, x):
        """x: uint8 (B, H, W, C) no device → bool (B, H*W*C*bits)."""
        thr = self.thresholds.to(x.device)
        return (x.float().unsqueeze(-1) > thr).reshape(x.shape[0], -1)


# --------------------------------------------------------------------------- #
# WiSARD
# --------------------------------------------------------------------------- #
class WiSARD:
    def __init__(self, input_bits, tuple_size, num_classes, seed, device):
        g = torch.Generator().manual_seed(seed)
        mapping = torch.randperm(input_bits, generator=g)
        pad = (-input_bits) % tuple_size
        if pad:  # completa a última tupla reaproveitando bits
            mapping = torch.cat([mapping, mapping[:pad]])
        self.device = device
        self.tuple_size = tuple_size
        self.num_classes = num_classes
        self.num_rams = len(mapping) // tuple_size
        self.mapping = mapping.to(device)
        self.powers = (2 ** torch.arange(tuple_size, dtype=torch.int64)).to(device)
        # chave global = índice da RAM * 2^n + endereço → uma tabela ordenada por classe
        self.ram_offsets = (torch.arange(self.num_rams, dtype=torch.int64) << tuple_size).to(device)
        self.keys = [None] * num_classes    # int64 ordenado
        self.counts = [None] * num_classes  # int32, contador de cada endereço
        self._pending = [[] for _ in range(num_classes)]
        self._pending_size = 0

    # ---- endereçamento ----
    def addresses(self, bits):
        """bits bool (B, N) → chaves int64 (B, num_rams)."""
        b = bits.shape[0]
        x = bits[:, self.mapping].view(b, self.num_rams, self.tuple_size).long()
        return (x * self.powers).sum(-1) + self.ram_offsets

    # ---- treino ----
    def fit_batch(self, bits, y, flush_every=50_000_000):
        keys = self.addresses(bits)
        for c in torch.unique(y).tolist():
            new = keys[y == c].reshape(-1)
            self._pending[c].append(new)
            self._pending_size += new.numel()
        if self._pending_size >= flush_every:  # limita o uso de memória
            self.flush()

    def flush(self):
        for c in range(self.num_classes):
            if not self._pending[c]:
                continue
            new_k, new_c = torch.unique(torch.cat(self._pending[c]), return_counts=True)
            if self.keys[c] is not None:
                all_k = torch.cat([self.keys[c], new_k])
                all_c = torch.cat([self.counts[c].long(), new_c])
                new_k, inv = torch.unique(all_k, return_inverse=True)
                new_c = torch.zeros_like(new_k).scatter_add_(0, inv, all_c)
            self.keys[c], self.counts[c] = new_k, new_c.int()
            self._pending[c] = []
        self._pending_size = 0

    # ---- inferência ----
    def ram_counts(self, bits):
        """Contador de cada RAM para cada classe: int32 (B, C, num_rams)."""
        keys = self.addresses(bits)
        out = torch.zeros(keys.shape[0], self.num_classes, self.num_rams,
                          dtype=torch.int32, device=keys.device)
        for c in range(self.num_classes):
            k = self.keys[c]
            if k is None or k.numel() == 0:
                continue
            idx = torch.searchsorted(k, keys).clamp_(max=k.numel() - 1)
            hit = k[idx] == keys
            out[:, c] = torch.where(hit, self.counts[c][idx], torch.zeros_like(self.counts[c][idx]))
        return out

    @staticmethod
    def predict_from_counts(counts, bleaching):
        """bleaching: int (limiar fixo b) ou "dynamic" (sobe b até desempatar)."""
        if bleaching != "dynamic":
            return (counts > int(bleaching)).sum(-1).argmax(1)
        resp = (counts > 0).sum(-1)
        pred = resp.argmax(1)
        done = torch.zeros_like(pred, dtype=torch.bool)
        max_b = int(counts.max().item()) if counts.numel() else 0
        for b in range(max_b + 1):
            resp = (counts > b).sum(-1)
            top = resp.topk(min(2, resp.shape[1]), dim=1).values
            alive = top[:, 0] > 0  # com b alto demais todos zeram: mantém a previsão anterior
            update = ~done & alive
            pred = torch.where(update, resp.argmax(1), pred)
            unique = top[:, 0] > top[:, 1] if top.shape[1] > 1 else alive
            done |= unique | ~alive
            if bool(done.all()):
                break
        return pred

    def max_count(self):
        return max((int(c.max()) for c in self.counts if c is not None and c.numel()), default=0)

    def stored_entries(self):
        """Posições de memória ocupadas: o equivalente, na WNN, ao nº de parâmetros."""
        return sum(k.numel() for k in self.keys if k is not None)

    def to(self, device):
        m = copy.copy(self)
        m.device = device
        for attr in ("mapping", "powers", "ram_offsets"):
            setattr(m, attr, getattr(self, attr).to(device))
        m.keys = [k.to(device) if k is not None else None for k in self.keys]
        m.counts = [c.to(device) if c is not None else None for c in self.counts]
        return m

    def save(self, path, thermometer, extra):
        arrays = {"mapping": self.mapping.cpu().numpy(),
                  "thresholds": thermometer.thresholds.numpy()}
        for c in range(self.num_classes):
            if self.keys[c] is not None:
                arrays[f"keys_{c}"] = self.keys[c].cpu().numpy()
                arrays[f"counts_{c}"] = self.counts[c].cpu().numpy()
        np.savez(path, config=np.array(str(extra)), **arrays)


# --------------------------------------------------------------------------- #
# Laços de treino / avaliação
# --------------------------------------------------------------------------- #
def iterate(x, batch_size, device, y=None):
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[i:i + batch_size]).to(device, non_blocking=True)
        yb = torch.from_numpy(y[i:i + batch_size]).to(device) if y is not None else None
        yield xb, yb


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def bleaching_candidates(max_count):
    fixed = [b for b in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256) if b < max(1, max_count)]
    return [*fixed, "dynamic"]


@torch.no_grad()
def predict_many(model, therm, x, batch_size, device, bleachings):
    """Prevê com vários valores de bleaching reaproveitando os contadores."""
    preds = {b: [] for b in bleachings}
    for xb, _ in iterate(x, batch_size, device):
        counts = model.ram_counts(therm.encode(xb))
        for b in bleachings:
            preds[b].append(model.predict_from_counts(counts, b).cpu())
    return {b: torch.cat(p).tolist() for b, p in preds.items()}


@torch.no_grad()
def measure_latency(model, therm, sample, bleaching, device, n_warmup=10, n_runs=100):
    """Latência média (ms) de uma imagem já redimensionada: binarizar + consultar."""
    xb = torch.from_numpy(sample[None]).to(device)
    for _ in range(n_warmup):
        model.predict_from_counts(model.ram_counts(therm.encode(xb)), bleaching)
    sync(device)
    start = time.perf_counter()
    for _ in range(n_runs):
        model.predict_from_counts(model.ram_counts(therm.encode(xb)), bleaching)
    sync(device)
    return (time.perf_counter() - start) / n_runs * 1000


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="pasta do dataset (layout ImageFolder)")
    p.add_argument("--dataset-name", help="nome do dataset nos resultados (padrão: nome da pasta)")
    p.add_argument("--min-class-images", type=int, default=0,
                   help="descarta classes com menos imagens que isso (ex.: 30 no FieldPlant). "
                        "Acrescenta -min<N> ao nome do dataset nos resultados")
    # arquitetura / codificação
    p.add_argument("--img-size", type=int, default=32, help="lado da imagem redimensionada")
    p.add_argument("--color", choices=["rgb", "hsv", "gray"], default="rgb")
    p.add_argument("--therm-bits", type=int, default=8, help="bits do termômetro por canal")
    p.add_argument("--therm-kind", choices=["distributive", "linear"], default="distributive")
    p.add_argument("--tuple-size", type=int, default=16, help="bits de endereço por RAM (n)")
    p.add_argument("--bleaching", default="auto",
                   help="'auto' (escolhe na validação), 'dynamic' ou um inteiro fixo")
    # execução
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8, help="threads para carregar imagens")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="results")
    p.add_argument("--country", default="BRA", help="ISO-3 do país para a intensidade de carbono")
    p.add_argument("--gpu-ids", type=int, nargs="*", help="GPUs medidas pelo CodeCarbon (padrão: todas as visíveis)")
    p.add_argument("--gpu-mem-fraction", type=float,
                   help="limita a memória de GPU do processo (ex.: 0.35 nas GPUs compartilhadas 0-2 da DGX)")
    p.add_argument("--tag", default="debug",
                   help="rótulo da execução no summary.csv (debug, tuning, final)")
    p.add_argument("--cpu-threads", type=int, default=1,
                   help="medida complementar: latência em CPU com N threads (0 desliga)")
    p.add_argument("--idle-seconds", type=float, default=30,
                   help="mede o consumo ocioso antes do treino por N s, para descontar (0 desliga)")
    p.add_argument("--min-test-seconds", type=float, default=30,
                   help="repete a inferência no teste até somar N s, para a medição de energia ter "
                        "leituras suficientes (a acurácia vem só da 1ª passada)")
    p.add_argument("--save-model", action="store_true",
                   help="guarda os pesos treinados (padrão: não; o disco /home da DGX é compartilhado e está cheio)")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    # índice explícito: várias funções de torch.cuda exigem "cuda:0", não "cuda".
    # Dentro do container só a GPU passada em --gpus é visível, e ela é sempre a 0.
    device = torch.device("cuda:0" if use_cuda else "cpu")
    if args.gpu_mem_fraction and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction, device)

    model_name = f"wisard-n{args.tuple_size}-t{args.therm_bits}-{args.color}"
    dataset_name = args.dataset_name or Path(args.data_dir).resolve().name
    if args.min_class_images:  # separa na análise os resultados com e sem filtro
        dataset_name += f"-min{args.min_class_images}"
    run_id = make_run_id(model_name, dataset_name)
    run_dir = Path(args.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    train_s, val_s, test_s, classes = load_splits(args.data_dir, seed=args.seed,
                                                  min_class_images=args.min_class_images)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    config = {**vars(args), "model": model_name, "run_id": run_id, "dataset": dataset_name,
              "device": device_name, "paradigm": "green", "classes": classes,
              "n_train": len(train_s), "n_val": len(val_s), "n_test": len(test_s)}
    print(f"[{run_id}] {len(classes)} classes | treino={len(train_s)} val={len(val_s)} "
          f"teste={len(test_s)} | {device_name}")

    track_kw = dict(run_id=run_id, output_dir=run_dir, country_iso_code=args.country, gpu_ids=args.gpu_ids)

    # ---- linha de base: consumo parado, com a GPU já inicializada ----
    if device.type == "cuda":
        torch.zeros(1, device=device)  # cria o contexto CUDA, como no train.py
    idle = measure_idle(args.idle_seconds, **track_kw)
    if idle:
        print(f"  consumo ocioso: {idle['power_w'] or 0:.1f} W (GPU: {idle['gpu_power_w'] or 0:.1f} W)")

    # ---- treino: carregar + binarizar + escrever nas RAMs + escolher bleaching ----
    with measure("train", **track_kw) as train_m:
        x_train, y_train = load_images(train_s, args.img_size, args.color, args.workers)
        x_val, y_val = load_images(val_s, args.img_size, args.color, args.workers)
        therm = Thermometer(args.therm_bits, args.therm_kind).fit(x_train, seed=args.seed)
        input_bits = int(np.prod(x_train.shape[1:])) * args.therm_bits
        model = WiSARD(input_bits, args.tuple_size, len(classes), args.seed, device)

        with torch.no_grad():
            for xb, yb in iterate(x_train, args.batch_size, device, y_train):
                model.fit_batch(therm.encode(xb), yb)
            model.flush()

        if args.bleaching == "auto":
            candidates = bleaching_candidates(model.max_count())
        else:
            candidates = [args.bleaching if args.bleaching == "dynamic" else int(args.bleaching)]
        val_preds = predict_many(model, therm, x_val, args.batch_size, device, candidates)
        history = []
        for b in candidates:
            m, _ = classification_metrics(y_val.tolist(), val_preds[b], len(classes))
            history.append({"bleaching": b, "val_acc": m["accuracy"], "val_f1_macro": m["f1_macro"]})
        best = max(history, key=lambda h: h["val_f1_macro"])  # empate: o primeiro (b menor)
        bleaching, best_f1 = best["bleaching"], best["val_f1_macro"]
        sync(device)
    save_history(history, run_dir / "history.csv")
    for h in history:
        print(f"  bleaching {str(h['bleaching']):>8} | val_acc {h['val_acc']:.4f} | val_f1 {h['val_f1_macro']:.4f}")
    print(f"  -> bleaching escolhido: {bleaching}")
    add_net_energy(train_m, idle)

    # ---- teste: carregar + binarizar + classificar ----
    # Leitura a cada 1 s e passadas repetidas até --min-test-seconds (cada passada
    # recarrega as imagens, como as CNNs, que decodificam a cada passada).
    def test_pass():
        x, y = load_images(test_s, args.img_size, args.color, args.workers)
        return x, y, predict_many(model, therm, x, args.batch_size, device, [bleaching])[bleaching]

    with measure("test", measure_power_secs=1, **track_kw) as test_m:
        start = time.perf_counter()
        x_test, y_test, y_pred = test_pass()
        passes = 1
        while time.perf_counter() - start < args.min_test_seconds:
            test_pass()
            passes += 1
        sync(device)
    test_m["passes"] = passes
    add_net_energy(test_m, idle)
    test_metrics, cm = classification_metrics(y_test.tolist(), y_pred, len(classes))
    save_confusion_matrix(cm, classes, run_dir / "confusion_matrix.csv")

    # ---- custo do modelo ----
    latency_ms = measure_latency(model, therm, x_test[0], bleaching, device)
    cpu_latency_ms = None
    if args.cpu_threads > 0:
        prev = torch.get_num_threads()
        torch.set_num_threads(args.cpu_threads)
        try:
            cpu_latency_ms = measure_latency(model.to(torch.device("cpu")), therm, x_test[0],
                                             bleaching, torch.device("cpu"), n_warmup=3, n_runs=20)
        finally:
            torch.set_num_threads(prev)

    ckpt = run_dir / "model.npz"
    model.save(ckpt, therm, {**{k: config[k] for k in ("img_size", "color", "therm_bits", "therm_kind",
                                                       "tuple_size", "classes")}, "bleaching": bleaching})
    size_mb = ckpt.stat().st_size / 1024**2
    if not args.save_model:  # tamanho já medido; apaga para poupar disco
        ckpt.unlink()

    entries = model.stored_entries()
    config.update({"input_bits": input_bits, "num_rams": model.num_rams, "bleaching_chosen": bleaching})
    save_json(config, run_dir / "config.json")
    save_json({
        "test": test_metrics,
        "bleaching": bleaching,
        "best_val_f1_macro": best_f1,
        "input_bits": input_bits,
        "num_rams": model.num_rams,
        "stored_entries": entries,
        "model_size_mb": size_mb,
        "latency_ms_bs1": latency_ms,
        "cpu_latency_ms": cpu_latency_ms,
        "cpu_threads": args.cpu_threads,
        "test_time_per_image_ms": test_m["duration_s"] / (passes * len(test_s)) * 1000,
        "idle": idle,
        "train": train_m,
        "inference": test_m,
    }, run_dir / "metrics.json")

    append_summary({
        "run_id": run_id, "tag": args.tag, "dataset": dataset_name, "model": model_name,
        "paradigm": "green", "pretrained": "", "freeze_backbone": "", "img_size": args.img_size,
        "seed": args.seed, "device": device_name,
        "epochs_run": 1, "best_epoch": 1,
        "val_f1_macro": best_f1,
        **{f"test_{k}": v for k, v in test_metrics.items()},
        # na WNN, "parâmetros" = posições de memória ocupadas; não há MACs
        "params_total": entries, "params_trainable": entries,
        "macs": None, "model_size_mb": size_mb, "latency_ms_bs1": latency_ms,
        "cpu_latency_ms": cpu_latency_ms, "cpu_threads": args.cpu_threads,
        **energy_columns(train_m, test_m, idle, len(test_s)),
    }, Path(args.output_dir) / "summary.csv")

    print(f"[{run_id}] teste: acc={test_metrics['accuracy']:.4f} f1={test_metrics['f1_macro']:.4f} | "
          f"treino: {train_m['duration_s']/60:.1f} min, {train_m['energy_kwh'] or 0:.4f} kWh, "
          f"{(train_m['emissions_kg'] or 0)*1000:.2f} gCO2eq | {model.num_rams} RAMs, "
          f"{entries:,} posições, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
