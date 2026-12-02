"""Utilitários compartilhados entre os scripts de treino (CNN e WNN).

Este módulo não depende de PyTorch, para que os modelos sem pesos (WiSARD etc.)
usem exatamente a mesma leitura de dados, medição de energia e registro de
resultados das CNNs, garantindo uma comparação justa.
"""

from __future__ import annotations  # type hints modernos também em Python 3.8

import csv
import json
import random
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
from codecarbon import OfflineEmissionsTracker
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# --------------------------------------------------------------------------- #
# Reprodutibilidade
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def make_run_id(model: str, dataset: str) -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}_{dataset}_{model}"


# --------------------------------------------------------------------------- #
# Dados
# --------------------------------------------------------------------------- #
def scan_image_folder(root: Path, classes: list[str] | None = None):
    """Lê uma pasta no formato <root>/<classe>/<imagem>.

    Retorna (amostras, classes), onde amostras é uma lista de (caminho, rótulo).
    Se `classes` for passado, usa essa ordem (necessário para que train/test
    tenham o mesmo mapeamento classe → índice).
    """
    root = Path(root)
    if classes is None:
        classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    samples = []
    for cls in classes:
        cls_dir = root / cls
        if not cls_dir.is_dir():
            continue
        for path in sorted(cls_dir.rglob("*")):
            if path.suffix.lower() in IMG_EXTENSIONS:
                samples.append((str(path), class_to_idx[cls]))
    if not samples:
        raise FileNotFoundError(f"Nenhuma imagem encontrada em {root}")
    return samples, classes


def _stratified_split(samples, test_size, seed):
    labels = [label for _, label in samples]
    return train_test_split(
        samples, test_size=test_size, stratify=labels, random_state=seed
    )


def _filter_classes(splits, classes, min_images):
    """Remove as classes com menos de `min_images` imagens (somando todos os
    splits) e renumera os rótulos de 0 a n-1."""
    totals = np.bincount([label for s in splits for _, label in s], minlength=len(classes))
    keep = [i for i, n in enumerate(totals) if n >= min_images]
    dropped = [f"{classes[i]}={totals[i]}" for i in range(len(classes)) if i not in keep]
    if dropped:
        print(f"  --min-class-images {min_images}: removidas {len(dropped)} classes ({', '.join(dropped)})")
    new_idx = {old: new for new, old in enumerate(keep)}
    splits = [[(p, new_idx[label]) for p, label in s if label in new_idx] for s in splits]
    return splits, [classes[i] for i in keep]


def load_splits(data_dir, val_size=0.15, test_size=0.15, seed=42, min_class_images=0):
    """Monta os conjuntos de treino/validação/teste.

    Aceita dois layouts:
      1. data_dir/{train,val,test}/<classe>/...  (val e test opcionais;
         o que faltar é separado do train de forma estratificada)
      2. data_dir/<classe>/...  (tudo é dividido 70/15/15 estratificado)

    min_class_images > 0 descarta as classes com menos imagens que isso
    (ex.: as classes minúsculas do FieldPlant).
    """
    data_dir = Path(data_dir)
    train_dir = data_dir / "train"

    if train_dir.is_dir():
        train, classes = scan_image_folder(train_dir)
        val = test = None
        if (data_dir / "test").is_dir():
            test, _ = scan_image_folder(data_dir / "test", classes)
        if (data_dir / "val").is_dir():
            val, _ = scan_image_folder(data_dir / "val", classes)
        if min_class_images:
            parts = [s for s in (train, val, test) if s is not None]
            parts, classes = _filter_classes(parts, classes, min_class_images)
            train = parts.pop(0)
            val = parts.pop(0) if val is not None else None
            test = parts.pop(0) if test is not None else None
        if test is None:
            train, test = _stratified_split(train, test_size, seed)
        if val is None:
            train, val = _stratified_split(train, val_size, seed)
    else:
        samples, classes = scan_image_folder(data_dir)
        if min_class_images:  # antes da divisão: a estratificação falha com classes de 1 imagem
            (samples,), classes = _filter_classes([samples], classes, min_class_images)
        train, test = _stratified_split(samples, test_size, seed)
        train, val = _stratified_split(train, val_size / (1 - test_size), seed)

    return train, val, test, classes


# --------------------------------------------------------------------------- #
# Medição de energia / emissões (CodeCarbon + amostragem de potência da GPU)
# --------------------------------------------------------------------------- #
KWH_TO_J = 3.6e6


class GpuPowerSampler:
    """Integra a potência instantânea das GPUs visíveis (NVML) ao longo do tempo.

    Por que existe: o CodeCarbon atual mede a GPU pelo contador acumulado de
    energia (nvmlDeviceGetTotalEnergyConsumption), que só existe a partir da
    arquitetura Volta. Na P100 (Pascal) da DGX ele falha e a GPU sai com 0 kWh.
    Aqui lemos a potência instantânea (nvmlDeviceGetPowerUsage, suportada na
    P100: é o "Pwr:Usage" do nvidia-smi) a cada `interval` segundos, numa
    thread, e integramos pela regra do trapézio.

    Dentro do container, o NVML só enxerga a GPU passada em --gpus.
    """

    def __init__(self, interval=0.5, gpu_ids=None):
        self.interval, self.gpu_ids = interval, gpu_ids
        self.available = False
        self.energy_j, self.samples, self.max_w, self._sum_w = 0.0, 0, 0.0, 0.0

    def _power_w(self):
        return sum(self._nvml.nvmlDeviceGetPowerUsage(h) for h in self._handles) / 1000.0

    def _record(self, t, p):
        self.energy_j += (p + self._last_p) / 2 * (t - self._last_t)
        self._last_t, self._last_p = t, p
        self.samples += 1
        self._sum_w += p
        self.max_w = max(self.max_w, p)

    def _run(self):
        while not self._stop.wait(self.interval):
            try:
                self._record(time.perf_counter(), self._power_w())
            except Exception:  # leitura pontual falhou: mantém a última potência
                self._record(time.perf_counter(), self._last_p)

    def start(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            ids = self.gpu_ids if self.gpu_ids is not None else range(pynvml.nvmlDeviceGetCount())
            self._nvml = pynvml
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in ids]
            if not self._handles:
                return self
            self._last_t, self._last_p = time.perf_counter(), self._power_w()
        except Exception:
            return self  # sem GPU NVIDIA (ex.: notebook): available continua False
        import threading
        self.available = True
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if not self.available:
            return None
        self._stop.set()
        self._thread.join()
        try:
            self._record(time.perf_counter(), self._power_w())
            self._nvml.nvmlShutdown()
        except Exception:
            pass
        return self.energy_j

    @property
    def mean_w(self):
        return self._sum_w / self.samples if self.samples else None


@contextmanager
def measure(phase, run_id, output_dir, country_iso_code="BRA", gpu_ids=None,
            measure_power_secs=15, gpu_sample_secs=0.5):
    """Mede tempo, energia e emissões de um trecho de código.

    Uso:
        with measure("train", run_id, run_dir) as m:
            ...treino...
        print(m["energy_kwh"])

    - CPU e RAM: CodeCarbon (OfflineEmissionsTracker), com `tracking_mode="process"`
      para contar só este processo, importante numa máquina compartilhada.
    - GPU: GpuPowerSampler (potência instantânea integrada), porque o CodeCarbon
      não mede GPUs anteriores à Volta. Se não houver GPU NVIDIA, fica o valor do
      CodeCarbon.
    - Emissões: energia total × intensidade de carbono que o CodeCarbon usa para
      o país (padrão: Brasil), offline e reprodutível.
    """
    result = {"phase": phase}
    tracker = OfflineEmissionsTracker(
        project_name=f"{run_id}:{phase}",
        output_dir=str(output_dir),
        output_file="emissions.csv",
        country_iso_code=country_iso_code,
        gpu_ids=gpu_ids,
        measure_power_secs=measure_power_secs,
        tracking_mode="process",
        log_level="error",  # a falha esperada de GPU na P100 geraria um traceback por segundo
    )
    tracker.start()
    # O amostrador cobre exatamente o trecho medido (não a inicialização/parada
    # do CodeCarbon, que leva ~1 s e inflaria a energia de fases curtas).
    sampler = GpuPowerSampler(gpu_sample_secs, gpu_ids).start()
    start = time.perf_counter()
    try:
        yield result
    finally:
        gpu_j = sampler.stop()
        result["duration_s"] = time.perf_counter() - start
        emissions_kg = tracker.stop()
        data = getattr(tracker, "final_emissions_data", None)
        for key, attr in [
            ("energy_kwh", "energy_consumed"),
            ("cpu_energy_kwh", "cpu_energy"),
            ("gpu_energy_kwh", "gpu_energy"),
            ("ram_energy_kwh", "ram_energy"),
        ]:
            result[key] = getattr(data, attr, None)

        cc_total = result["energy_kwh"]
        intensity = emissions_kg / cc_total if emissions_kg is not None and cc_total else None
        result["carbon_intensity_kg_per_kwh"] = intensity
        result["gpu_energy_source"] = "codecarbon"

        if gpu_j is not None:  # substitui a GPU do CodeCarbon pela medida amostrada
            gpu_kwh = gpu_j / KWH_TO_J
            result["energy_kwh"] = (cc_total or 0.0) - (result["gpu_energy_kwh"] or 0.0) + gpu_kwh
            result["gpu_energy_kwh"] = gpu_kwh
            result["gpu_power_mean_w"] = sampler.mean_w
            result["gpu_power_max_w"] = sampler.max_w
            result["gpu_power_samples"] = sampler.samples
            result["gpu_energy_source"] = "nvml_power_sampling"
            emissions_kg = result["energy_kwh"] * intensity if intensity is not None else None
        result["emissions_kg"] = emissions_kg


def measure_idle(seconds, **track_kw):
    """Mede o consumo com o processo parado (GPU já inicializada, sem computar).

    Serve de linha de base: a P100 consome ~30-35 W mesmo ociosa. Só faz sentido
    em GPU exclusiva; numa compartilhada, a carga dos outros entra na medida.
    Retorna a potência média em W (total e por componente) ou None se seconds <= 0.
    """
    if seconds <= 0:
        return None
    with measure("idle", measure_power_secs=1, **track_kw) as m:
        time.sleep(seconds)
    dur = m["duration_s"]

    def watts(kwh):
        return kwh * KWH_TO_J / dur if kwh is not None else None

    return {"duration_s": dur, "power_w": watts(m["energy_kwh"]),
            "gpu_power_w": watts(m["gpu_energy_kwh"]),
            "cpu_power_w": watts(m["cpu_energy_kwh"]), "ram_power_w": watts(m["ram_energy_kwh"])}


def add_net_energy(phase, idle):
    """Acrescenta ao resultado de uma fase a energia líquida (bruta - ociosa × duração)."""
    if not idle:
        return phase
    for key, power_key in (("energy_kwh", "power_w"), ("gpu_energy_kwh", "gpu_power_w")):
        if phase.get(key) is not None and idle.get(power_key) is not None:
            idle_kwh = idle[power_key] * phase["duration_s"] / KWH_TO_J
            phase[f"net_{key}"] = max(0.0, phase[key] - idle_kwh)
    return phase


def energy_columns(train_m, test_m, idle, n_test):
    """Colunas de tempo/energia do summary.csv, iguais para CNN e WNN.

    A fase de teste repete a inferência (test_m["passes"] vezes) para ter
    leituras de potência suficientes; aqui tudo é normalizado para UMA passada
    no conjunto de teste e para uma imagem.
    """
    passes = test_m.get("passes", 1)
    n_images = passes * n_test

    def per_pass(v):
        return v / passes if v is not None else None

    def joules_per_image(kwh):
        return kwh * KWH_TO_J / n_images if kwh is not None else None

    return {
        "train_time_s": train_m["duration_s"],
        "train_energy_kwh": train_m["energy_kwh"],
        "train_gpu_energy_kwh": train_m["gpu_energy_kwh"],
        "train_net_energy_kwh": train_m.get("net_energy_kwh"),
        "train_net_gpu_energy_kwh": train_m.get("net_gpu_energy_kwh"),
        "train_gpu_power_mean_w": train_m.get("gpu_power_mean_w"),
        "gpu_energy_source": train_m.get("gpu_energy_source"),
        "train_emissions_kg": train_m["emissions_kg"],
        "test_passes": passes,
        "test_time_s": per_pass(test_m["duration_s"]),
        "test_energy_kwh": per_pass(test_m["energy_kwh"]),
        "test_emissions_kg": per_pass(test_m["emissions_kg"]),
        "test_energy_per_image_j": joules_per_image(test_m["energy_kwh"]),
        "test_net_energy_per_image_j": joules_per_image(test_m.get("net_energy_kwh")),
        "idle_power_w": idle["power_w"] if idle else None,
        "idle_gpu_power_w": idle["gpu_power_w"] if idle else None,
    }


# --------------------------------------------------------------------------- #
# Métricas
# --------------------------------------------------------------------------- #
def classification_metrics(y_true, y_pred, num_classes):
    labels = list(range(num_classes))
    metrics = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ("macro", "weighted"):
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=avg, zero_division=0
        )
        metrics.update({f"precision_{avg}": p, f"recall_{avg}": r, f"f1_{avg}": f1})
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return metrics, cm


# --------------------------------------------------------------------------- #
# Persistência dos resultados
# --------------------------------------------------------------------------- #
def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def save_confusion_matrix(cm, classes, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *classes])
        for cls, row in zip(classes, cm):
            writer.writerow([cls, *row.tolist()])


def save_history(history, path):
    if not history:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def append_summary(row, path):
    """Acrescenta uma linha ao CSV consolidado de todos os experimentos.

    É esse arquivo que alimenta a análise comparativa Red AI × Green AI.
    """
    path = Path(path)
    rows, fieldnames = [], []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
    # Colunas novas (ex.: vindas do script WNN) entram no final
    fieldnames += [k for k in row if k not in fieldnames]
    rows.append(row)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
