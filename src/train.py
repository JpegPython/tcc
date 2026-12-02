"""Treino e avaliação de CNNs com medição de energia/emissões via CodeCarbon.

Exemplos:
    python src/train.py --data-dir data/plantvillage --model mobilenet_v3_small
    python src/train.py --data-dir data/plantdoc --model resnet50 --epochs 30
    python src/train.py --data-dir data/plantvillage --model vgg16 --freeze-backbone

Saídas em <output-dir>/<run_id>/:
    config.json, metrics.json, history.csv, confusion_matrix.csv,
    emissions.csv (CodeCarbon), best.pt
e uma linha nova em <output-dir>/summary.csv, com todos os experimentos.
"""

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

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

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Nome → (construtor do torchvision, paradigma, tipo da cabeça)
MODELS = {
    "vgg16": (models.vgg16, "red", "vgg"),
    "resnet18": (models.resnet18, "red", "resnet"),
    "resnet50": (models.resnet50, "red", "resnet"),
    "mobilenet_v2": (models.mobilenet_v2, "green", "mobilenet_v2"),
    "mobilenet_v3_small": (models.mobilenet_v3_small, "green", "mobilenet_v3"),
    "mobilenet_v3_large": (models.mobilenet_v3_large, "green", "mobilenet_v3"),
    "squeezenet1_1": (models.squeezenet1_1, "green", "squeezenet"),
}


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
def build_model(name, num_classes, pretrained):
    """Cria o modelo e troca a última camada pelo número de classes do dataset.

    Retorna (modelo, cabeça), onde a cabeça é o módulo novo, usado pelo
    --freeze-backbone para saber o que continua treinável.
    """
    builder, _, head_type = MODELS[name]
    model = builder(weights="DEFAULT" if pretrained else None)

    if head_type == "vgg":
        head = model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif head_type == "resnet":
        head = model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif head_type == "mobilenet_v2":
        head = model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif head_type == "mobilenet_v3":
        head = model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif head_type == "squeezenet":
        head = model.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=1)
        model.num_classes = num_classes
    return model, head


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def count_flops(model, img_size, device):
    """MACs de uma inferência (batch 1). Requer `thop`; retorna None sem ele."""
    try:
        from thop import profile
    except ImportError:
        return None
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    macs, _ = profile(copy.deepcopy(model), inputs=(dummy,), verbose=False)
    return macs


def model_size_mb(path):
    return Path(path).stat().st_size / 1024**2


# --------------------------------------------------------------------------- #
# Dados
# --------------------------------------------------------------------------- #
class ImageListDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def build_transforms(img_size):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 256 / 224)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


# --------------------------------------------------------------------------- #
# Treino / avaliação
# --------------------------------------------------------------------------- #
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=amp):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += x.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            out = model(x)
        y_pred.extend(out.argmax(1).cpu().tolist())
        y_true.extend(y.tolist())
    return y_true, y_pred


@torch.no_grad()
def measure_latency(model, img_size, device, n_warmup=10, n_runs=100):
    """Latência média (ms) de uma imagem por vez, o cenário de uso em campo."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(n_warmup):
        model(x)
    sync(device)
    start = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    sync(device)
    return (time.perf_counter() - start) / n_runs * 1000


@torch.no_grad()
def measure_cpu_latency(model, img_size, threads, n_warmup=3, n_runs=20):
    """Latência média (ms) em CPU com poucas threads: proxy do custo de uso no campo.

    Mede num Xeon, que é mais rápido que um celular de entrada, então o valor
    absoluto é otimista. O que importa aqui é a comparação *entre* modelos; o
    valor absoluto deve ser validado depois no dispositivo real.
    """
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    cpu_model = copy.deepcopy(model).cpu().float().eval()
    try:
        return measure_latency(cpu_model, img_size, torch.device("cpu"), n_warmup, n_runs)
    finally:
        torch.set_num_threads(prev_threads)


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
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--no-pretrained", action="store_true", help="treinar do zero (sem pesos da ImageNet)")
    p.add_argument("--freeze-backbone", action="store_true", help="treina só a última camada")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5, help="early stopping (épocas sem melhora no F1 de validação)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--amp", action="store_true",
                   help="mixed precision FP16 (a P100 não tem Tensor Cores: ganho modesto)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="results")
    p.add_argument("--country", default="BRA", help="ISO-3 do país para a intensidade de carbono")
    p.add_argument("--gpu-ids", type=int, nargs="*", help="GPUs medidas pelo CodeCarbon (padrão: todas as visíveis)")
    p.add_argument("--gpu-mem-fraction", type=float,
                   help="limita a memória de GPU do processo (ex.: 0.35 nas GPUs compartilhadas 0-2 da DGX)")
    p.add_argument("--tag", default="debug",
                   help="rótulo da execução no summary.csv (ex.: debug, final). Use 'final' só em GPU exclusiva")
    p.add_argument("--cpu-threads", type=int, default=1,
                   help="medida complementar: latência em CPU com N threads, feita no fim, "
                        "fora da GPU (0 desliga)")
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
    # índice explícito: várias funções de torch.cuda exigem "cuda:0", não "cuda".
    # Dentro do container só a GPU passada em --gpus é visível, e ela é sempre a 0.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp = args.amp and device.type == "cuda"
    if args.gpu_mem_fraction and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction, device)

    dataset_name = args.dataset_name or Path(args.data_dir).resolve().name
    if args.min_class_images:  # separa na análise os resultados com e sem filtro
        dataset_name += f"-min{args.min_class_images}"
    run_id = make_run_id(args.model, dataset_name)
    run_dir = Path(args.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- dados ----
    train_s, val_s, test_s, classes = load_splits(args.data_dir, seed=args.seed,
                                                  min_class_images=args.min_class_images)
    train_tf, eval_tf = build_transforms(args.img_size)
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                     pin_memory=device.type == "cuda")
    train_loader = DataLoader(ImageListDataset(train_s, train_tf), shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(ImageListDataset(val_s, eval_tf), **loader_kw)
    test_loader = DataLoader(ImageListDataset(test_s, eval_tf), **loader_kw)

    # ---- modelo ----
    model, head = build_model(args.model, len(classes), pretrained=not args.no_pretrained)
    if args.freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for p in head.parameters():
            p.requires_grad = True
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    if hasattr(torch.amp, "GradScaler"):  # PyTorch >= 2.3
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp)

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    config = {**vars(args), "run_id": run_id, "dataset": dataset_name, "device": gpu_name,
              "paradigm": MODELS[args.model][1], "classes": classes,
              "n_train": len(train_s), "n_val": len(val_s), "n_test": len(test_s)}
    save_json(config, run_dir / "config.json")
    print(f"[{run_id}] {len(classes)} classes | treino={len(train_s)} val={len(val_s)} "
          f"teste={len(test_s)} | {gpu_name}")

    track_kw = dict(run_id=run_id, output_dir=run_dir, country_iso_code=args.country, gpu_ids=args.gpu_ids)

    # ---- linha de base: consumo parado, com a GPU já inicializada (modelo carregado) ----
    idle = measure_idle(args.idle_seconds, **track_kw)
    if idle:
        print(f"  consumo ocioso: {idle['power_w'] or 0:.1f} W (GPU: {idle['gpu_power_w'] or 0:.1f} W)")

    # ---- treino (inclui validação por época, que faz parte do custo) ----
    history, best_f1, best_state, best_epoch, bad_epochs = [], -1.0, None, 0, 0
    with measure("train", **track_kw) as train_m:
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, amp)
            y_true, y_pred = predict(model, val_loader, device, amp)
            val_metrics, _ = classification_metrics(y_true, y_pred, len(classes))
            scheduler.step()
            sync(device)

            history.append({"epoch": epoch, "train_loss": loss, "train_acc": acc,
                            "val_acc": val_metrics["accuracy"], "val_f1_macro": val_metrics["f1_macro"],
                            "epoch_time_s": time.perf_counter() - t0})
            print(f"  época {epoch:3d} | loss {loss:.4f} | acc {acc:.4f} | "
                  f"val_acc {val_metrics['accuracy']:.4f} | val_f1 {val_metrics['f1_macro']:.4f}")

            if val_metrics["f1_macro"] > best_f1:
                best_f1, best_epoch, bad_epochs = val_metrics["f1_macro"], epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    print(f"  early stopping na época {epoch} (melhor: {best_epoch})")
                    break
    save_history(history, run_dir / "history.csv")
    model.load_state_dict(best_state)
    add_net_energy(train_m, idle)

    # ---- teste (inferência) ----
    # Leitura de potência a cada 1 s e passadas repetidas até --min-test-seconds:
    # nos modelos leves uma passada dura poucos segundos, pouco para o CodeCarbon.
    with measure("test", measure_power_secs=1, **track_kw) as test_m:
        start = time.perf_counter()
        y_true, y_pred = predict(model, test_loader, device, amp)
        passes = 1
        while time.perf_counter() - start < args.min_test_seconds:
            predict(model, test_loader, device, amp)
            passes += 1
        sync(device)
    test_m["passes"] = passes
    add_net_energy(test_m, idle)
    test_metrics, cm = classification_metrics(y_true, y_pred, len(classes))
    save_confusion_matrix(cm, classes, run_dir / "confusion_matrix.csv")

    # ---- custo do modelo ----
    total_params, trainable_params = count_params(model)
    macs = count_flops(model, args.img_size, device)
    latency_ms = measure_latency(model, args.img_size, device)
    cpu_latency_ms = (measure_cpu_latency(model, args.img_size, args.cpu_threads)
                      if args.cpu_threads > 0 else None)
    ckpt = run_dir / "best.pt"
    torch.save(model.state_dict(), ckpt)
    size_mb = model_size_mb(ckpt)
    if not args.save_model:  # tamanho já medido; apaga para poupar disco
        ckpt.unlink()

    metrics = {
        "test": test_metrics,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_f1_macro": best_f1,
        "params_total": total_params,
        "params_trainable": trainable_params,
        "macs": macs,
        "model_size_mb": size_mb,
        "latency_ms_bs1": latency_ms,
        "cpu_latency_ms": cpu_latency_ms,
        "cpu_threads": args.cpu_threads,
        "test_time_per_image_ms": test_m["duration_s"] / (passes * len(test_s)) * 1000,
        "idle": idle,
        "train": train_m,
        "inference": test_m,
    }
    save_json(metrics, run_dir / "metrics.json")

    append_summary({
        "run_id": run_id, "tag": args.tag, "dataset": dataset_name, "model": args.model,
        "paradigm": config["paradigm"], "pretrained": not args.no_pretrained,
        "freeze_backbone": args.freeze_backbone, "img_size": args.img_size,
        "lr": args.lr, "epochs_max": args.epochs, "batch_size": args.batch_size,
        "seed": args.seed, "device": gpu_name,
        "epochs_run": len(history), "best_epoch": best_epoch,
        "val_f1_macro": best_f1,
        **{f"test_{k}": v for k, v in test_metrics.items()},
        "params_total": total_params, "params_trainable": trainable_params,
        "macs": macs, "model_size_mb": size_mb, "latency_ms_bs1": latency_ms,
        "cpu_latency_ms": cpu_latency_ms, "cpu_threads": args.cpu_threads,
        **energy_columns(train_m, test_m, idle, len(test_s)),
    }, Path(args.output_dir) / "summary.csv")

    print(f"[{run_id}] teste: acc={test_metrics['accuracy']:.4f} f1={test_metrics['f1_macro']:.4f} | "
          f"treino: {train_m['duration_s']/60:.1f} min, {train_m['energy_kwh'] or 0:.4f} kWh, "
          f"{(train_m['emissions_kg'] or 0)*1000:.2f} gCO2eq")


if __name__ == "__main__":
    main()
