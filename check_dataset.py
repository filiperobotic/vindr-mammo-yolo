#!/usr/bin/env python3
"""
Diagnostico de um dataset YOLO (qualquer um: o gerado aqui ou um ja existente).

Rode ANTES de treinar. Ele aponta as causas mais comuns de mAP ~0:
  - rotulos fora de [0, 1] ou com id de classe invalido;
  - imagens sem arquivo de rotulo correspondente (pastas images/ x labels/);
  - caixas que ficam com poucos pixels no imgsz de treino;
  - imagens invertidas (MONOCHROME1 nao tratado) ou sem contraste;
  - e salva imagens com as caixas desenhadas, para conferencia VISUAL.

Exemplo:
  python check_dataset.py --data /dados/vindr_mammo_yolo_mass/data.yaml --imgsz 1280
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def label_path(img: Path) -> Path:
    """Mesma regra do Ultralytics: troca o ultimo /images/ por /labels/."""
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def list_images(root: Path, entry: str) -> list[Path]:
    p = Path(entry)
    p = p if p.is_absolute() else root / p
    if p.is_file():  # lista .txt
        return [Path(l.strip()) for l in p.read_text().splitlines() if l.strip()]
    return sorted(q for q in p.rglob("*") if q.suffix.lower() in EXTS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="data.yaml do dataset")
    ap.add_argument("--imgsz", type=int, default=1280, help="imgsz que sera usado no treino")
    ap.add_argument("--n-vis", type=int, default=24, help="imagens com caixas desenhadas por split")
    ap.add_argument("--out", type=Path, default=None, help="pasta das visualizacoes (padrao: <dataset>/check)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.data.read_text())
    root = Path(cfg.get("path", args.data.parent))
    if not root.is_absolute():
        root = (args.data.parent / root).resolve()
    names = cfg["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    nc = len(names)
    out = args.out or (root / "check")
    out.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(args.seed)
    problems: list[str] = []

    for sp in ("train", "val", "test"):
        if sp not in cfg or not cfg[sp]:
            continue
        imgs = list_images(root, cfg[sp])
        n_missing = n_empty = n_bad_range = n_bad_cls = n_bad_fmt = 0
        per_cls = np.zeros(nc, int)
        sizes_px, positives = [], []
        for im in imgs:
            lp = label_path(im)
            if not lp.exists():
                n_missing += 1
                continue
            rows = [l.split() for l in lp.read_text().splitlines() if l.strip()]
            if not rows:
                n_empty += 1
                continue
            positives.append(im)
            for r in rows:
                if len(r) != 5:
                    n_bad_fmt += 1
                    continue
                c, x, y, w, h = int(float(r[0])), *map(float, r[1:])
                if not (0 <= c < nc):
                    n_bad_cls += 1
                    continue
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    n_bad_range += 1
                    continue
                per_cls[c] += 1
                sizes_px.append((w, h))

        print(f"\n== {sp}: {len(imgs)} imagens ==")
        print(f"  com caixas: {len(positives)} | rotulo vazio (fundo): {n_empty} | SEM arquivo de rotulo: {n_missing}")
        print("  caixas por classe: " + ", ".join(f"{names[i]}={per_cls[i]}" for i in range(nc)))
        if not imgs:
            problems.append(f"[{sp}] nenhuma imagem encontrada")
            continue
        if n_missing > 0.5 * len(imgs):
            problems.append(f"[{sp}] {n_missing}/{len(imgs)} imagens sem arquivo de rotulo: o Ultralytics as trata "
                            "como fundo. Confira a estrutura images/<split> x labels/<split> e os nomes dos arquivos.")
        if n_bad_range:
            problems.append(f"[{sp}] {n_bad_range} caixas fora de [0,1]: coordenadas nao normalizadas "
                            "(ou normalizadas pela dimensao errada). O Ultralytics DESCARTA o arquivo inteiro.")
        if n_bad_cls:
            problems.append(f"[{sp}] {n_bad_cls} caixas com id de classe fora de 0..{nc - 1}.")
        if n_bad_fmt:
            problems.append(f"[{sp}] {n_bad_fmt} linhas que nao tem 5 colunas (cls cx cy w h).")
        if sp != "train" and len(positives) == 0:
            problems.append(f"[{sp}] nenhuma imagem com caixa: o mAP sera 0 por construcao.")
        for i in range(nc):
            if sp == "train" and per_cls[i] < 50:
                problems.append(f"[train] classe '{names[i]}' tem so {per_cls[i]} caixas: AP dessa classe sera ~0 "
                                "e puxa o mAP medio para baixo.")

        # ---- imagens: tamanho, contraste, polaridade --------------------- #
        sample = rnd.sample(imgs, min(40, len(imgs)))
        shapes, border_minus_center, stds, dtypes = [], [], [], set()
        for im in sample:
            a = cv2.imread(str(im), cv2.IMREAD_UNCHANGED)
            if a is None:
                problems.append(f"[{sp}] imagem ilegivel: {im}")
                continue
            dtypes.add(str(a.dtype))
            g = a if a.ndim == 2 else a[..., 0]
            g = g.astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0)
            h, w = g.shape
            shapes.append((h, w))
            stds.append(float(g.std()))
            b = max(2, min(h, w) // 50)
            # fundo de mamografia e escuro: as faixas superior/inferior devem ser mais escuras que o centro
            border = np.concatenate([g[:b].ravel(), g[-b:].ravel()])
            border_minus_center.append(float(np.median(border) - np.median(g[h // 4: 3 * h // 4, w // 4: 3 * w // 4])))
        if shapes:
            hs, ws = np.array(shapes).T
            print(f"  tamanho (amostra): H mediana={int(np.median(hs))}, W mediana={int(np.median(ws))}, dtype={sorted(dtypes)}")
            if "uint16" in dtypes:
                problems.append(f"[{sp}] ha PNG de 16 bits: converta para 8 bits (o carregador do Ultralytics espera uint8).")
            if np.median(stds) < 0.05:
                problems.append(f"[{sp}] imagens com contraste muito baixo (desvio mediano {np.median(stds):.3f}): "
                                "provavel falta de janelamento/VOI LUT na conversao do DICOM.")
            frac_inv = float(np.mean(np.array(border_minus_center) > 0.15))
            if frac_inv > 0.1:
                problems.append(f"[{sp}] ~{100 * frac_inv:.0f}% das imagens parecem INVERTIDAS (borda clara): "
                                "MONOCHROME1 nao tratado na conversao.")
            if sizes_px:
                # tamanho da caixa apos o letterbox do Ultralytics (maior lado -> imgsz)
                med_h, med_w = float(np.median(hs)), float(np.median(ws))
                r = args.imgsz / max(med_h, med_w)
                wh = np.array(sizes_px) * np.array([med_w, med_h]) * r
                side = np.sqrt(wh[:, 0] * wh[:, 1])
                q = np.percentile(side, [5, 25, 50, 75])
                print(f"  lado da caixa em imgsz={args.imgsz}: p5={q[0]:.0f}px p25={q[1]:.0f}px mediana={q[2]:.0f}px p75={q[3]:.0f}px")
                small = float(np.mean(side < 16))
                if small > 0.25:
                    problems.append(f"[{sp}] {100 * small:.0f}% das caixas ficam com menos de 16 px em imgsz={args.imgsz}: "
                                    "aumente o imgsz e/ou recorte a mama.")

        # ---- visualizacao ------------------------------------------------- #
        vis_dir = out / sp
        vis_dir.mkdir(parents=True, exist_ok=True)
        for im in rnd.sample(positives, min(args.n_vis, len(positives))):
            a = cv2.imread(str(im), cv2.IMREAD_COLOR)
            if a is None:
                continue
            h, w = a.shape[:2]
            t = max(2, round(max(h, w) / 500))
            for r in (l.split() for l in label_path(im).read_text().splitlines() if l.strip()):
                c, x, y, bw, bh = int(float(r[0])), *map(float, r[1:5])
                p1 = (round((x - bw / 2) * w), round((y - bh / 2) * h))
                p2 = (round((x + bw / 2) * w), round((y + bh / 2) * h))
                cv2.rectangle(a, p1, p2, (0, 255, 0), t)
                cv2.putText(a, str(names.get(c, c)), (p1[0], max(0, p1[1] - 2 * t)),
                            cv2.FONT_HERSHEY_SIMPLEX, t / 3, (0, 255, 0), max(1, t // 2))
            f = 1024 / max(h, w)
            if f < 1:
                a = cv2.resize(a, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(vis_dir / f"{im.stem}.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 85])

    print(f"\nvisualizacoes salvas em: {out}")
    print("ABRA algumas e confirme que cada caixa esta sobre a lesao. Este e o teste que mais importa.\n")
    if problems:
        print("PROBLEMAS ENCONTRADOS:")
        for p in problems:
            print("  - " + p)
        raise SystemExit(1)
    print("Nenhum problema estrutural encontrado.")


if __name__ == "__main__":
    main()
