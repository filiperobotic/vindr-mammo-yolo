#!/usr/bin/env python3
"""
VinDr-Mammo (DICOM + finding_annotations.csv)  ->  dataset no formato YOLO (Ultralytics).

O que este script faz, e por que cada passo importa para o mAP nao sair ~0:

  1. Le o DICOM aplicando VOI LUT / janela e INVERTE imagens MONOCHROME1
     (sem isso parte das imagens fica em negativo ou sem contraste).
  2. Converte para PNG 8 bits (16 bits nao e lido corretamente pelo Ultralytics).
  3. Recorta a regiao da mama (remove o fundo preto, que e ~50% da imagem) e
     DESLOCA as caixas para o sistema de coordenadas do recorte.
  4. Normaliza as caixas pelo tamanho REAL do array (largura para x, altura
     para y). O CSV traz as colunas na ordem (height, width): trocar as duas e
     um erro classico.
  5. Usa a divisao oficial (coluna `split`) e separa a validacao por ESTUDO
     (paciente), para nao haver vazamento entre treino e validacao.
  6. Escolhe o conjunto de classes. O padrao e so "Mass", que e o protocolo
     mais reportado na literatura (mAP50 ~0.60-0.70).

Exemplo:
  python prepare_vindr_mammo.py \
      --root /dados/vindr-mammo/1.0.0 --out /dados/vindr_mammo_yolo_mass \
      --classes mass --workers 16
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

try:
    import pydicom
    try:
        from pydicom.pixels import apply_voi_lut  # pydicom >= 3
    except ImportError:  # pydicom 2.x
        from pydicom.pixel_data_handlers.util import apply_voi_lut
except ImportError:  # so e necessario se a entrada for DICOM
    pydicom = None

ALL_CATEGORIES = [
    "Mass", "Suspicious Calcification", "Asymmetry", "Focal Asymmetry",
    "Global Asymmetry", "Architectural Distortion", "Skin Thickening",
    "Skin Retraction", "Nipple Retraction", "Suspicious Lymph Node",
]

# categoria do CSV -> nome da classe no dataset YOLO
CLASS_SETS: dict[str, dict[str, str]] = {
    "mass": {"Mass": "mass"},
    "mass_calc": {"Mass": "mass", "Suspicious Calcification": "calcification"},
    "four": {
        "Mass": "mass",
        "Suspicious Calcification": "calcification",
        "Asymmetry": "asymmetry",
        "Focal Asymmetry": "asymmetry",
        "Global Asymmetry": "asymmetry",
        "Architectural Distortion": "architectural_distortion",
    },
    "all": {c: c.lower().replace(" ", "_") for c in ALL_CATEGORIES},
}

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# --------------------------------------------------------------------------- #
# Leitura da imagem
# --------------------------------------------------------------------------- #
def read_dicom_8bit(path: Path, use_voi: bool = True) -> np.ndarray:
    """DICOM -> uint8 (H, W), tecido claro sobre fundo escuro."""
    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array
    if use_voi:
        try:
            arr = apply_voi_lut(arr, ds)
        except Exception:
            pass  # sem janela valida: cai no min-max abaixo
    arr = arr.astype(np.float32)
    if str(getattr(ds, "PhotometricInterpretation", "")).strip() == "MONOCHROME1":
        arr = arr.max() - arr
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros(arr.shape, np.uint8)
    return ((arr - lo) / (hi - lo) * 255.0 + 0.5).astype(np.uint8)


def read_image(path: Path, use_voi: bool) -> np.ndarray:
    if path.suffix.lower() in IMG_EXTS:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"nao foi possivel ler {path}")
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img.dtype != np.uint8:
            img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return img
    if pydicom is None:
        raise ImportError("pydicom nao instalado (pip install pydicom)")
    return read_dicom_8bit(path, use_voi)


def find_image(images_dir: Path, study_id: str, image_id: str) -> Path | None:
    for ext in (".dicom", ".dcm", ".png", ".jpg"):
        for p in (images_dir / study_id / f"{image_id}{ext}", images_dir / f"{image_id}{ext}"):
            if p.exists():
                return p
    return None


# --------------------------------------------------------------------------- #
# Recorte da mama
# --------------------------------------------------------------------------- #
def breast_bbox(img: np.ndarray, thr: int = 12, margin: float = 0.01) -> tuple[int, int, int, int]:
    """Caixa (x0, y0, x1, y1) do maior componente conexo acima do fundo."""
    h, w = img.shape
    f = max(1, min(h, w) // 512)  # trabalha em baixa resolucao
    small = cv2.resize(img, (w // f, h // f), interpolation=cv2.INTER_AREA)
    mask = (cv2.GaussianBlur(small, (5, 5), 0) > thr).astype(np.uint8)
    k = max(3, (min(small.shape) // 100) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return 0, 0, w, h
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = stats[i]
    if area < 0.05 * mask.size:  # recorte suspeito: mantem a imagem inteira
        return 0, 0, w, h
    mx, my = int(margin * w), int(margin * h)
    return (max(0, x * f - mx), max(0, y * f - my),
            min(w, (x + bw) * f + mx), min(h, (y + bh) * f + my))


# --------------------------------------------------------------------------- #
# Processamento de uma imagem (executado em paralelo)
# --------------------------------------------------------------------------- #
def process_one(job: dict) -> dict:
    out_img = Path(job["out_img"])
    out_lbl = Path(job["out_lbl"])
    rec = {k: job[k] for k in ("image_id", "study_id", "split", "laterality", "view_position")}
    try:
        img = read_image(Path(job["src"]), job["use_voi"])
        h, w = img.shape
        rec.update(orig_h=h, orig_w=w, csv_h=job["csv_h"], csv_w=job["csv_w"])

        boxes = np.array(job["boxes"], np.float32).reshape(-1, 5)  # cls, x0, y0, x1, y1 (pixels do CSV)
        # Se a imagem lida nao tem o tamanho informado no CSV (ex.: PNG ja reduzido),
        # reescala as caixas. Para DICOM original isso nao deve acontecer.
        sx, sy = w / job["csv_w"], h / job["csv_h"]
        rec["size_mismatch"] = bool(abs(sx - 1) > 1e-3 or abs(sy - 1) > 1e-3)
        boxes[:, [1, 3]] *= sx
        boxes[:, [2, 4]] *= sy
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, w)
        boxes[:, [2, 4]] = boxes[:, [2, 4]].clip(0, h)

        x0, y0, x1, y1 = breast_bbox(img) if job["crop"] else (0, 0, w, h)
        rec["crop_expanded"] = False
        if len(boxes):  # nunca deixa uma anotacao fora do recorte
            bx0, by0 = int(np.floor(boxes[:, 1].min())), int(np.floor(boxes[:, 2].min()))
            bx1, by1 = int(np.ceil(boxes[:, 3].max())), int(np.ceil(boxes[:, 4].max()))
            if bx0 < x0 or by0 < y0 or bx1 > x1 or by1 > y1:
                rec["crop_expanded"] = True
                x0, y0, x1, y1 = min(x0, bx0), min(y0, by0), max(x1, bx1), max(y1, by1)
        img = img[y0:y1, x0:x1]
        ch, cw = img.shape

        scale = min(1.0, job["max_side"] / max(ch, cw))
        if scale < 1.0:
            img = cv2.resize(img, (round(cw * scale), round(ch * scale)), interpolation=cv2.INTER_AREA)
        oh, ow = img.shape

        lines = []
        for c, a, b, cc, d in boxes:
            a, cc = a - x0, cc - x0
            b, d = b - y0, d - y0
            bw, bh = cc - a, d - b
            if bw * scale < 2 or bh * scale < 2:
                continue
            lines.append(f"{int(c)} {(a + cc) / 2 / cw:.6f} {(b + d) / 2 / ch:.6f} {bw / cw:.6f} {bh / ch:.6f}")

        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_lbl.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_img), img)
        out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
        rec.update(crop_x0=x0, crop_y0=y0, crop_x1=x1, crop_y1=y1, scale=scale,
                   out_h=oh, out_w=ow, n_boxes=len(lines), file=str(out_img), error="")
    except Exception as e:  # registra e segue
        rec.update(error=f"{type(e).__name__}: {e}")
    return rec


# --------------------------------------------------------------------------- #
def parse_categories(s) -> list[str]:
    if isinstance(s, list):
        return s
    try:
        v = ast.literal_eval(s)
        return list(v) if isinstance(v, (list, tuple)) else [str(v)]
    except Exception:
        return [str(s)]


def sample_negatives(neg_ids: list[str], n_pos: int, ratio: float, rng) -> list[str]:
    if ratio < 0:
        return neg_ids
    k = min(len(neg_ids), int(round(ratio * n_pos)))
    return sorted(rng.choice(neg_ids, size=k, replace=False).tolist()) if k else []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, help="pasta do VinDr-Mammo (contem finding_annotations.csv e images/)")
    ap.add_argument("--csv", type=Path, help="caminho do finding_annotations.csv (padrao: ROOT/finding_annotations.csv)")
    ap.add_argument("--images", type=Path, help="pasta das imagens (padrao: ROOT/images)")
    ap.add_argument("--out", type=Path, required=True, help="pasta de saida do dataset YOLO")
    ap.add_argument("--classes", choices=list(CLASS_SETS), default="mass")
    ap.add_argument("--no-crop", action="store_true", help="nao recortar a regiao da mama")
    ap.add_argument("--no-voi", action="store_true", help="nao aplicar VOI LUT/janela do DICOM")
    ap.add_argument("--max-side", type=int, default=2048, help="maior lado do PNG salvo (use >= imgsz do treino)")
    ap.add_argument("--val-frac", type=float, default=0.15, help="fracao dos ESTUDOS de treino usada na validacao")
    ap.add_argument("--neg-ratio-train", type=float, default=0.25,
                    help="imagens sem caixa por imagem com caixa no treino (0 = nenhuma, -1 = todas)")
    ap.add_argument("--neg-ratio-eval", type=float, default=0.0,
                    help="idem para val/test (0 = so imagens anotadas, -1 = todas)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="processa so N imagens por split (teste rapido)")
    args = ap.parse_args()

    csv = args.csv or (args.root / "finding_annotations.csv")
    images_dir = args.images or (args.root / "images")
    df = pd.read_csv(csv)
    need = {"study_id", "image_id", "height", "width", "finding_categories", "xmin", "ymin", "xmax", "ymax", "split"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"colunas ausentes no CSV: {sorted(missing)}")

    cmap = CLASS_SETS[args.classes]
    names = list(dict.fromkeys(cmap.values()))
    cid = {n: i for i, n in enumerate(names)}
    rng = np.random.default_rng(args.seed)

    # ---- caixas por imagem ------------------------------------------------ #
    meta, boxes = {}, {}
    for r in df.itertuples(index=False):
        meta.setdefault(r.image_id, r)
        boxes.setdefault(r.image_id, set())
        if pd.isna(r.xmin):
            continue
        for cat in parse_categories(r.finding_categories):
            if cat in cmap:
                boxes[r.image_id].add((cid[cmap[cat]], float(r.xmin), float(r.ymin), float(r.xmax), float(r.ymax)))

    # ---- divisao: oficial para teste; validacao separada por estudo -------- #
    split_of = {}
    train_studies = sorted({m.study_id for m in meta.values() if str(m.split).lower().startswith("train")})
    pos_studies = {meta[i].study_id for i, b in boxes.items() if b}
    val_studies = set()
    for group in ([s for s in train_studies if s in pos_studies], [s for s in train_studies if s not in pos_studies]):
        group = list(rng.permutation(group))
        val_studies.update(group[: int(round(args.val_frac * len(group)))])
    for i, m in meta.items():
        if str(m.split).lower().startswith("train"):
            split_of[i] = "val" if m.study_id in val_studies else "train"
        else:
            split_of[i] = "test"

    # ---- selecao de imagens ------------------------------------------------ #
    # so sorteia negativas entre as imagens que existem no disco (permite download parcial da base)
    src_of = {i: find_image(images_dir, str(m.study_id), str(i)) for i, m in meta.items()}
    jobs, summary = [], {}
    for sp in ("train", "val", "test"):
        ids = sorted(i for i in meta if split_of[i] == sp)
        pos = [i for i in ids if boxes[i]]
        neg = [i for i in ids if not boxes[i] and src_of[i]]
        ratio = args.neg_ratio_train if sp == "train" else args.neg_ratio_eval
        chosen = pos + sample_negatives(neg, len(pos), ratio, rng)
        if args.limit:
            chosen = chosen[: args.limit]
        summary[sp] = dict(imagens=len(chosen), com_caixa=sum(1 for i in chosen if boxes[i]),
                           caixas=sum(len(boxes[i]) for i in chosen))
        for i in chosen:
            m = meta[i]
            src = src_of[i]
            jobs.append(dict(
                image_id=i, study_id=m.study_id, split=sp,
                laterality=getattr(m, "laterality", ""), view_position=getattr(m, "view_position", ""),
                csv_h=int(m.height), csv_w=int(m.width), src=str(src) if src else "",
                boxes=sorted(boxes[i]), crop=not args.no_crop, use_voi=not args.no_voi, max_side=args.max_side,
                out_img=str(args.out / "images" / sp / f"{i}.png"),
                out_lbl=str(args.out / "labels" / sp / f"{i}.txt"),
            ))

    not_found = [j for j in jobs if not j["src"]]
    if not_found:
        print(f"[aviso] {len(not_found)} imagens nao encontradas em {images_dir} "
              f"(ex.: {not_found[0]['study_id']}/{not_found[0]['image_id']}.dicom)")
        if len(not_found) == len(jobs):
            sys.exit("nenhuma imagem encontrada: confira --images")
        jobs = [j for j in jobs if j["src"]]

    print(f"classes: {names}")
    for sp, s in summary.items():
        print(f"  {sp:5s}: {s}")
    print(f"convertendo {len(jobs)} imagens com {args.workers} processos...")

    recs = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, rec in enumerate(ex.map(process_one, jobs, chunksize=4), 1):
            recs.append(rec)
            if k % 200 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}", flush=True)

    man = pd.DataFrame(recs)
    args.out.mkdir(parents=True, exist_ok=True)
    man.to_csv(args.out / "manifest.csv", index=False)
    errs = man[man["error"] != ""]
    if len(errs):
        print(f"[aviso] {len(errs)} imagens com erro (veja manifest.csv). Primeiro: {errs.iloc[0]['error']}")
    ok = man[man["error"] == ""]
    if len(ok):
        if ok["size_mismatch"].any():
            print(f"[aviso] {int(ok['size_mismatch'].sum())} imagens com tamanho diferente do CSV; caixas reescaladas.")
        if ok["crop_expanded"].any():
            print(f"[info] recorte ampliado em {int(ok['crop_expanded'].sum())} imagens para conter as caixas.")

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    (args.out / "prepare_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    print(f"pronto: {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
