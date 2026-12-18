#!/usr/bin/env python3
"""
Treina um YOLO (Ultralytics) no dataset gerado por prepare_vindr_mammo.py e
avalia o melhor checkpoint no conjunto de TESTE oficial.

Exemplo (1 GPU de 24 GB):
  python train.py --data /dados/vindr_mammo_yolo_mass/data.yaml \
      --model yolo26m.pt --imgsz 1280 --batch 8 --epochs 100 --name mass_y26m_1280

Qualquer hiperparametro do Ultralytics pode ser passado em --set, ex.:
  --set mosaic=0.5 lr0=0.001 optimizer=AdamW
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def parse_kv(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                continue
        if isinstance(v, str) and v.lower() in ("true", "false"):
            v = v.lower() == "true"
        out[k] = v
    return out


def metrics_dict(m) -> dict:
    d = dict(precision=float(m.box.mp), recall=float(m.box.mr),
             mAP50=float(m.box.map50), mAP50_95=float(m.box.map), per_class={})
    for i, c in enumerate(m.box.ap_class_index):
        d["per_class"][m.names[int(c)]] = dict(AP50=float(m.box.ap50[i]), AP50_95=float(m.box.ap[i]))
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo26m.pt", help="yolo26{n,s,m,l,x}.pt, yolo11m.pt, yolov8m.pt, ...")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default="runs/vindr_mammo")
    ap.add_argument("--name", default="exp")
    ap.add_argument("--set", nargs="*", default=[], metavar="K=V", help="sobrescreve argumentos do Ultralytics")
    args = ap.parse_args()

    cfg = dict(
        data=args.data, imgsz=args.imgsz, epochs=args.epochs, patience=args.patience, batch=args.batch,
        device=args.device, workers=args.workers, seed=args.seed, project=args.project, name=args.name,
        pretrained=True, cos_lr=True, plots=True,
        # Aumentos: so o que faz sentido em mamografia (tons de cinza, anatomia fixa).
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.2,
        degrees=5.0, translate=0.1, scale=0.3, shear=0.0, perspective=0.0,
        fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=15, mixup=0.0,
    )
    cfg.update(parse_kv(args.set))

    model = YOLO(args.model)
    model.train(**cfg)

    save_dir = Path(model.trainer.save_dir)
    best = YOLO(save_dir / "weights" / "best.pt")
    out = {}
    for split in ("val", "test"):
        m = best.val(data=args.data, split=split, imgsz=args.imgsz, batch=args.batch, device=args.device,
                     conf=0.001, plots=(split == "test"), project=str(save_dir), name=f"eval_{split}", exist_ok=True)
        out[split] = metrics_dict(m)
        print(f"[{split}] P={out[split]['precision']:.3f} R={out[split]['recall']:.3f} "
              f"mAP50={out[split]['mAP50']:.3f} mAP50-95={out[split]['mAP50_95']:.3f}")
    (save_dir / "final_metrics.json").write_text(json.dumps(out, indent=2))
    print(f"metricas salvas em {save_dir / 'final_metrics.json'}")


if __name__ == "__main__":
    main()
