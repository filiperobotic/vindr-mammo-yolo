#!/usr/bin/env python3
"""
Avalia um checkpoint em um split do dataset (padrao: teste oficial).

  python evaluate.py --weights runs/vindr_mammo/mass_y26m_1280/weights/best.pt \
      --data /dados/vindr_mammo_yolo_mass/data.yaml --imgsz 1280 --split test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=None, help="arquivo .json de saida")
    args = ap.parse_args()

    model = YOLO(args.weights)
    m = model.val(data=args.data, split=args.split, imgsz=args.imgsz, batch=args.batch,
                  device=args.device, conf=0.001, plots=True)
    res = dict(weights=args.weights, split=args.split, imgsz=args.imgsz,
               precision=float(m.box.mp), recall=float(m.box.mr),
               mAP50=float(m.box.map50), mAP50_95=float(m.box.map), per_class={})
    for i, c in enumerate(m.box.ap_class_index):
        res["per_class"][m.names[int(c)]] = dict(AP50=float(m.box.ap50[i]), AP50_95=float(m.box.ap[i]))
    print(json.dumps(res, indent=2))
    out = Path(args.out) if args.out else Path(m.save_dir) / f"metrics_{args.split}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"salvo em {out}")


if __name__ == "__main__":
    main()
