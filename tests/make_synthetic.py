#!/usr/bin/env python3
"""
Gera um mini "VinDr-Mammo" sintetico (DICOMs + finding_annotations.csv) para
testar o pipeline sem a base real. Reproduz as armadilhas da base:
MONOCHROME1 e MONOCHROME2, 12 bits com janela, mama em um dos lados conforme a
lateralidade, fundo preto e um marcador de texto fora da mama.

  python tests/make_synthetic.py --out /tmp/fake_vindr --studies 80
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid


def save_dicom(path: Path, arr12: np.ndarray, mono1: bool) -> None:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.Modality = "MG"
    ds.Rows, ds.Columns = arr12.shape
    ds.SamplesPerPixel = 1
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PhotometricInterpretation = "MONOCHROME1" if mono1 else "MONOCHROME2"
    stored = (4095 - arr12) if mono1 else arr12
    ds.WindowCenter, ds.WindowWidth = 2047, 4095
    ds.PixelData = stored.astype(np.uint16).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--studies", type=int, default=80)
    ap.add_argument("--h", type=int, default=880)
    ap.add_argument("--w", type=int, default=704)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    H, W = a.h, a.w
    rows = []
    for s in range(a.studies):
        study = f"study{s:04d}"
        split = "test" if s % 5 == 0 else "training"
        for k, (lat, view) in enumerate([("L", "CC"), ("L", "MLO"), ("R", "CC"), ("R", "MLO")]):
            image_id = f"{study}_{k}"
            img = np.zeros((H, W), np.float32)
            # mama: meia elipse encostada na borda esquerda (L) ou direita (R)
            cx = 0 if lat == "L" else W - 1
            cy = H // 2 + int(rng.integers(-40, 40))
            ax, ay = int(W * rng.uniform(0.45, 0.65)), int(H * rng.uniform(0.33, 0.45))
            cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, 1200.0, -1)
            tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 12) * 2500
            img = np.where(img > 0, img + tex + 300, 0)
            # marcador de texto fora da mama
            tx = W - 120 if lat == "L" else 20
            txt = np.zeros((H, W), np.uint8)
            cv2.putText(txt, f"{lat}{view}", (tx, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
            img[txt > 0] = 3500.0
            n_mass = int(rng.choice([0, 0, 1, 1, 2]))
            found = False
            for _ in range(n_mass):
                r = int(rng.integers(14, 38))
                for _try in range(20):
                    mx = int(rng.integers(r + 5, ax - r)) if lat == "L" else int(W - 1 - rng.integers(r + 5, ax - r))
                    my = int(cy + rng.integers(-ay + r + 5, ay - r - 5))
                    if ((mx - cx) / (ax - r - 4)) ** 2 + ((my - cy) / (ay - r - 4)) ** 2 < 1:
                        break
                else:
                    continue
                blob = np.zeros((H, W), np.float32)
                cv2.circle(blob, (mx, my), r, 1.0, -1)
                img += cv2.GaussianBlur(blob, (0, 0), r / 4) * 1500
                rows.append(dict(study_id=study, image_id=image_id, laterality=lat, view_position=view,
                                 height=H, width=W, finding_categories="['Mass']", finding_birads="BI-RADS 4",
                                 xmin=mx - r, ymin=my - r, xmax=mx + r, ymax=my + r, split=split))
                found = True
            if not found:
                rows.append(dict(study_id=study, image_id=image_id, laterality=lat, view_position=view,
                                 height=H, width=W, finding_categories="['No Finding']", finding_birads=np.nan,
                                 xmin=np.nan, ymin=np.nan, xmax=np.nan, ymax=np.nan, split=split))
            img = np.clip(img, 0, 4095)
            save_dicom(a.out / "images" / study / f"{image_id}.dicom", img.astype(np.uint16), mono1=bool(rng.random() < 0.4))
    pd.DataFrame(rows).to_csv(a.out / "finding_annotations.csv", index=False)
    print(f"{a.studies} estudos em {a.out}")


if __name__ == "__main__":
    main()
