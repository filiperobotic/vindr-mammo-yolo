#!/usr/bin/env python3
"""
Adapta o CSV da versao PNG 1520x912 do VinDr-Mammo (pre-processamento do Mammo-CLIP:
mama recortada e redimensionada, colunas resized_xmin..resized_ymax) para o formato
esperado por prepare_vindr_mammo.py.

  - usa as caixas resized_* (as colunas xmin..ymax valem so para o DICOM original);
  - remove as imagens que tem alguma caixa com largura/altura nao positiva;
  - recorta as caixas que passam um pouco da borda da imagem.

  python adapt_mammoclip_csv.py --csv .../finding_annotations.csv --out anotacoes_png.csv
  python prepare_vindr_mammo.py --csv anotacoes_png.csv --images .../images_png \
      --out <saida> --no-crop --max-side 1520
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--height", type=int, default=1520)
ap.add_argument("--width", type=int, default=912)
a = ap.parse_args()

df = pd.read_csv(a.csv, low_memory=False)
has = df.resized_xmin.notna() & df.xmin.notna()
bad = has & ((df.resized_xmax <= df.resized_xmin) | (df.resized_ymax <= df.resized_ymin))
bad_imgs = set(df.loc[bad, "image_id"])
df = df[~df.image_id.isin(bad_imgs)].copy()
has = df.xmin.notna()
out = pd.DataFrame({
    "study_id": df.patient_id, "series_id": df.series_id,
    "image_id": df.image_id.str.replace(r"\.png$", "", regex=True),
    "laterality": df.laterality, "view_position": df["view"],
    "height": a.height, "width": a.width,
    "breast_birads": df.breast_birads, "breast_density": df.breast_density,
    "finding_categories": df.finding_categories, "finding_birads": df.finding_birads,
    "xmin": df.resized_xmin.clip(0, a.width).where(has), "ymin": df.resized_ymin.clip(0, a.height).where(has),
    "xmax": df.resized_xmax.clip(0, a.width).where(has), "ymax": df.resized_ymax.clip(0, a.height).where(has),
    "split": df.split,
})
out.to_csv(a.out, index=False)
print(f"imagens removidas por caixa invalida: {len(bad_imgs)} | linhas: {len(out)} | caixas: {int(has.sum())}")
