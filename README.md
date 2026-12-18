# YOLO no VinDr-Mammo: baseline reprodutível

Pipeline mínimo para treinar um YOLO (Ultralytics, incluindo YOLO26) no VinDr-Mammo
e chegar a um mAP compatível com a literatura.

| Arquivo | Função |
|---|---|
| `prepare_vindr_mammo.py` | DICOM + `finding_annotations.csv` → dataset YOLO (PNG 8 bits, recorte da mama, rótulos, split) |
| `adapt_mammoclip_csv.py` | Adapta o CSV da versão PNG 1520×912 (Mammo-CLIP, colunas `resized_*`) para o `prepare_vindr_mammo.py` |
| `check_dataset.py` | Diagnóstico de qualquer dataset YOLO + imagens com as caixas desenhadas |
| `train.py` | Treino e avaliação final em validação e teste |
| `evaluate.py` | Avalia um checkpoint em um split |
| `scripts/train.sbatch` | Modelo de job SLURM |
| `tests/make_synthetic.py` | Gera DICOMs sintéticos para testar tudo sem a base real |

## O que a literatura reporta

O número depende muito do protocolo. Os valores abaixo são mAP50.

| Protocolo | mAP50 | Fonte |
|---|---|---|
| Só massa, split oficial, 18 detectores (inclui YOLO11-M), sem recorte | mediana 0,63 (512×416) a 0,66 (1600×1280); melhor 0,71 | [arXiv 2611.04200](https://arxiv.org/abs/2611.04200) |
| Só massa, MANGA-YOLO | 0,69 | [PubMed 41308237](https://pubmed.ncbi.nlm.nih.gov/41308237/) |
| Só massa, YOLOv12-L, 640×640 | 0,44 sem pré-processamento; 0,59 com CLAHE + recorte | [J. Imaging 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12470960/) |
| Massa benigna × maligna, YOLOv5x, 80/20 | 0,60 | [Neural Comput. Appl. 2025](https://link.springer.com/article/10.1007/s00521-025-11153-1) |
| Massa + calcificação, YOLOv12-L | 0,22 (calcificação sozinha: 0,014) | [J. Imaging 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12470960/) |
| 4 classes, todas as 16 mil imagens de treino, AP50 agnóstico de classe | 0,28 a 0,34 | [repositório deniztemur00/VinDrMammo](https://github.com/deniztemur00/VinDrMammo) |
| YOLOv5n | 0,92 a 0,94 | [Cancers 2026](https://www.mdpi.com/2072-6694/18/1/70) (muito acima dos demais; protocolo não conferido) |

**Meta deste baseline:** só massa, split oficial, `imgsz=1280` → mAP50 de teste entre 0,55 e 0,70.
Com várias classes, um mAP médio de 0,1 a 0,3 é o esperado; não é bug.

## Passo a passo

```bash
git clone <seu-repo> && cd vindr-mammo-yolo
pip install -r requirements.txt          # em um ambiente que já tenha o PyTorch com CUDA

# 0) (opcional) teste completo sem a base real, ~10 min em CPU
python tests/make_synthetic.py --out /tmp/fake_vindr
python prepare_vindr_mammo.py --root /tmp/fake_vindr --out /tmp/fake_yolo --max-side 640
python check_dataset.py --data /tmp/fake_yolo/data.yaml --imgsz 320
python train.py --data /tmp/fake_yolo/data.yaml --model yolo26n.pt --imgsz 320 --batch 16 --epochs 25 --device cpu

# 1) converter a base real (ROOT contém finding_annotations.csv e images/<study_id>/<image_id>.dicom)
python prepare_vindr_mammo.py --root /dados/vindr-mammo/1.0.0 \
    --out /dados/vindr_mammo_yolo_mass --classes mass --workers 16

# 2) conferir (abra as imagens em <out>/check/)
python check_dataset.py --data /dados/vindr_mammo_yolo_mass/data.yaml --imgsz 1280

# 3) treinar e avaliar
python train.py --data /dados/vindr_mammo_yolo_mass/data.yaml \
    --model yolo26m.pt --imgsz 1280 --batch 8 --epochs 100 --name mass_y26m_1280
# ou: sbatch scripts/train.sbatch
```

O resultado final fica em `runs/vindr_mammo/<name>/final_metrics.json`.

## Diagnóstico do experimento que deu ~0

Rode o `check_dataset.py` no dataset que a Claudiany usou:

```bash
python check_dataset.py --data /caminho/do/dataset_dela/data.yaml --imgsz 640
```

Causas mais prováveis, em ordem:

1. **Caixas em coordenadas erradas**: recorte ou redimensionamento sem ajustar as caixas, ou normalização
   com largura e altura trocadas (o CSV traz `height` antes de `width`). O Ultralytics descarta rótulos fora de [0, 1].
2. **Imagens sem rótulo associado**: estrutura `images/<split>` × `labels/<split>` ou nomes diferentes.
   Todas viram "fundo" e o modelo aprende a não detectar nada.
3. **Conversão do DICOM**: MONOCHROME1 sem inversão, falta de janelamento, PNG de 16 bits.
4. **Resolução**: a 640 px sem recorte, a mama ocupa metade da imagem e as lesões pequenas somem.
5. **Classes demais**: as 10 categorias do VinDr-Mammo, várias com menos de 50 caixas, derrubam o mAP médio.
6. **Avaliação**: split de validação/teste sem imagens anotadas, ou poucas épocas de treino.

## Opções úteis

- `--classes mass | mass_calc | four | all`: conjunto de classes.
- `--neg-ratio-train 0.25`: imagens sem achado por imagem anotada no treino (`0` = nenhuma, `-1` = todas).
- `--neg-ratio-eval 0`: idem em val/teste. O padrão avalia só nas imagens anotadas, como a maioria dos artigos.
  Com `-1` o mAP cai, porque entram ~3.800 imagens normais no teste.
- `--no-crop`, `--no-voi`, `--max-side 2048`.
- `manifest.csv` guarda o recorte e a escala de cada imagem (para voltar às coordenadas originais ou injetar ruído depois).

## Se o mAP ficar abaixo da meta

- Suba a resolução: `--imgsz 1536` ou `1600` (reduza o `--batch`).
- Compare modelos: `yolo26s.pt`, `yolo26l.pt`, `yolo11m.pt`.
- Teste `--set mosaic=0.5` e `--set optimizer=AdamW lr0=0.001`.
- Rode 3 sementes (`--seed 0/1/2`): com ~220 imagens de teste, a variação entre execuções é de alguns pontos.

## Resultado de referência (17/12/2026, RTX 5090)

Versão PNG 1520×912 (Mammo-CLIP), só massa, split oficial, YOLO26m, `imgsz=1536`, `batch=8`, 100 épocas, semente 0:

| Split | Imagens | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Validação | 129 | 0,623 | 0,521 | 0,517 | 0,285 |
| Teste oficial | 217 | 0,693 | 0,489 | 0,532 | 0,289 |

```bash
python adapt_mammoclip_csv.py --csv <base>/finding_annotations.csv --out anotacoes_png.csv
python prepare_vindr_mammo.py --csv anotacoes_png.csv --images <base>/images_png \
    --out <saida> --classes mass --no-crop --max-side 1520
python train.py --data <saida>/data.yaml --model yolo26m.pt --imgsz 1536 --batch 8 --epochs 100 --name mass_png_y26m_1536_s0
```

### Variações (mesma base PNG, YOLO26m, semente 0, sem imagens negativas no treino)

| Teste | Classes | `imgsz` | mAP50 (teste) | mAP50-95 (teste) | mAP50 (validação) |
|---|---|---|---|---|---|
| Só imagens com massa | 1 | 1536 | 0,525 | 0,260 | 0,524 |
| Só imagens com massa | 1 | 256 | 0,582 | 0,298 | 0,632 |
| Todas as imagens anotadas | 10 | 256 | 0,152 | 0,074 | 0,170 |

Para reproduzir, acrescente `--neg-ratio-train 0` ao `prepare_vindr_mammo.py` (e `--classes all` no terceiro teste)
e mude `--imgsz` no `train.py`. Resultados de uma única semente.
