# EMFusion

**EMFusion: AI-Based Multimodal Diagnosis of Emaciation in Olive Flounder (*Paralichthys olivaceus*) Using Deep Learning and Morphological Features** 논문의 코드입니다.

넙치 측면 사진 한 장으로 여윔증 상태를 **정상(Normal)**, **여윔(Emaciated)**, **심한 여윔(Severely Emaciated)** 중 하나로 분류합니다.

```
사진 ─▶ Stage 1: YOLO v8 검출 ─▶ 크롭 ─▶ Stage 2: Mask R-CNN 분할 ─▶ 정제된 마스크 ─┬─▶ 이미지 인코더 ──────┐
                                                                              └─▶ 형태학적 특징 11개 ─▶ 비이미지 인코더 ─┴─▶ concat ─▶ FC ─▶ 3클래스
                                                                                                   Stage 3 (EMFusion)
```

이 저장소는 **Stage 3 분류기(EMFusion) 학습과 평가**, 그리고 **사진에서 결과까지의 전체 추론**을 제공합니다. Stage 1·2(YOLO v8, Mask R-CNN)는 학습된 가중치로 추론만 하며, 두 모델의 학습 코드는 포함하지 않습니다.

## 구성

| 경로 | 내용 | 논문 |
|---|---|---|
| [`emfusion/pipeline.py`](emfusion/pipeline.py) | Stage 1·2 추론: YOLO 크롭 → Mask R-CNN → 모폴로지 closing | 2.2.1–2.2.2절, 식 1–3 |
| [`emfusion/features.py`](emfusion/features.py) | 형태학적 특징 11개 | Table 2 |
| [`emfusion/models.py`](emfusion/models.py) | Small / Base / Large 분류기, 단일 모달리티 모드 | Fig. 5, 식 4 |
| [`emfusion/data.py`](emfusion/data.py) | Stage 3 데이터셋과 마스크 전처리 | 3.1절 |
| [`scripts/build_dataset.py`](scripts/build_dataset.py) | 사진 → 마스크 + 특징 CSV | 3.2절 |
| [`scripts/train_classifier.py`](scripts/train_classifier.py) | Stage 3 학습 | Table 5–6 |
| [`scripts/eval_classifier.py`](scripts/eval_classifier.py) | Precision / Recall / F1, 혼동행렬 | Table 5–6, Fig. 8 |
| [`scripts/predict.py`](scripts/predict.py) | 사진 → 분류 결과 (전체 파이프라인) | |
| [`scripts/convert_legacy_checkpoint.py`](scripts/convert_legacy_checkpoint.py) | 예전 형식으로 저장된 분류기 변환 | |

데이터와 가중치는 저장소에 포함되어 있지 않습니다(*data available on request*).

## 설치

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.8, torch 1.10.1 / torchvision 0.11.2에서 테스트했습니다(논문 실험은 PyTorch 1.12, CUDA 11.3). 더 최신 버전에서도 동작합니다.

모든 스크립트는 명령행 옵션을 받으며, 자주 쓰는 값은 환경 변수로 지정할 수 있습니다.

| 환경 변수 | 용도 |
|---|---|
| `EMFUSION_DATA_ROOT` | Stage 3 데이터 폴더 (기본 `./data`) |
| `EMFUSION_DEVICE` | torch 디바이스 (기본 `cuda:0`, 없으면 CPU) |
| `EMFUSION_YOLO_WEIGHTS`, `EMFUSION_MASKRCNN_WEIGHTS`, `EMFUSION_CLASSIFIER_WEIGHTS` | `build_dataset.py` / `predict.py`에서 쓸 가중치 |

## 데이터

넙치 157마리의 측면 사진 314장(마리당 2장)을 물고기 단위로 80:20 분할했습니다.

| 클래스 | 라벨 | 기준 | Train | Test |
|---|---|---|---|---|
| Normal | 0 | rCF ≥ 90%, *E. leei* 미검출 | 64 | 16 |
| Emaciated | 1 | 80% ≤ rCF < 90%, *E. leei* 검출 | 104 | 26 |
| Severely Emaciated | 2 | rCF < 80% | 83 | 21 |

Stage 3는 다음 구조를 사용합니다.

```
data/
├── train.csv, test.csv   # name, target, width, height, pixel, wdh, hdw,
│                         # slope1, slope2, curvation, slope3, slope4, curvation2
└── masks/<name>          # 정제된 이진 마스크 PNG (0/255, 900x1200)
```

CSV 열 이름과 논문 Table 2의 대응은 다음과 같습니다.

| 열 | 특징 | 열 | 특징 |
|---|---|---|---|
| `width` | Length | `slope1`~`slope4` | Slope1~4 |
| `height` | Height | `hdw` | Height to length ratio |
| `pixel` | Total area | `wdh` | Length to height ratio |
| `curvation` | Curvature1 | `curvation2` | Curvature2 |

## 사용법

### 1. 마스크와 특징 만들기

라벨 CSV(`name`, `target` 열 필수, `rCF` 같은 다른 열은 그대로 옮겨짐)와 원본 사진 폴더를 주면 위 구조로 만들어 줍니다.

```bash
for s in train test; do
  python scripts/build_dataset.py --labels labels/$s.csv --images raw_images \
      --yolo weights/yolo_fish.pt --maskrcnn weights/maskrcnn_fish.pth --out data
done
```

`--no-detector`를 주면 Stage 1을 건너뜁니다(Fig. 9의 검출 없이 분할한 경우).

### 2. 학습

```bash
# EMFusion Small, 특징 11개 (Table 5 최고 성능 설정)
python scripts/train_classifier.py --data-root data --out runs/small_11

# Table 5: 특징 수 × 모델 크기
for n in 5 8 11; do for s in small base large; do
  python scripts/train_classifier.py --features $n --size $s --out runs/${s}_$n
done; done

# Table 6: 단일 모달리티
python scripts/train_classifier.py --modality image --out runs/image_only          # 마스크 이미지만
python scripts/train_classifier.py --modality meta --size base --out runs/meta_base # 형태학적 특징만
```

기본값은 논문 3.4절 설정입니다: Adam(β₁ 0.9), lr 5e-4, batch 4, 150 epoch, cross-entropy.

- **Best epoch 선택:** `train.csv`의 10%를 떼어 만든 validation에서 macro F1이 가장 높은 epoch를 저장합니다(`--selection`, `--val-frac`).
- **교차검증:** `--kfold 5 --group-col fish_id`로 `total.csv`에 대해 물고기 단위 grouped k-fold를 실행합니다. 같은 물고기의 사진 2장이 train과 validation에 나뉘어 들어가지 않도록 물고기 ID 열을 지정하세요.

결과는 `--out` 폴더에 `best.pth`, `history.csv`, `test_metrics.json`으로 저장됩니다.

### 3. 평가

```bash
python scripts/eval_classifier.py --ckpt runs/small_11/best.pth --data-root data
```

macro Precision / Recall / F1과 혼동행렬을 출력하고, 혼동행렬 이미지(`confusion_matrix.png`)를 저장합니다.

### 4. 추론

```bash
python scripts/predict.py fish.jpg --yolo weights/yolo_fish.pt \
    --maskrcnn weights/maskrcnn_fish.pth --classifier weights/emfusion_small_11.pth
```

사진마다 예측 클래스, 클래스별 확률, 검출 박스, 특징 값을 JSON 한 줄로 출력합니다.

## 논문 모델 재현

논문 결과를 낸 분류기는 세 개의 모듈 파일로 저장되어 있습니다. 하나의 체크포인트로 변환한 뒤 평가하면 됩니다.

```bash
python scripts/convert_legacy_checkpoint.py --img cls_11feat_split_v1_img.pth \
    --table cls_11feat_split_v1_table.pth --fusion cls_11feat_split_v1_fusion.pth \
    --out weights/emfusion_small_11.pth
python scripts/eval_classifier.py --ckpt weights/emfusion_small_11.pth --data-root data
```
