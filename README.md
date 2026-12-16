# Panorama Term Project

스마트폰으로 찍은 영상에서 프레임을 뽑아 한 장의 파노라마로 잇는 프로젝트. 검출부터 블렌딩까지 모든 단계를 NumPy 로 직접 구현했다.
라이브러리는 이미지 입출력과 색 변환(`cv2`), 선형대수(`numpy.linalg`), 그림(`matplotlib`)과 표(`pandas`)에만 쓴다.

## 실행 방법

### 1. 설치

```bash
pip install -r requirements.txt
```

### 2. 데이터 준비

프레임과 체크포인트가 이미 있으면 건너뛴다. 영상과 아래 폴더는 모두 `panorama.py` 와 같은 폴더에 둔다.

```bash
python extract_frames.py set1.mp4                            # set1_frames/
python extract_frames.py set2.mp4 --set 2                    # set2_frames/
python extract_frames.py set1.mp4 --every 1 -o set1_every1   # 모든 프레임 (E7, E8, 최종 파노라마용)
python mark_checkpoints.py --set 1 --pair 0-1                # 체크포인트 찍기 (--set 1, 2 의 0-1, 1-2 쌍마다)
```

### 3. 파노라마 만들기

```bash
python run.py --set 1 --final      # 최종 파노라마 → results/panorama_set1_final.jpg
python run.py --set 1              # 기본 설정 → results/panorama_set1.jpg
python run.py --set 2 --final      # Set 2 → results/panorama_set2_final.jpg
```

`--detector harris` 또는 `--detector sift` 로 검출기를 바꿀 수 있다. 쌍별 매칭 수, inlier 수, H 는 같은 이름의 `.json` 에 저장된다.

### 4. 실험 재현

```bash
python run.py --exp E1a            # 실험 하나
python run.py --exp all            # E1a ~ E9 + 최종 파노라마 비교
```

결과는 `results/<실험>/` 에 `stats.json`(설정과 통계), `table.csv`, `fig*.png` 로 저장된다. `run.py --exp` 는 `panorama.ipynb` 의 해당 실험 셀을 실행하므로 노트북 파일이 있어야 한다.

| `--exp` | 비교 내용 |
|---|---|
| `E1a` | Harris 와 SIFT 검출기 |
| `E1b` | SIFT descriptor 개선 |
| `E2` | ratio test 임계값 |
| `E3` | RANSAC 4점 모델과 inlier 전체로 다시 푼 모델, 좌표 정규화 유무 |
| `E4` | RANSAC 반복 수와 τ |
| `E5` | forward / inverse warping, nearest / bilinear 보간 |
| `E6` | 블렌딩 밴드 폭 |
| `E7` | 프레임 간격 |
| `E8` | 기준 프레임 (첫 번째 / 가운데) |
| `E9` | 시차가 있는 Set 2 |
| `panorama` | 기본 설정과 최종 설정의 파노라마 |

## 파일

| 파일 | 내용 |
|---|---|
| `panorama.py` | 파이프라인 단계별 함수, 기본 설정 `CONFIG`, 최종 설정 `FINAL` |
| `run.py` | 명령줄 실행 |
| `panorama.ipynb` | 단계별 그림과 실험 셀 |
| `extract_frames.py` | 영상에서 프레임 추출 (과제 제공) |
| `test_pairs.py` | 축소·회전 사본 생성과 매칭 채점 (과제 제공, E1a·E1b) |
| `mark_checkpoints.py` | 두 프레임의 같은 지점을 클릭해 `checkpoints/set<N>.json` 으로 저장 |

## 파이프라인

인접한 프레임 쌍마다 1-4단계로 호모그래피를 구하고, 5-7단계에서 모든 프레임을 한 캔버스에 합친다.

| 단계 | 함수 | 동작 |
|---|---|---|
| 1. Detection | `detect_harris` | Sobel 미분 → 가우시안 가중합으로 M 계산 → R = det(M) − α·trace(M)² → 임계값 → 3×3 NMS |
| | `build_scale_space`, `detect_sift` | octave 마다 가우시안 5장과 DoG 4장을 만들고, \|DoG\| 가 26개 이웃보다 크고 임계값을 넘는 점을 선택 |
| 2. Description | `describe` | 36-bin 히스토그램으로 주방향 결정 → 16×16 윈도우를 주방향으로 회전 → 4×4 칸마다 8-bin 히스토그램 → 128차원 단위 벡터 |
| 3. Matching | `match` | 가장 가까운 descriptor 와 두 번째의 거리 비가 임계값보다 작을 때만 매칭 |
| 4. Homography | `dlt`, `ransac` | 매칭 4개를 뽑아 Ah = 0 을 풀고, 오차가 τ 미만인 inlier 가 가장 많은 H 를 선택 |
| 5. Chaining | `chain`, `make_canvas` | 쌍별 H 를 곱해 모든 프레임을 기준 프레임으로 보내고, 전체가 들어갈 캔버스 크기를 계산 |
| 6. Warping | `warp_inverse`, `warp_forward` | inverse: 캔버스 픽셀마다 H⁻¹ 로 원본 위치를 찾아 보간. forward: 원본 픽셀을 H 로 보내 주변 네 픽셀에 나눔 (비교용) |
| 7. Blending | `alpha_map`, `blend` | 겹치는 영역을 α·I₁ + (1 − α)·I₂ 로 합침 |

`estimate_pairs` 가 1-4단계를, `stitch` 가 6-7단계와 캔버스 계산을 묶어 실행한다.

## 설정

실험은 `CONFIG` 를 기준으로 비교할 값만 바꾸고, 최종 파노라마는 `FINAL` 을 쓴다.

| 항목 | 기본 (`CONFIG`) | 최종 (`FINAL`) |
|---|---|---|
| 검출기 | SIFT | Harris |
| descriptor 개선 | 없음 | `soft_bin`, `orient_interp` |
| ratio test | 0.75 | 0.75 |
| RANSAC | 2000회, τ = 3 px, seed 0 | 같음 |
| inlier 전체로 H 다시 풀기 | 안 함 | 함 |
| 기준 프레임 | 가운데 | 가운데 |
| 와핑 | inverse + bilinear | 같음 |
| 블렌딩 | 겹치는 영역 α = 0.5 | 가운데 50 px 밴드에서 α 가 1 → 0 |
| Set 1 입력 프레임 | `set1_frames/` 3장 | `set1_every1/` 에서 30 프레임 간격 13장 |
