"""
panorama.py — 강의(3~7강) 범위 안에서 NumPy 로 직접 구현한 파노라마 파이프라인.

단계마다 함수 하나:
    1. Detection    detect_harris, detect_sift
    2. Description  describe            (SIFT descriptor, 6강 p.86~91)
    3. Matching     match               (최근접 이웃 + Lowe's ratio test, 6강 p.94~95)
    4. Homography   dlt, ransac         (Ah = 0, RANSAC, 7강 p.38~59)
    5. Chaining     chain               (변환 합성 = 행렬 곱, 7강 p.19)
    6. Warping      warp_inverse, warp_forward   (7강 p.30~35, 보간 3강)
    7. Blending     alpha_map, blend    (I = αI1 + (1-α)I2, 7강 p.36)

라이브러리는 이미지 입출력(cv2.imread / imwrite), 색 변환(cv2.cvtColor), 선형대수(numpy.linalg)에만 쓴다.
필터링, 미분, 보간, 다운샘플링, 매칭, DLT, RANSAC, 와핑, 블렌딩은 모두 아래에서 직접 구현한다.

하이퍼파라미터는 CONFIG 에 모으고, 각 값마다 근거를 적었다.
    [강의]   강의 슬라이드에 나온 값
    [기본값] 강의에 값이 없어서 널리 쓰이는 기본값을 쓴 것 (출처 표기)
"""
import glob
import json
import os

import cv2
import numpy as np

CONFIG = {
    # ── 공통: 가우시안 필터 (4강) ──
    "gauss_radius": 3.0,     # [기본값] 커널 반지름 = ceil(3σ). 4강 p.49 는 σ=1 에서 5x5 예시만 보여 줌
    # ── Harris (6강 p.53~59) ──
    "harris_alpha": 0.05,    # [강의] 6강 p.52: "Empirically, 0.04-0.06" 의 가운데 값
    "harris_sigma_w": 1.0,   # [기본값] 6강 p.55 가우시안 가중 윈도우 w 의 σ (scikit-image corner_harris 기본 σ=1)
    "harris_thresh": 0.01,   # [기본값] R > 0.01·max(R) (OpenCV Harris 튜토리얼의 기본 비율)
    # ── SIFT 검출 (6강 p.72~78) ──
    "sift_sigma0": 1.6,      # [기본값] 첫 가우시안의 σ (Lowe 2004, OpenCV SIFT 기본값)
    "sift_k": 2 ** 0.5,      # [강의] 6강 p.72: k = √2
    "sift_n": 4,             # [강의] 6강 p.72: σ 를 k 배씩 n = 4 번 → octave 당 가우시안 5장, DoG 4장 (p.77 그림)
    "sift_downsample": 5,    # [강의] 6강 p.77: 원본을 2배씩 5번 다운샘플 → octave 최대 6개
    "sift_contrast": 0.04 / 3,  # [기본값] |DoG| contrast threshold, 밝기 0~1 기준. OpenCV SIFT 기본 contrastThreshold 0.04 를
                                #          octave 당 스케일 수 3 으로 나눈 실제 적용값. Lowe (2004) 의 0.03 은 이 데이터에서
                                #          키포인트가 프레임당 약 500 개뿐이라 Set 1 의 0-1 쌍이 잘못 정합됨 (docs/log.md 2026-12-13)
    # ── SIFT descriptor (6강 p.86~91) ──
    "desc_win": 16,          # [강의] 16 x 16 윈도우
    "desc_ori_bins": 36,     # [강의] 10° 간격 → 36 bin
    "desc_cells": 4,         # [강의] 4 x 4 sub-region
    "desc_bins": 8,          # [강의] 45° 간격 → 8 bin, 4·4·8 = 128 차원
    # ── 매칭 (6강 p.95) ──
    "ratio": 0.75,           # [기본값] ratio test 임계값. 강의는 "pre-defined threshold" 로만 언급 (OpenCV 매칭 튜토리얼 0.75)
    # ── RANSAC (7강 p.52~59) ──
    "ransac_iters": 2000,    # [기본값] 반복 수 (OpenCV findHomography 기본 maxIters = 2000)
    "ransac_tau": 3.0,       # [기본값] inlier 거리 임계값 px (OpenCV findHomography 기본 ransacReprojThreshold = 3)
    "seed": 0,               # 재현성을 위한 난수 seed
    "detector": "sift",      # 파이프라인 검출기 'sift' / 'harris' (E1a 에서 비교)
    # ── 강의 밖: 과제가 비교를 요구한 항목. 기본값은 모두 꺼짐 (= 강의 그대로) ──
    "refit": False,          # [강의 밖, 과제 2.2 힌트] RANSAC 의 inlier 전체로 DLT 를 다시 풂 (E3)
    "normalize": False,      # [강의 밖, Hartley 1997] DLT 전에 좌표 정규화 (E3)
    "sift_improvements": [], # [강의 밖, Lowe 2004 · OpenCV] E1b 의 SIFT 개선. 빈 리스트 = 강의 그대로
    # ── 체이닝·와핑·블렌딩 (7강) ──
    "ref": "middle",         # 기준 프레임. 강의는 두 장만 다룸 → 가운데 프레임 (E8 에서 비교)
    "warp": "inverse",       # [강의] 7강 p.34: inverse warping
    "interp": "bilinear",    # [강의] 7강 p.35 + 3강: bilinear 보간
    "blend": "const",        # [강의] 7강 p.36 그림: 겹치는 영역에 α = 0.5 (E6 에서 밴드 폭 비교)
}


def cfg(**over):
    """CONFIG 사본에 일부 값만 바꾼 설정."""
    c = dict(CONFIG)
    c.update(over)
    return c


# ════════════════════════════════════════════════════════════════════════
# 0. 기본 연산 — 필터링(4강), 미분(5강), 보간·다운샘플링(3강)
# ════════════════════════════════════════════════════════════════════════

def filter1d(img, kernel, axis):
    """1차원 커널의 cross-correlation (4강). 바깥 테두리는 duplication padding (3강 p.42)."""
    r = len(kernel) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    p = np.pad(img.astype(np.float32), pad, mode="edge")
    n = img.shape[axis]
    out = np.zeros(img.shape, np.float32)
    for i, w in enumerate(kernel):
        sl = [slice(None)] * img.ndim
        sl[axis] = slice(i, i + n)
        out += np.float32(w) * p[tuple(sl)]
    return out


def gaussian_kernel(sigma, c=None):
    c = c or CONFIG
    r = int(np.ceil(c["gauss_radius"] * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(img, sigma, c=None):
    """가우시안 필터는 x, y 두 개의 1차원 커널로 분해된다 (4강 p.54)."""
    k = gaussian_kernel(sigma, c)
    return filter1d(filter1d(img, k, 1), k, 0)


def sobel(img):
    """Sobel = 가우시안 같은 스무딩 [1,2,1] 과 차분 커널 [-1,0,1] (h=2) 의 결합 (5강 p.25~38).
    반환: (gx, gy). gx 는 x 가 커지는 방향의 변화, gy 는 y(아래) 가 커지는 방향의 변화."""
    s = np.array([1, 2, 1], np.float32)
    d = np.array([-1, 0, 1], np.float32)
    gx = filter1d(filter1d(img, d, 1), s, 0)
    gy = filter1d(filter1d(img, d, 0), s, 1)
    return gx, gy


def downsample2(img):
    """1/2 다운샘플: 2x2 격자의 평균 (3강 p.46~52). 새 좌표 x' 는 원본 2x' + 0.5 에 해당."""
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    a = img[:h, :w].astype(np.float32)
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def bilinear(img, x, y):
    """bilinear 보간: 가장 가까운 네 점으로 값을 구함 (3강 p.30~35). 반환: 값, 원본 안에 있는지."""
    h, w = img.shape[:2]
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    xc, yc = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    x0 = np.minimum(np.floor(xc).astype(np.int64), w - 2)
    y0 = np.minimum(np.floor(yc).astype(np.int64), h - 2)
    a, b = (xc - x0).astype(np.float32), (yc - y0).astype(np.float32)
    if img.ndim == 3:
        a, b = a[..., None], b[..., None]
    v = ((1 - a) * (1 - b) * img[y0, x0] + a * (1 - b) * img[y0, x0 + 1]
         + (1 - a) * b * img[y0 + 1, x0] + a * b * img[y0 + 1, x0 + 1])
    return v, valid


def nearest(img, x, y):
    """nearest-neighbor 보간: 가장 가까운 정수 좌표의 값 (3강 p.24)."""
    h, w = img.shape[:2]
    xi, yi = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    return img[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)].astype(np.float32), valid


def neighbor_max_2d(a):
    """3x3 이웃 8개 중 최댓값 (non-maximum suppression 용)."""
    p = np.pad(a, 1, mode="constant", constant_values=-np.inf)
    h, w = a.shape
    m = np.full(a.shape, -np.inf, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                m = np.maximum(m, p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w])
    return m


def neighbor_max_3d(stack, s):
    """스케일 s 의 각 픽셀에 대해, 위·아래 스케일까지 3x3x3 큐브의 나머지 26개 중 최댓값 (6강 p.78)."""
    _, h, w = stack.shape
    p = np.pad(stack[s - 1:s + 2], ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    m = np.full((h, w), -np.inf, np.float32)
    for ds in range(3):
        for dy in range(3):
            for dx in range(3):
                if (ds, dy, dx) != (1, 1, 1):
                    m = np.maximum(m, p[ds, dy:dy + h, dx:dx + w])
    return m


# ════════════════════════════════════════════════════════════════════════
# 1. Detection — Harris (6강 p.53~59), SIFT 키포인트 (6강 p.72~78)
# ════════════════════════════════════════════════════════════════════════

def detect_harris(gray, c=None):
    """Harris 5단계. 반환: 키포인트 (N, 2) = (x, y)."""
    c = c or CONFIG
    gx, gy = sobel(gray)                                      # 1. 픽셀마다 Ix, Iy (6강 p.54: Sobel)
    sw = c["harris_sigma_w"]
    sxx = gaussian_blur(gx * gx, sw, c)                       # 2. 가우시안 가중 w 로 M 의 원소 합 (p.55)
    syy = gaussian_blur(gy * gy, sw, c)
    sxy = gaussian_blur(gx * gy, sw, c)
    R = sxx * syy - sxy ** 2 - c["harris_alpha"] * (sxx + syy) ** 2   # 3. R = det(M) - α trace(M)^2 (p.51)
    keep = R > c["harris_thresh"] * R.max()                   # 4. thresholding R
    keep &= R > neighbor_max_2d(R)                            # 5. non-maximum suppression (3x3 극대만)
    ys, xs = np.nonzero(keep)
    return np.c_[xs, ys].astype(np.float32)


def build_scale_space(gray, c=None):
    """octave 마다 σ0·k^i (i = 0..n) 가우시안 n+1 장과 인접한 두 장의 차 DoG n 장 (6강 p.72, 76~77).
    다음 octave 는 원본을 2x2 격자 평균으로 1/2 로 줄여서 같은 과정을 반복."""
    c = c or CONFIG
    min_side = 2 * (c["desc_win"] // 2 * np.sqrt(2) + 2)      # 돌린 16x16 윈도우가 들어갈 크기 이상일 때만
    gauss, dog = [], []
    base = gray.astype(np.float32)
    for _ in range(c["sift_downsample"] + 1):
        if min(base.shape) < min_side:
            break
        g = [gaussian_blur(base, c["sift_sigma0"] * c["sift_k"] ** i, c) for i in range(c["sift_n"] + 1)]
        gauss.append(g)
        dog.append(np.stack([g[i + 1] - g[i] for i in range(c["sift_n"])]))
        base = downsample2(base)
    return gauss, dog


def octave_to_image(xy, o):
    """octave o 의 좌표를 원본 좌표로: 2x2 평균의 좌표 관계 x = 2x' + 0.5 를 o 번 적용."""
    return 2.0 ** o * (xy + 0.5) - 0.5


def detect_sift(gray, c=None):
    """DoG 의 |응답| 이 26 이웃보다 크고 contrast threshold 를 넘는 점 (6강 p.78).
    반환: 키포인트 배열 (N, 4) = (octave, DoG index s, x, y) — x, y 는 그 octave 의 좌표 — 와 가우시안 피라미드."""
    c = c or CONFIG
    gauss, dog = build_scale_space(gray, c)
    kps = []
    for o, D in enumerate(dog):
        A = np.abs(D)                                          # response magnitude
        for s in range(1, len(D) - 1):                         # 위·아래 스케일이 모두 있는 DoG
            keep = (A[s] > c["sift_contrast"]) & (A[s] > neighbor_max_3d(A, s))
            ys, xs = np.nonzero(keep)
            kps.append(np.c_[np.full(len(xs), o), np.full(len(xs), s), xs, ys])
    kps = np.concatenate(kps).astype(np.float32) if kps else np.zeros((0, 4), np.float32)
    return kps, gauss


# ════════════════════════════════════════════════════════════════════════
# 2. Description — SIFT descriptor 5단계 (6강 p.86~91)
# ════════════════════════════════════════════════════════════════════════

def describe(L, xy, c=None):
    """L: 키포인트가 검출된 스케일의 가우시안 이미지, xy: L 좌표의 키포인트 (N, 2).
    반환: descriptor (M, 128), 남은 키포인트 표시 keep (N,), 주방향 θ (M,) [도].
    윈도우가 이미지 밖으로 나가는 키포인트는 버린다."""
    c = c or CONFIG
    W, nb, nc, nbin = c["desc_win"], c["desc_ori_bins"], c["desc_cells"], c["desc_bins"]
    gx, gy = sobel(L)                                         # 그래디언트 (5강 Sobel)
    h, w = L.shape
    r = W / 2 * np.sqrt(2) + 1                                # 돌린 윈도우가 들어갈 여유
    keep = (xy[:, 0] >= r) & (xy[:, 0] <= w - 1 - r) & (xy[:, 1] >= r) & (xy[:, 1] <= h - 1 - r)
    x, y = xy[keep, 0][:, None, None], xy[keep, 1][:, None, None]
    n = len(x)
    if n == 0:
        return np.zeros((0, nc * nc * nbin), np.float32), keep, np.zeros(0)
    off = np.arange(W) - (W - 1) / 2                           # 키포인트를 중심으로 한 16 개 오프셋
    U, V = np.meshgrid(off, off)                               # U: 가로, V: 세로
    rows = np.repeat(np.arange(n), W * W)

    # 1~2. 16x16 윈도우의 그래디언트 방향 → 10° 간격 magnitude 히스토그램 → peak
    sx, _ = bilinear(gx, x + U, y + V)
    sy, _ = bilinear(gy, x + U, y + V)
    ang = np.degrees(np.arctan2(sy, sx)) % 360
    hist = np.zeros((n, nb))
    np.add.at(hist, (rows, (ang // (360 / nb)).astype(int).ravel() % nb), np.hypot(sx, sy).ravel())
    theta = (hist.argmax(1) + 0.5) * (360 / nb)                # peak bin 의 가운데 각도

    # 3. peak 방향으로 윈도우를 돌려 샘플링하고, 각 그래디언트 방향에서 peak 를 뺌
    ct, st = np.cos(np.radians(theta))[:, None, None], np.sin(np.radians(theta))[:, None, None]
    X, Y = x + U * ct - V * st, y + U * st + V * ct
    sx, _ = bilinear(gx, X, Y)
    sy, _ = bilinear(gy, X, Y)
    rel = (np.degrees(np.arctan2(sy, sx)) - theta[:, None, None]) % 360
    mag = np.hypot(sx, sy).ravel()

    # 4. 4x4 sub-region 마다 45° 간격 8-bin magnitude 히스토그램
    cell_size = W // nc
    cell = (np.arange(W)[:, None] // cell_size) * nc + (np.arange(W)[None, :] // cell_size)  # (행, 열) → 칸 번호
    b = (rel // (360 / nbin)).astype(int) % nbin
    desc = np.zeros((n, nc * nc * nbin))
    np.add.at(desc, (rows, (cell[None] * nbin + b).ravel()), mag)

    # 5. 128 차원으로 이어 붙여 단위 길이로 정규화 (6강 p.91)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-12
    return desc.astype(np.float32), keep, theta


def sift_features(gray, c=None):
    """SIFT 검출 + 기술. 반환: xy (원본 좌표, N x 2), desc (N x 128), info (N x 3 = octave, s, θ)."""
    c = c or CONFIG
    kps, gauss = detect_sift(gray, c)
    xy_all, d_all, info = [], [], []
    for o, s in sorted({(int(a), int(b)) for a, b in kps[:, :2]}):
        sel = (kps[:, 0] == o) & (kps[:, 1] == s)
        d, keep, th = describe(gauss[o][s], kps[sel, 2:4], c)   # 검출된 스케일의 가우시안에서 기술
        xy_all.append(octave_to_image(kps[sel, 2:4][keep], o))
        d_all.append(d)
        info.append(np.c_[np.full(keep.sum(), o), np.full(keep.sum(), s), th])
    if not xy_all:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32), np.zeros((0, 3))
    return np.concatenate(xy_all), np.concatenate(d_all), np.concatenate(info)


def harris_features(gray, c=None):
    """Harris 검출 (고정 스케일) + 같은 SIFT descriptor. descriptor 는 σ0 로 스무딩한 이미지에서 계산.
    c["sift_improvements"] 에 descriptor 쪽 개선(DESC_IMPROVEMENTS)이 있으면 describe_ext 로 계산.
    scale_window 는 SIFT 의 키포인트 스케일이 필요해 Harris 에는 적용되지 않음."""
    c = c or CONFIG
    xy = detect_harris(gray, c)
    L = gaussian_blur(gray, c["sift_sigma0"], c)
    opts = [o for o in c["sift_improvements"] if o in DESC_IMPROVEMENTS]   # [강의 밖] E1b 개선 중 descriptor 쪽만
    if opts:
        d, keep, th = describe_ext(L, xy, None, opts, c)
    else:
        d, keep, th = describe(L, xy, c)
    return xy[keep], d, np.c_[np.zeros(keep.sum()), np.zeros(keep.sum()), th]


# ════════════════════════════════════════════════════════════════════════
# 3. Matching — 최근접 이웃 + Lowe's ratio test (6강 p.94~95)
# ════════════════════════════════════════════════════════════════════════

def match(desc_a, desc_b, ratio=None, chunk=2048):
    """desc_a 의 각 descriptor 에 대해 desc_b 에서 가장 가까운 것 f'* 와 두 번째 f'** 을 찾고,
    φ = ||f - f'*|| / ||f - f'**|| < ratio 일 때만 매칭으로 인정. ratio=False 이면 ratio test 없이 최근접 이웃.
    반환: 매칭 (K, 2) = (desc_a 인덱스, desc_b 인덱스), φ (K,)."""
    ratio = CONFIG["ratio"] if ratio is None else ratio
    if len(desc_a) == 0 or len(desc_b) < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    a, b = desc_a.astype(np.float32), desc_b.astype(np.float32)
    bb = (b * b).sum(1)
    pairs, phis = [], []
    for i0 in range(0, len(a), chunk):
        ai = a[i0:i0 + chunk]
        d = np.sqrt(np.maximum((ai * ai).sum(1)[:, None] + bb[None] - 2 * ai @ b.T, 0))   # L2 거리 전부
        two = np.argpartition(d, 1, axis=1)[:, :2]
        r = np.arange(len(ai))
        d2 = d[r[:, None], two]
        order = np.argsort(d2, 1)
        j1 = two[r, order[:, 0]]
        phi = d2[r, order[:, 0]] / (d2[r, order[:, 1]] + 1e-12)
        keep = np.ones(len(ai), bool) if ratio is False else phi < ratio
        pairs.append(np.c_[r[keep] + i0, j1[keep]])
        phis.append(phi[keep])
    return np.concatenate(pairs).astype(int), np.concatenate(phis)


# ════════════════════════════════════════════════════════════════════════
# 4. Homography — DLT (7강 p.38~41), RANSAC (7강 p.44~59)
# ════════════════════════════════════════════════════════════════════════

def apply_h(H, pts):
    """동차 좌표로 H 를 적용하고 w 로 나눠 평면 좌표로 (7강 p.21~22)."""
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def build_A(p1, p2):
    """매칭 (x, y) ↔ (x', y') 하나에서 A 의 두 행 (7강 p.41). 반환: (2n, 9).
    키포인트 좌표가 float32 여도 float64 로 계산 (float32 면 정규화 안 한 AᵀA 의 고유벡터가 부정확해짐, E3)."""
    p1, p2 = np.asarray(p1, np.float64), np.asarray(p2, np.float64)
    x, y, u, v = p1[..., 0], p1[..., 1], p2[..., 0], p2[..., 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    r1 = np.stack([x, y, o, z, z, z, -u * x, -u * y, -u], -1)
    r2 = np.stack([z, z, z, x, y, o, -v * x, -v * y, -v], -1)
    return np.stack([r1, r2], -2).reshape(*x.shape[:-1], 2 * x.shape[-1], 9)


def normalize_points(pts):
    """[강의 밖, Hartley 1997 "In Defense of the Eight-Point Algorithm"] 점들의 중심을 원점으로, 원점까지의
    평균 거리를 √2 로 만드는 3x3 변환 T. 픽셀 좌표(수백~수천)를 그대로 쓰면 A 의 열마다 크기가 크게 달라짐 (E3)."""
    pts = np.asarray(pts, float)
    ctr = pts.mean(-2, keepdims=True)
    s = np.sqrt(2) / (np.linalg.norm(pts - ctr, axis=-1).mean(-1) + 1e-12)
    T = np.zeros(pts.shape[:-2] + (3, 3))
    T[..., 0, 0] = T[..., 1, 1] = s
    T[..., 0, 2], T[..., 1, 2] = -s * ctr[..., 0, 0], -s * ctr[..., 0, 1]
    T[..., 2, 2] = 1
    return T


def dlt(p1, p2, normalize=False):
    """Ah = 0 의 해: AᵀA 의 가장 작은 고윳값에 대응하는 고유벡터 (7강 p.41). p1 → p2 로 보내는 H.
    normalize=True 이면 [강의 밖] 정규화한 좌표로 풀고 H = T2⁻¹ H̃ T1 로 되돌림."""
    if normalize:
        T1, T2 = normalize_points(p1), normalize_points(p2)
        p1, p2 = apply_h(T1, p1), apply_h(T2, p2)
    A = build_A(p1, p2)
    _, vecs = np.linalg.eigh(A.T @ A)        # 고윳값 오름차순
    H = vecs[:, 0].reshape(3, 3)
    if normalize:
        H = np.linalg.inv(T2) @ H @ T1
    return H / H[2, 2]


def ransac(p1, p2, c=None, rng=None):
    """RANSAC (7강 p.52~59): 1. 매칭 4개를 무작위로 뽑음 → 2. DLT 로 H → 3. 모든 매칭에 H 를 적용해
    옮긴 점과 짝 사이의 거리가 τ 보다 작은 inlier 수를 셈. 반복 후 inlier 가 가장 많은 H 를 고름.
    c["normalize"]: [강의 밖] 4점 DLT 를 정규화 좌표로 풂. c["refit"]: [강의 밖] 고른 H 의 inlier 전체로 DLT 를 다시 풂.
    반환: H, inlier 표시 (N,) (4점 모델 기준), 정보 dict."""
    c = c or CONFIG
    rng = np.random.default_rng(c["seed"]) if rng is None else rng
    n = len(p1)
    if n < 4:
        return None, np.zeros(n, bool), {"n_inliers": 0}
    it = c["ransac_iters"]
    idx = np.stack([rng.choice(n, 4, replace=False) for _ in range(it)])      # (it, 4)
    s1, s2 = p1[idx], p2[idx]                                                # (it, 4, 2)
    if c["normalize"]:                                                       # [강의 밖] 샘플마다 정규화
        T1, T2 = normalize_points(s1), normalize_points(s2)
        s1 = np.einsum("kij,knj->kni", T1, np.concatenate([s1, np.ones((it, 4, 1))], 2))[..., :2]
        s2 = np.einsum("kij,knj->kni", T2, np.concatenate([s2, np.ones((it, 4, 1))], 2))[..., :2]
    A = build_A(s1, s2)                                                      # (it, 8, 9)
    _, vecs = np.linalg.eigh(np.swapaxes(A, 1, 2) @ A)                       # 반복마다 AᵀA 의 고유벡터
    Hs = vecs[:, :, 0].reshape(it, 3, 3)
    if c["normalize"]:
        with np.errstate(all="ignore"):
            Hs = np.linalg.inv(T2) @ Hs @ T1
    P1 = np.c_[p1, np.ones(n)]
    cnt = np.zeros(it, int)
    with np.errstate(all="ignore"):
        Hs = Hs / Hs[:, 2:3, 2:3]
        finite = np.all(np.isfinite(Hs.reshape(it, 9)), 1)                      # 한 직선 위의 4점 등 퇴화한 샘플은 제외
        for k0 in range(0, it, 200):                                            # 메모리를 아끼려고 200 개씩 평가
            q = np.einsum("kij,nj->kni", Hs[k0:k0 + 200], P1)                   # 모든 H 로 모든 점을 옮김
            d = np.linalg.norm(q[..., :2] / q[..., 2:3] - p2[None], axis=2)
            cnt[k0:k0 + 200] = (np.nan_to_num(d, nan=np.inf) < c["ransac_tau"]).sum(1)
    cnt[~finite] = -1
    best = int(cnt.argmax())                                                    # inlier 가 가장 많은 H (같으면 먼저 나온 것)
    H = Hs[best]
    d = np.linalg.norm(apply_h(H, p1) - p2, axis=1)
    inl = d < c["ransac_tau"]
    if c["refit"] and inl.sum() >= 4:
        H = dlt(p1[inl], p2[inl], c["normalize"])                            # [강의 밖] inlier 전체로 다시 풂
    return H, inl, {"n_inliers": int(inl.sum()), "sample": idx[best]}


# ════════════════════════════════════════════════════════════════════════
# 5. Chaining — 기준 프레임으로 이어 붙이기 (7강 p.17~19: 동차 좌표, 행렬 곱으로 변환 합성)
# ════════════════════════════════════════════════════════════════════════

def chain(H_pairs, ref):
    """H_pairs[i]: 프레임 i → i+1. 반환: 각 프레임 → 기준 프레임 ref 의 H 리스트."""
    n = len(H_pairs) + 1
    H = [None] * n
    H[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):
        H[i] = H[i + 1] @ H_pairs[i]                       # i → i+1 → ... → ref
    for i in range(ref + 1, n):
        H[i] = H[i - 1] @ np.linalg.inv(H_pairs[i - 1])    # i → i-1 → ... → ref (역변환)
    return [h / h[2, 2] for h in H]


def corners(shape):
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)


def polygon_area(p):
    """다각형 넓이 (신발끈 공식). 프레임이 기준 평면에서 얼마나 늘어나는지 볼 때 씀 (E5, E8)."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def make_canvas(H_to_ref, shapes):
    """모든 프레임의 네 모서리를 기준 평면으로 옮겨 캔버스 크기를 정하고, 음수 좌표가 없도록 translation 을 곱함 (7강 p.17).
    반환: 각 프레임 → 캔버스 H 리스트, 캔버스 (높이, 너비)."""
    for H, s in zip(H_to_ref, shapes):
        w = (np.c_[corners(s), np.ones(4)] @ H.T)[:, 2]
        if w.min() <= 0:
            raise ValueError("프레임 모서리의 w <= 0: 기준 평면에 투영할 수 없음")
    pts = np.concatenate([apply_h(H, corners(s)) for H, s in zip(H_to_ref, shapes)])
    lo, hi = np.floor(pts.min(0)), np.ceil(pts.max(0))
    T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]])
    return [T @ H for H in H_to_ref], (int(hi[1] - lo[1]) + 1, int(hi[0] - lo[0]) + 1)


# ════════════════════════════════════════════════════════════════════════
# 6. Warping — inverse (7강 p.34~35), forward + splatting (7강 p.31~33)
# ════════════════════════════════════════════════════════════════════════

def warp_inverse(img, H, canvas_shape, interp="bilinear"):
    """캔버스의 각 픽셀 (x', y') 에 H⁻¹ 을 적용해 원본 위치를 구하고 보간으로 값을 가져옴.
    반환: 캔버스 크기의 이미지, 값이 채워진 픽셀 mask."""
    Hc, Wc = canvas_shape
    q = apply_h(H, corners(img.shape))                      # 프레임이 캔버스에서 차지하는 범위만 계산
    x0, y0 = np.maximum(np.floor(q.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 1, [Wc, Hc])
    X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    src = np.linalg.inv(H) @ np.stack([X.ravel(), Y.ravel(), np.ones(X.size)])
    xs, ys = (src[0] / src[2]).reshape(X.shape), (src[1] / src[2]).reshape(X.shape)
    val, valid = (bilinear if interp == "bilinear" else nearest)(img, xs, ys)
    out = np.zeros((Hc, Wc) + img.shape[2:], np.float32)
    mask = np.zeros((Hc, Wc), bool)
    val[~valid] = 0
    out[y0:y1, x0:x1], mask[y0:y1, x0:x1] = val, valid
    return out, mask


def warp_forward(img, H, canvas_shape):
    """원본의 각 픽셀을 H 로 보내 주변 네 픽셀에 값을 줌 (splatting, 7강 p.31).
    여러 값이 들어온 픽셀은 평균. 반환: 캔버스 크기의 이미지, 값을 하나 이상 받은 픽셀 mask."""
    Hc, Wc = canvas_shape
    h, w = img.shape[:2]
    X, Y = np.meshgrid(np.arange(w), np.arange(h))
    q = apply_h(H, np.c_[X.ravel(), Y.ravel()])
    vals = img.reshape(h * w, -1).astype(np.float32)
    acc = np.zeros((Hc * Wc, vals.shape[1]), np.float32)
    cnt = np.zeros(Hc * Wc, np.float32)
    fx, fy = np.floor(q[:, 0]).astype(int), np.floor(q[:, 1]).astype(int)
    targets = [(fx, fy), (fx + 1, fy), (fx, fy + 1), (fx + 1, fy + 1)]
    for tx, ty in targets:
        ok = (tx >= 0) & (tx < Wc) & (ty >= 0) & (ty < Hc)
        np.add.at(acc, ty[ok] * Wc + tx[ok], vals[ok])
        np.add.at(cnt, ty[ok] * Wc + tx[ok], 1)
    out = (acc / np.maximum(cnt, 1)[:, None]).reshape((Hc, Wc) + img.shape[2:])
    return out, cnt.reshape(Hc, Wc) > 0


# ════════════════════════════════════════════════════════════════════════
# 7. Blending — α map 으로 선형 블렌딩 I = αI1 + (1-α)I2 (7강 p.36)
# ════════════════════════════════════════════════════════════════════════

def alpha_map(m1, m2, mode="const"):
    """I1(지금까지의 캔버스) 의 α. I1 만 있으면 1, I2 만 있으면 0. 겹치는 영역은 mode 에 따라:
       'const'  : 0.5 (7강 p.36 그림)
       'overlap': 행마다 겹치는 구간 전체에서 I1 쪽 1 → I2 쪽 0 으로 선형 감소
       숫자 b   : 겹치는 구간의 가운데를 중심으로 폭 b px 의 밴드에서 선형 감소 (b = 0 이면 hard seam)."""
    alpha = m1.astype(np.float32)
    ov = m1 & m2
    if not ov.any():
        return alpha
    if mode == "const":
        alpha[ov] = 0.5
        return alpha
    W = ov.shape[1]
    x1 = np.nonzero(m1 & ~m2)[1]
    x2 = np.nonzero(m2 & ~m1)[1]
    i1_left = x1.mean() < x2.mean() if len(x1) and len(x2) else True      # I1 이 왼쪽에 있는지
    xmin = np.argmax(ov, 1)
    xmax = W - 1 - np.argmax(ov[:, ::-1], 1)
    center = (xmin + xmax) / 2.0
    x = np.arange(W)[None]
    if mode == 0:
        t = (x >= center[:, None]).astype(np.float32)
    else:
        width = (xmax - xmin + 1).astype(float)[:, None] if mode == "overlap" else float(mode)
        t = (x - center[:, None]) / width + 0.5                        # 밴드 안에서 0 → 1
    a = np.clip(1 - t, 0, 1) if i1_left else np.clip(t, 0, 1)
    alpha[ov] = a[ov]
    return alpha


def blend(I1, m1, I2, m2, mode="const"):
    """I = αI1 + (1-α)I2. 반환: 합친 이미지와 mask."""
    a = alpha_map(m1, m2, mode)
    if I1.ndim == 3:
        a = a[..., None]
    return a * I1 + (1 - a) * I2, m1 | m2


# ════════════════════════════════════════════════════════════════════════
# [강의 밖] E1b — SIFT 개선. 출처: D. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 2004
#   (쪽 번호는 저자 사전 인쇄본 ijcv04.pdf 기준), scale_window 만 OpenCV SIFT 구현 (modules/features2d/src/sift.simd.hpp).
#   2026-12-16 원문·소스와 대조함.
# 과제 E1b 가 요구해서 넣은 부분. 기본 파이프라인(CONFIG["sift_improvements"] = [])에서는 쓰지 않는다.
# E1b 실험은 진단한 한계(회전 10° 주기, ×2 에서만 좋음)를 겨냥한 scale_window, soft_bin, orient_interp 만 시험한다.
# Lowe 2004 의 다른 개선 (subpixel 4절, gauss_weight·clip 6.1절) 은 진단한 한계와 이어지지 않아 구현하지 않음.
#   orient_interp : 주방향 peak 를 양옆 bin 과 포물선으로 보간 (Lowe 5절 p.13)    ← 10° bin 양자화로 회전에 약함
#   scale_window  : 샘플 간격을 키포인트 스케일 σ 에 비례 (OpenCV calcSIFTDescriptor: hist_width = 3·scl)  ← octave 안의 스케일 차이를 무시함
#                   Lowe 6.1절은 키포인트 스케일로 블러 단계만 고름 (= 강의 버전) — 간격을 σ 에 비례시키는 말은 없음
#   soft_bin      : 그래디언트를 인접한 두 방향 bin 에 선형으로 나눔 (Lowe 6.1절 p.15 의 trilinear 보간 중 방향 축만;
#                   공간 4x4 셀 축은 나누지 않음)  ← bin 경계에서 descriptor 가 튐
# ════════════════════════════════════════════════════════════════════════
DESC_IMPROVEMENTS = ["orient_interp", "soft_bin"]   # 키포인트 스케일 없이 descriptor 만 바꾸는 것 (Harris 에도 적용)


def describe_ext(L, xy, spacing, opts, c=None):
    """describe 와 같은 5단계에 E1b 개선 opts 를 켤 수 있게 한 것. spacing: 키포인트마다 샘플 간격 (scale_window)."""
    c = c or CONFIG
    W, nb, nc, nbin = c["desc_win"], c["desc_ori_bins"], c["desc_cells"], c["desc_bins"]
    gx, gy = sobel(L)
    h, w = L.shape
    sp = np.ones(len(xy)) if spacing is None else np.asarray(spacing, float)
    r = W / 2 * np.sqrt(2) * sp + 1
    keep = (xy[:, 0] >= r) & (xy[:, 0] <= w - 1 - r) & (xy[:, 1] >= r) & (xy[:, 1] <= h - 1 - r)
    x, y, sp = xy[keep, 0][:, None, None], xy[keep, 1][:, None, None], sp[keep][:, None, None]
    n = len(x)
    if n == 0:
        return np.zeros((0, nc * nc * nbin), np.float32), keep, np.zeros(0)
    off = np.arange(W) - (W - 1) / 2
    U, V = np.meshgrid(off, off)
    rows = np.repeat(np.arange(n), W * W)

    sx, _ = bilinear(gx, x + U * sp, y + V * sp)
    sy, _ = bilinear(gy, x + U * sp, y + V * sp)
    ang = np.degrees(np.arctan2(sy, sx)) % 360
    hist = np.zeros((n, nb))
    np.add.at(hist, (rows, (ang // (360 / nb)).astype(int).ravel() % nb), np.hypot(sx, sy).ravel())
    pk = hist.argmax(1)
    shift = np.zeros(n)
    if "orient_interp" in opts:                      # 포물선 꼭짓점: 0.5 (l - r) / (l - 2c + r)
        i = np.arange(n)
        l, cc, rr = hist[i, (pk - 1) % nb], hist[i, pk], hist[i, (pk + 1) % nb]
        den = l - 2 * cc + rr
        shift = np.where(den != 0, 0.5 * (l - rr) / np.where(den != 0, den, 1), 0)
    theta = (pk + 0.5 + shift) * (360 / nb)

    ct, st = np.cos(np.radians(theta))[:, None, None], np.sin(np.radians(theta))[:, None, None]
    X, Y = x + sp * (U * ct - V * st), y + sp * (U * st + V * ct)
    sx, _ = bilinear(gx, X, Y)
    sy, _ = bilinear(gy, X, Y)
    rel = (np.degrees(np.arctan2(sy, sx)) - theta[:, None, None]) % 360
    mag = np.hypot(sx, sy).ravel()
    cs = W // nc
    cell = np.broadcast_to(((np.arange(W)[:, None] // cs) * nc + (np.arange(W)[None, :] // cs))[None] * nbin, rel.shape).ravel()
    desc = np.zeros((n, nc * nc * nbin))
    if "soft_bin" in opts:                           # bin 가운데 기준으로 두 bin 에 선형 배분
        t = (rel / (360 / nbin) - 0.5).ravel()
        b0 = np.floor(t).astype(int)
        f = t - b0
        np.add.at(desc, (rows, cell + b0 % nbin), mag * (1 - f))
        np.add.at(desc, (rows, cell + (b0 + 1) % nbin), mag * f)
    else:
        np.add.at(desc, (rows, cell + (rel // (360 / nbin)).astype(int).ravel() % nbin), mag)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-12
    return desc.astype(np.float32), keep, theta


def sift_features_ext(gray, opts, c=None):
    """E1b 개선 opts 를 켠 SIFT. opts = () 이면 sift_features 와 같은 결과."""
    c = c or CONFIG
    opts = set(opts)
    kps, gauss = detect_sift(gray, c)
    xy_all, d_all, info = [], [], []
    for o, s in sorted({(int(a), int(b)) for a, b in kps[:, :2]}):
        sel = (kps[:, 0] == o) & (kps[:, 1] == s)
        xy = kps[sel, 2:4].astype(float)
        sf = np.full(len(xy), float(s))
        sp = c["sift_k"] ** (sf - 1) if "scale_window" in opts else None     # s = 1 의 스케일을 16 px 윈도우 기준으로
        d, keep, th = describe_ext(gauss[o][s], xy, sp, opts, c)
        xy_all.append(octave_to_image(xy[keep], o))
        d_all.append(d)
        info.append(np.c_[np.full(keep.sum(), o), sf[keep], th])
    if not xy_all:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32), np.zeros((0, 3))
    return np.concatenate(xy_all), np.concatenate(d_all), np.concatenate(info)


# ════════════════════════════════════════════════════════════════════════
# 전체 파이프라인
# ════════════════════════════════════════════════════════════════════════

def list_frames(folder):
    return sorted(glob.glob(os.path.join(folder, "frame_*.jpg")) + glob.glob(os.path.join(folder, "frame_*.png")))


def load(path):
    """반환: 컬러 (BGR, 0~1 float32), 흑백 (0~1 float32)."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    color = img.astype(np.float32) / 255
    return color, cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)


def features(gray, detector=None, c=None):
    """검출 + 기술. detector 를 생략하면 c["detector"]. SIFT 는 c["sift_improvements"] 가 있으면 E1b 개선판."""
    c = c or CONFIG
    detector = detector or c["detector"]
    if detector == "harris":
        return harris_features(gray, c)
    if c["sift_improvements"]:
        return sift_features_ext(gray, c["sift_improvements"], c)
    return sift_features(gray, c)


def ref_index(n, ref):
    return n // 2 if ref == "middle" else 0 if ref == "first" else n - 1 if ref == "last" else int(ref)


def estimate_pairs(grays, c=None, detector=None):
    """인접한 두 프레임마다: 검출·기술 → 매칭 → RANSAC 호모그래피 (i → i+1)."""
    c = c or CONFIG
    rng = np.random.default_rng(c["seed"])
    feats = [features(g, detector, c) for g in grays]
    pairs = []
    for i in range(len(grays) - 1):
        (xa, da, _), (xb, db, _) = feats[i], feats[i + 1]
        m, phi = match(da, db, c["ratio"])
        p1, p2 = xa[m[:, 0]], xb[m[:, 1]]
        H, inl, info = ransac(p1, p2, c, rng)
        if H is None:
            raise RuntimeError(f"프레임 {i}-{i + 1}: 매칭이 4개 미만이라 호모그래피를 구할 수 없음")
        pairs.append({"pair": f"{i}-{i + 1}", "H": H, "inliers": inl, "p1": p1, "p2": p2,
                      "n_kp": (len(xa), len(xb)), "n_matches": len(m), **info})
    return feats, pairs


def stitch(colors, H_to_ref, c=None):
    """모든 프레임을 캔버스로 와핑하고 차례로 블렌딩."""
    c = c or CONFIG
    Hc, shape = make_canvas(H_to_ref, [im.shape for im in colors])
    pano = np.zeros(shape + colors[0].shape[2:], np.float32)
    mask = np.zeros(shape, bool)
    for im, H in zip(colors, Hc):
        if c["warp"] == "inverse":
            w, m = warp_inverse(im, H, shape, c["interp"])
        else:
            w, m = warp_forward(im, H, shape)                      # forward 는 splatting 만
        pano, mask = blend(pano, mask, w, m, c["blend"])
    return pano, mask, Hc


def run(frames_dir, c=None, detector=None):
    """프레임 폴더 하나(또는 프레임 경로 리스트)로 파노라마를 만든다. 반환: 파노라마, 쌍별 결과, 기준 프레임 H 리스트."""
    c = c or CONFIG
    paths = list(frames_dir) if isinstance(frames_dir, (list, tuple)) else list_frames(frames_dir)
    if len(paths) < 2:
        raise FileNotFoundError(f"{frames_dir} 에 프레임이 2장 이상 필요")
    imgs = [load(p) for p in paths]
    colors, grays = [i[0] for i in imgs], [i[1] for i in imgs]
    _, pairs = estimate_pairs(grays, c, detector)
    H_to_ref = chain([p["H"] for p in pairs], ref_index(len(paths), c["ref"]))
    pano, mask, _ = stitch(colors, H_to_ref, c)
    return pano, pairs, H_to_ref


def save_image(path, img):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, np.clip(img * 255, 0, 255).astype(np.uint8))


def pair_table(pairs):
    return [{"pair": p["pair"], "keypoints": list(p["n_kp"]), "matches": p["n_matches"],
             "inliers": p["n_inliers"], "inlier_ratio": round(p["n_inliers"] / max(p["n_matches"], 1), 4),
             "H": np.round(p["H"], 6).tolist()} for p in pairs]



# ════════════════════════════════════════════════════════════════════════
# 최종 설정. CONFIG(강의 그대로)는 실험의 기준선이라 바꾸지 않고, 바뀐 값만 덮어씀.
# 근거 숫자는 panorama.ipynb 마지막 절과 results/panorama/ 참고.
# ════════════════════════════════════════════════════════════════════════
FINAL = cfg(
    detector="harris",                          # E1a: 인접 쌍 precision Harris 0.51 / 0.34 vs 강의 SIFT 0.21 / 0.24
    sift_improvements=["soft_bin", "orient_interp"],  # E1b 에서 시험한 개선 중 descriptor 쪽 (scale_window 는 SIFT 스케일이 필요해 Harris 에 해당 없음)
    refit=True,                                 # E3: 4점 모델보다 오차가 작음 (seed 100개 중 96~100번). 정규화는 끔 (차이 없음)
    blend=50,                                   # E6: seam 이 사라지는 가장 좁은 밴드 (넓을수록 ghosting ↑)
)
FINAL_STEP = 30                                 # E7: 영상 프레임 30 간격


def final_frames(step=FINAL_STEP, pool="set1_every1", base="set1_frames"):
    """E7 의 간격 체인과 같은 프레임: base 의 프레임(체크포인트가 있는 영상 프레임) 사이를 step 간격으로 채움.
    반환: 경로 리스트, 영상 프레임 번호 리스트."""
    src = [s["src_frame"] for s in json.load(open(os.path.join(base, "summary.json")))["saved"]]
    seq = [f for a, b in zip(src[:-1], src[1:]) for f in range(a, b, step)] + [src[-1]]
    files = {int(os.path.basename(p)[6:-4]): p for p in list_frames(pool)}
    missing = [f for f in seq if f not in files]
    if missing:
        raise FileNotFoundError(f"{pool} 에 영상 프레임 {missing} 없음: python extract_frames.py set1.mp4 --every 1 -o {pool}")
    return [files[f] for f in seq], seq
