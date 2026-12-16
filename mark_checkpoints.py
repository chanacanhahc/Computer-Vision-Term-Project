"""체크포인트를 손으로 찍는 도구 (과제 2.3 Check points). 파이프라인과는 무관하고, 좌표를 읽는 '이미지 뷰어' 역할만 한다.

    python mark_checkpoints.py --set 1 --pair 0-1          # set1_frames/frame_000.jpg ↔ frame_001.jpg
    python mark_checkpoints.py --set 1 --pair 1-2
    python mark_checkpoints.py --set 1 --pair 0-2          # (선택) E7 전체 구간 누적 오차용
    python mark_checkpoints.py --set 2 --pair 0-1          # (선택) E9

조작 (점 하나 = 왼쪽 프레임 한 번 + 오른쪽 프레임 한 번, 이것을 5번)
    1. 전체 창(checkpoints)에서 찍을 곳 근처를 대충 클릭 → 확대 창(zoom)이 그 주변을 크게 보여 줌
    2. 확대 창에서 정확한 지점을 클릭 → 빨간(왼쪽)/초록(오른쪽) 십자가 표시됨. 다시 클릭하면 옮겨짐
    3. Enter 또는 Space: 그 점을 확정.  Esc: 확대 취소
       오른쪽 프레임을 찍을 때는 확대 창 왼쪽에 방금 확정한 왼쪽 점의 확대 그림이 함께 나와서 같은 지점인지 비교할 수 있다.
    + / - : 확대 배율 바꾸기 (기본 12배, 4~30배)
    u: 마지막 확정 점 취소   s: 저장 후 종료   q: 저장하지 않고 종료
    (창문 모서리, 간판 글자 끝처럼 두 프레임에서 정확히 같은 곳. 겹치는 영역 전체에 고루 퍼지게.)

좌표: 원본 프레임의 픽셀 좌표 (픽셀 중심이 정수, 3강). 확대 창에서는 원본 1 픽셀이 배율만큼의 화면 픽셀이므로
     1/배율 px 단위로 찍을 수 있고, 0.1 px 로 반올림해 저장한다.
저장: checkpoints/set<N>.json  {"0-1": [[x, y, x', y'], ...], ...}  (같은 키가 있으면 덮어씀)
"""
import argparse
import json
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--set", type=int, choices=[1, 2], default=1)
ap.add_argument("--pair", required=True, help='프레임 파일 번호 쌍, 예: "0-1"')
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--scale", type=float, default=0.5, help="전체 창 배율")
ap.add_argument("--zoom", type=int, default=12, help="확대 창 배율 (원본 1 px = zoom 화면 px)")
ap.add_argument("--radius", type=int, default=20, help="확대 창에 보이는 범위: 중심에서 ±radius 원본 px")


def crop(img, cx, cy, R):
    """(cx, cy) 중심 ±R 원본 픽셀. 이미지 밖은 회색으로 채움."""
    p = cv2.copyMakeBorder(img, R, R, R, R, cv2.BORDER_CONSTANT, value=(90, 90, 90))
    return p[cy:cy + 2 * R + 1, cx:cx + 2 * R + 1]


def to_orig(u, v, center, Z, R):
    """확대 패널의 화면 좌표 (u, v) → 원본 좌표. 화면 블록 [kZ, (k+1)Z) 가 원본 픽셀 (중심 - R + k) 에 해당."""
    return center[0] - R + (u + 0.5) / Z - 0.5, center[1] - R + (v + 0.5) / Z - 0.5


def to_screen(x, y, center, Z, R):
    """to_orig 의 역: 원본 좌표 → 확대 패널의 화면 좌표."""
    return (x - (center[0] - R) + 0.5) * Z - 0.5, (y - (center[1] - R) + 0.5) * Z - 0.5


def panel(img, center, pt, color, Z, R):
    """확대 패널: 원본 픽셀을 Z x Z 블록으로 (nearest, 픽셀 경계가 보이게), pt 에 십자 표시."""
    cx, cy = center
    big = cv2.resize(crop(img, cx, cy, R), None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(big, (R * Z, R * Z), (R * Z + Z - 1, R * Z + Z - 1), (255, 255, 0), 1)  # 대충 클릭한 픽셀
    if pt is not None:
        u, v = (int(round(t)) for t in to_screen(pt[0], pt[1], center, Z, R))
        L = 3 * Z
        cv2.line(big, (u - L, v), (u - 3, v), color, 1); cv2.line(big, (u + 3, v), (u + L, v), color, 1)
        cv2.line(big, (u, v - L), (u, v - 3), color, 1); cv2.line(big, (u, v + 3), (u, v + L), color, 1)
    return big


def main():
    a = ap.parse_args()
    i, j = (int(v) for v in a.pair.split("-"))
    fa, fb = f"set{a.set}_frames/frame_{i:03d}.jpg", f"set{a.set}_frames/frame_{j:03d}.jpg"
    A, B = cv2.imread(fa), cv2.imread(fb)
    if A is None or B is None:
        raise SystemExit(f"프레임을 찾을 수 없음: {fa}, {fb}")
    frames = (A, B)
    h, w = A.shape[:2]
    s, R = a.scale, a.radius
    base = np.concatenate([cv2.resize(A, None, fx=s, fy=s), cv2.resize(B, None, fx=s, fy=s)], 1)
    colors = ((0, 0, 255), (0, 255, 0))       # 왼쪽 빨강, 오른쪽 초록 (BGR)
    HEADER, GAP = 30, 12                      # 확대 창 위쪽 글자 칸, 두 패널 사이 간격 (화면 px)

    clicks = []                               # 확정된 원본 좌표 (x, y), 왼쪽·오른쪽이 번갈아
    st = {"center": None, "cand": None, "zoom": a.zoom, "zoom_open": False}

    def side_now():
        return len(clicks) % 2                # 0: 왼쪽 프레임을 찍을 차례, 1: 오른쪽

    def redraw():
        img = base.copy()
        for k, (x, y) in enumerate(clicks):
            sd = k % 2
            px, py = int(round(x * s + sd * w * s)), int(round(y * s))
            cv2.circle(img, (px, py), 6, colors[sd], 1)
            cv2.putText(img, str(k // 2 + 1), (px + 7, py - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[sd], 1)
        if st["center"] is not None:          # 확대 중인 범위를 전체 창에 표시
            sd = side_now()
            cx, cy = st["center"]
            cv2.rectangle(img, (int((cx - R) * s + sd * w * s), int((cy - R) * s)),
                          (int((cx + R) * s + sd * w * s), int((cy + R) * s)), (255, 255, 0), 1)
        if len(clicks) < 2 * a.n:
            need = f"LEFT (frame {i})" if side_now() == 0 else f"RIGHT (frame {j})"
            msg = f"point {len(clicks) // 2 + 1}/{a.n}: click near the spot in {need}, then pick it in the zoom window   u=undo s=save q=quit"
        else:
            msg = "done: s=save  (u=undo)"
        cv2.putText(img, msg, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.imshow("checkpoints", img)

        if st["center"] is None:
            if st["zoom_open"]:
                cv2.destroyWindow("zoom")
                st["zoom_open"] = False
            return
        Z, sd = st["zoom"], side_now()
        act = panel(frames[sd], st["center"], st["cand"], colors[sd], Z, R)
        parts = [act]
        if sd == 1:                           # 오른쪽 차례: 방금 확정한 왼쪽 점을 비교용으로 함께
            lx, ly = clicks[-1]
            ref = panel(A, (int(round(lx)), int(round(ly))), (lx, ly), colors[0], Z, R)
            parts = [ref, np.full((act.shape[0], GAP, 3), 40, np.uint8), act]
        body = np.concatenate(parts, 1)
        head = np.zeros((HEADER, body.shape[1], 3), np.uint8)
        cand = "" if st["cand"] is None else f"  picked ({st['cand'][0]:.1f}, {st['cand'][1]:.1f})"
        txt = f"x{Z}  {'left ref | ' if sd == 1 else ''}click exact spot{cand}   Enter/Space=accept  Esc=cancel  +/-=zoom"
        cv2.putText(head, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("zoom", np.concatenate([head, body], 0))
        if not st["zoom_open"]:
            cv2.setMouseCallback("zoom", on_zoom)
            st["zoom_open"] = True

    def on_main(ev, x, y, flags, param):
        if ev != cv2.EVENT_LBUTTONDOWN or len(clicks) >= 2 * a.n:
            return
        sd = int(x >= w * s)
        if sd != side_now():                  # 왼쪽 → 오른쪽 순서 강제
            return
        st["center"] = (int(round((x - sd * w * s) / s)), int(round(y / s)))
        st["cand"] = None
        redraw()

    def on_zoom(ev, x, y, flags, param):
        if ev != cv2.EVENT_LBUTTONDOWN or st["center"] is None:
            return
        Z = st["zoom"]
        P = (2 * R + 1) * Z
        off = P + GAP if side_now() == 1 else 0   # 오른쪽 차례면 클릭할 패널은 오른쪽 것
        u, v = x - off, y - HEADER
        if 0 <= u < P and 0 <= v < P:
            st["cand"] = to_orig(u, v, st["center"], Z, R)
            redraw()

    cv2.namedWindow("checkpoints")
    cv2.setMouseCallback("checkpoints", on_main)
    redraw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10, 32) and st["cand"] is not None:      # Enter / Space: 확정
            x, y = st["cand"]
            if 0 <= x <= w - 1 and 0 <= y <= h - 1:
                clicks.append((x, y))
            else:
                print("프레임 밖이라 무시함")
            st["center"] = st["cand"] = None
            redraw()
        elif k == 27 and st["center"] is not None:             # Esc: 확대 취소
            st["center"] = st["cand"] = None
            redraw()
        elif k in (ord("+"), ord("=")) and st["center"] is not None:
            st["zoom"] = min(st["zoom"] + 2, 30); redraw()
        elif k == ord("-") and st["center"] is not None:
            st["zoom"] = max(st["zoom"] - 2, 4); redraw()
        elif k == ord("u") and clicks:
            clicks.pop(); st["center"] = st["cand"] = None; redraw()
        elif k == ord("q"):
            raise SystemExit("저장하지 않고 종료")
        elif k == ord("s"):
            break
    cv2.destroyAllWindows()

    pts = [[round(clicks[2 * k][0], 1), round(clicks[2 * k][1], 1), round(clicks[2 * k + 1][0], 1), round(clicks[2 * k + 1][1], 1)]
           for k in range(len(clicks) // 2)]
    if len(pts) < a.n:
        print(f"주의: {len(pts)}점만 찍음 (과제는 쌍마다 5점)")
    if not pts:
        raise SystemExit("찍은 점이 없어 저장하지 않음")
    os.makedirs("checkpoints", exist_ok=True)
    path = f"checkpoints/set{a.set}.json"
    data = json.load(open(path)) if os.path.exists(path) else {}
    data[a.pair] = pts
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
    print(f"saved {len(pts)} points for pair {a.pair} → {path}")


if __name__ == "__main__":
    main()
