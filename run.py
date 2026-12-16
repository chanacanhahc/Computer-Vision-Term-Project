"""명령줄 실행 (과제 3: 실험마다 플래그 하나로 재현).

    python run.py --exp E3            # panorama.ipynb 의 setup 셀 + E3 셀만 실행 → results/E3/
    python run.py --exp all           # E1a ~ E9 + 최종 파노라마
    python run.py --set 1             # 기본 설정으로 파노라마만: results/panorama_set1.jpg, .json
    python run.py --set 1 --final     # 최종 설정 (panorama.FINAL, 프레임 30 간격): results/panorama_set1_final.jpg, .json
    python run.py --set 2             # Set 2 (시차로 깨지는 것이 정상)
    python run.py --set 1 --detector harris
"""
import argparse
import json
import os

EXPS = ["E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "panorama"]

ap = argparse.ArgumentParser(description="강의 범위 NumPy 파노라마")
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--exp", choices=EXPS + ["all"], help="노트북의 실험 셀 실행")
g.add_argument("--set", type=int, choices=[1, 2], help="파노라마만 만들기 (1: set1_frames, 2: set2_frames)")
ap.add_argument("--final", action="store_true", help="--set 과 함께: 최종 설정 panorama.FINAL 사용")
ap.add_argument("--detector", choices=["sift", "harris"], default=None, help="--set 과 함께: 검출기 (기본 CONFIG)")
ap.add_argument("--notebook", default="panorama.ipynb")
a = ap.parse_args()

if a.exp:
    import matplotlib
    matplotlib.use("Agg")                    # 창 없이 그림을 파일로만 저장
    import warnings
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")   # Agg 에서 plt.show() 는 아무것도 안 함
    cells = [c for c in json.load(open(a.notebook, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    wanted = EXPS if a.exp == "all" else [a.exp]
    ns = {"__name__": "__main__"}
    for c in cells:                          # setup 셀 먼저, 그다음 고른 실험 셀 (노트북 순서대로)
        tags = c.get("metadata", {}).get("tags", [])
        if "setup" in tags or any(t in wanted for t in tags):
            print(f"── {','.join(tags)} ──")
            exec(compile("".join(c["source"]), f"<cell {','.join(tags)}>", "exec"), ns)
else:
    import panorama as P
    C = P.FINAL if a.final else P.CONFIG
    if a.final and a.set == 1:
        paths, _ = P.final_frames()          # 최종: 영상 프레임 30 간격 (set1_every1)
    else:
        paths = P.list_frames(f"set{a.set}_frames")
    imgs = [P.load(p) for p in paths]
    colors, grays = [i[0] for i in imgs], [i[1] for i in imgs]
    _, pairs = P.estimate_pairs(grays, C, a.detector)
    for p in P.pair_table(pairs):
        print(f"{p['pair']}: keypoints {p['keypoints']}, matches {p['matches']}, inliers {p['inliers']} ({p['inlier_ratio']:.0%})")
    det = a.detector or C["detector"]
    name = f"panorama_set{a.set}" + ("_final" if a.final else "" if det == "sift" else f"_{det}")
    os.makedirs("results", exist_ok=True)
    result = {"config": C, "detector": det, "frames": [os.path.basename(p) for p in paths],
              "pairs": P.pair_table(pairs), "panorama": None, "error": None}
    try:
        H_to_ref = P.chain([p["H"] for p in pairs], P.ref_index(len(paths), C["ref"]))
        pano, _, _ = P.stitch(colors, H_to_ref, C)
        P.save_image(os.path.join("results", name + ".jpg"), pano)
        result["panorama"] = name + ".jpg"
        print("saved:", os.path.join("results", name + ".jpg"))
    except ValueError as e:                  # 예: 시차 때문에 H 가 깨져 프레임이 기준 평면 뒤로 넘어감 (Set 2)
        result["error"] = str(e)
        print("파노라마 실패:", e)
    with open(os.path.join("results", name + ".json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
