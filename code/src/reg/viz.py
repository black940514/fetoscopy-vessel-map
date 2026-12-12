# 겹침 그림. 한 줄 = 한 쌍: [A | B | 옮기지 않고 겹침 | 변환으로 옮겨 겹침]. 겹침은 B=초록, 옮긴 A=자홍(어긋나면 색이 갈라진다).
# 사람 점이 있으면 B의 점(노란 원)과 옮긴 A의 점(하늘색 X)을 그린다.
# 사용: python src/reg/viz.py <방법> <출력 이름> [쌍 id ...]   (id가 없으면 영상마다 움직임이 가장 큰 쌍과 중간인 쌍)
import json, sys, numpy as np, cv2
import eval_pairs as E

method, name, ids = sys.argv[1], sys.argv[2], sys.argv[3:]
res = json.load(open(E.OUT + "/pairs_results.json"))
rows = {r["id"]: r for r in res[method]}
idn = {r["id"]: r for r in res["identity"]}
pairs = {p["id"]: p for p in E.load_pairs()}
if not ids:
    for v in E.VIDEOS:
        c = sorted([r for r in idn.values() if r["video"] == v and r["usable"]], key=lambda r: r["err_pct"])
        ids += [c[-1]["id"], c[len(c) // 2]["id"]]
P = 380
clahe = cv2.createCLAHE(2.0, (8, 8))
g = lambda z: clahe.apply(cv2.cvtColor(z, cv2.COLOR_BGR2GRAY))


def overlay(A, B, H, pts):
    h, w = B.shape[:2]
    wa = cv2.warpPerspective(g(A), H, (w, h)); gb = g(B)
    o = cv2.resize(cv2.merge([wa, gb, wa]), (P, P)); k = P / w
    if pts is not None:
        for q, b in zip(E.apply(H, pts[:, :2]) * k, pts[:, 2:] * k):
            cv2.line(o, tuple(int(x) for x in q), tuple(int(x) for x in b), (255, 255, 255), 1)
            cv2.circle(o, tuple(int(x) for x in b), 5, (0, 255, 255), 1)
            cv2.drawMarker(o, tuple(int(x) for x in q), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 8, 1)
    return o


sheet = []
for i in ids:
    p, r = pairs[i], rows[i]
    A, B = E.read(p["video"], p["fa"]), E.read(p["video"], p["fb"])
    pa, pb = cv2.resize(A, (P, P)), cv2.resize(B, (P, P))
    if p["pts"] is not None:
        for j, q in enumerate(p["pts"] * P / A.shape[1]):
            for im, xy in ((pa, q[:2]), (pb, q[2:])):
                cv2.circle(im, tuple(int(x) for x in xy), 5, (0, 255, 255), 1); cv2.putText(im, str(j + 1), (int(xy[0]) + 6, int(xy[1])), 0, 0.45, (0, 255, 255), 1)
    o0 = overlay(A, B, np.eye(3), p["pts"])
    o1 = np.zeros_like(o0) if r["H"] is None else overlay(A, B, np.array(r["H"]), p["pts"])
    row = np.hstack([pa, pb, o0, o1])
    t = f"{i}  still {idn[i].get('err_pct', float('nan')):.1f}%  {method} " + ("REFUSED" if r["H"] is None else f"{r.get('err_pct', float('nan')):.1f}%") + ("" if p["pts"] is not None else "  [human: cannot match]")
    cv2.putText(row, t, (6, 16), 0, 0.5, (255, 255, 255), 1)
    sheet.append(row)
cv2.imwrite(f"{E.OUT}/fig_{name}.jpg", np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(ids)
