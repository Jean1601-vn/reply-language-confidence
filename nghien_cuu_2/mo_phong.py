"""Simulated false-alarm and detection rates of the four planned tests of Study 2.

Run from the folder that holds this file, chay.py, phan_tich.py, cau_hoi.csv:
    python mo_phong.py ../ket_qua_chinh/cau_tra_loi.csv
The replies of Study 1 give the spread of the paired differences for each model.
Seed 228, 700 simulated studies per setting, as used when the plan was written.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import chay as ch
import phan_tich as pt

SO_LAN, HAT_GIONG = 700, 228
KICH_BAN = (  # name, share of the difference due to the reply language, order effect, scale
    ("no effect", 0.5, 0.0, 0),
    ("study 1 difference split evenly, order 1.8", 0.5, 1.8, 1),
    ("all from the reply language, order 1.8", 1, 1.8, 1),
    ("all from the instruction, order 0.9", 0, 0.9, 1),
)


def main(duong_dan):
    a = pd.read_csv(duong_dan)
    p = a[[f"p_{x}" for x in "ABCD"]].to_numpy(float)
    a["c"] = 100 * p[np.arange(len(a)), ["ABCD".index(v) for v in a.answer]] / p.sum(1)
    w = a.pivot(index=["model", "item_id"], columns="reply_language", values="c")
    d = (w.vi - w.en).unstack(0)
    pool = {m: (d[m] - d[m].mean()).to_numpy() for m in d}
    tb, ms = d.mean().to_dict(), list(d)
    llama = [m for m in ms if "llama" in m][0]
    cau = ch.cau_hoi("chinh")
    ids, tr, n = np.array([r["item_id"] for r in cau]), np.array([ch.truoc(r) for r in cau]), len(cau)

    def mot_lan(g, phan, thu_tu, he_so):
        khung = []
        for m in ms:
            e = {c: g.choice(pool[m], n) * g.choice([-1, 1], n) / 2 ** 0.5 for c in pt.CHINH}
            t = he_so * tb[m] + thu_tu * np.where(tr == "vi", 0.5, -0.5)
            y = {"en_en": e["en_en"], "vi_vi": e["vi_vi"] + t,
                 "en_vi": e["en_vi"] + phan * t, "vi_en": e["vi_en"] + (1 - phan) * t}
            khung.append(pd.DataFrame(dict(
                mo_hinh=m, item_id=ids, truoc=tr,
                P1=(y["vi_vi"] + y["en_vi"] - y["vi_en"] - y["en_en"]) / 2,
                P2=(y["vi_vi"] + y["vi_en"] - y["en_vi"] - y["en_en"]) / 2,
                T=y["vi_vi"] - y["en_en"])))
        k = pd.concat(khung, ignore_index=True)
        r = dict(P1=pt.uoc(k.assign(v=k.P1)), P2=pt.uoc(k.assign(v=k.P2)),
                 P3=pt.uoc(k.assign(v=k["T"]), nhom="truoc"),
                 P4=pt.uoc(k.assign(v=k["T"]), {m: 1.0 if m == llama else -0.25 for m in ms}))
        h = pt.holm({x: v["p"] for x, v in r.items()})
        return [r[x]["p"] < 0.05 for x in r] + [h[x] < 0.05 for x in r]

    g = np.random.default_rng(HAT_GIONG)
    print("Percent of simulated studies with p < .05, in the order P1, P2, P3, P4 (T1 to T4 in the paper)")
    for ten, phan, thu_tu, he_so in KICH_BAN:
        z = np.array([mot_lan(g, phan, thu_tu, he_so) for _ in range(SO_LAN)], float)
        print(f"{ten} | unadjusted {(100 * z[:, :4].mean(0)).round(1)} | Holm {(100 * z[:, 4:].mean(0)).round(1)}"
              f" | any after Holm {100 * z[:, 4:].max(1).mean():.1f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
