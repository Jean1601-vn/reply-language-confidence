"""Unplanned analyses of both studies, and the planned tests of Study 1, from the public data.

Written after the results were seen. The estimator is the one of the locked script (phan_tich.py: uoc, wald).

    python phan_tich_ngoai_ke_hoach.py

Reads ket_qua_chinh/tra_loi/*.jsonl.zip (Study 2), nghien_cuu_1.csv (Study 1) and cau_hoi.csv in this folder.
Each line starts with the section of the paper that it supports (T8 and T9 are tables), then gives the quantity, the
estimate, the 95% CI and the unadjusted p value. Some lines, such as those by model, give detail that the paper only
summarizes. Lines that start with "-" are extra checks that the paper does not report.
"""
import io
import json
import pathlib
import zipfile

import numpy as np
import pandas as pd

import phan_tich as pt

HERE = pathlib.Path(__file__).resolve().parent
HO = 100.0
DA_IN = {}


def in_ra(muc, ten, r):
    DA_IN[f"{muc} {ten}"] = r
    if "wald" in r:
        print(f"{muc:4} {ten}: Wald {r['wald']:.2f}, df {r['bac']}, p {r['p']:.4f}")
    else:
        print(f"{muc:4} {ten}: {r['uoc']:.2f} [{r['kc95'][0]:.2f}, {r['kc95'][1]:.2f}] p {r['p']:.4f} n {r['n']}")


def v(d, cot):
    return d.assign(v=d[cot])


def doc_nc1(q):
    a = pd.read_csv(HERE / "nghien_cuu_1.csv").rename(columns={"model": "mo_hinh"})
    p = a[[f"p_{x}" for x in "ABCD"]].to_numpy(float)
    chon = p[np.arange(len(a)), ["ABCD".index(x) for x in a.answer]]
    a["c"], a["cao_hon"] = HO * chon / p.sum(1), p.max(1) > chon
    a["dung"] = HO * (a.answer.values == q.answer.reindex(a.item_id).values)
    w = a.pivot(index=["mo_hinh", "item_id"], columns="reply_language", values=["c", "dung"]).astype(float)
    w.columns = [f"{x}_{y}" for x, y in w.columns]
    w = w.reset_index()
    w["T"] = w.c_vi - w.c_en
    w["qua"] = w["T"] - (w.dung_vi - w.dung_en)
    w["truoc"], w["kiem"] = q.hien_truoc.reindex(w.item_id).values, q.kiem_dap_an.reindex(w.item_id).values
    w["sai"], w["dung2"] = (w.dung_vi + w.dung_en) == 0, (w.dung_vi + w.dung_en) == 2 * HO
    return a, w


def doc_nc2(q):
    x = []
    for z in sorted((HERE / "ket_qua_chinh" / "tra_loi").glob("*.jsonl.zip")):
        with zipfile.ZipFile(z) as f:
            for dong in io.TextIOWrapper(f.open(f.namelist()[0]), encoding="utf-8"):
                x.append(json.loads(dong))
    x = pd.DataFrame(x)
    x = x[x.ok == True].drop_duplicates(["mo_hinh", "item_id", "dieu_kien"], keep="first").copy()  # noqa: E712
    x["c"] = [HO * p[a] / sum(p.values()) for p, a in zip(x.chance, x.answer)]
    x["dung"] = HO * (x.answer.values == q.answer.reindex(x.item_id).values)
    x["qua"], x["dai"] = x.c - x.dung, x.explanation.str.len()
    return x


def nghien_cuu_1(a, w):
    khong = w[~w.mo_hinh.str.contains("llama")]
    # planned results of Study 1, recomputed from the released table
    in_ra("5.2", "H1, wrong in both (planned)", pt.uoc(v(w[w.sai], "T")))
    in_ra("5.3", "H2, accuracy (planned)", pt.uoc(v(w.assign(d=w.dung_vi - w.dung_en), "d")))
    x = a.assign(dieu_kien=a.reply_language.map({"vi": "vi_vi", "en": "en_en"}))
    h3 = pt.auroc(x)
    print(f"5.3  H3, AUROC (planned): {h3['uoc']:.3f} [{h3['kc95'][0]:.3f}, {h3['kc95'][1]:.3f}]")
    sai, dung = w[w.sai], w[w.dung2]
    in_ra("5.4", "H1, answer key not audited", pt.uoc(v(sai[sai.kiem != "ok"], "T")))
    in_ra("5.5", "all questions, average of five", pt.uoc(v(w, "T")))
    in_ra("5.5", "all questions, equal differences between models", pt.wald(v(w, "T")))
    for m, g in w.groupby("mo_hinh"):
        in_ra("T8", f"Study 1, {m}", pt.uoc(v(g, "T")))
    in_ra("5.5", "all questions, without Llama", pt.uoc(v(khong, "T")))
    in_ra("5.5", "wrong in both, equal differences between models", pt.wald(v(sai, "T")))
    l = sai[sai.mo_hinh.str.contains("llama")]
    print(f"5.5  Llama, wrong in both, confidence of 90 or more: Vietnamese {HO * (l.c_vi >= 90).mean():.1f}%, English {HO * (l.c_en >= 90).mean():.1f}%")
    in_ra("5.5", "correct in both", pt.uoc(v(dung, "T")))
    # wrong minus correct: one influence value per question and model for the two sets
    d = pd.concat([sai.assign(nhom="vi"), dung.assign(nhom="en")])
    in_ra("5.5", "wrong in both minus correct in both", pt.uoc(v(d, "T"), nhom="nhom"))
    for t in ("vi", "en"):
        in_ra("5.5", f"H1, {t} version shown first", pt.uoc(v(sai[sai.truoc == t], "T")))
        in_ra("5.5", f"all questions, {t} version shown first", pt.uoc(v(w[w.truoc == t], "T")))
    in_ra("5.5", "H1, difference between display orders", pt.uoc(v(sai, "T"), nhom="truoc"))
    in_ra("5.5", "confidence minus accuracy", pt.uoc(v(w, "qua")))
    in_ra("5.5", "confidence minus accuracy, without Llama", pt.uoc(v(khong, "qua")))
    bang_nhau = sai.groupby("mo_hinh")["T"].apply(lambda s: HO * (s.abs() < 1e-9).mean())
    print(f"3.3  same stated confidence in both conditions, wrong in both: {bang_nhau.min():.0f}% to {bang_nhau.max():.0f}% by model")
    print(f"3.4  replies that rated another option higher: {HO * a.cao_hon.mean():.1f}%")


def nghien_cuu_2(x, w1, q):
    w = pt.bang(x)
    w["kiem"] = q.kiem_dap_an.reindex(w.item_id).values
    wd, wq = pt.bang(x, "dung"), pt.bang(x, "qua")
    ll = w.mo_hinh.str.contains("llama")
    ten = [m for m in sorted(w.mo_hinh.unique())]
    he_so = {m: 1.0 if "llama" in m else -1 / (len(ten) - 1) for m in ten}

    for t in ("vi", "en"):
        in_ra("6.3", f"T1, {t} version shown first", pt.uoc(pt.lay(w[w.truoc == t], "P1")))
        in_ra("7", f"T1 without Llama, {t} version shown first", pt.uoc(pt.lay(w[(w.truoc == t) & ~ll], "P1")))
    for m in ten:
        in_ra("6.3", f"T3 without {m}", pt.uoc(pt.lay(w[w.mo_hinh != m], "T"), nhom="truoc"))
    in_ra("6.3", "T3, audited key", pt.uoc(pt.lay(w[w.kiem == "ok"], "T"), nhom="truoc"))
    in_ra("6.3", "T3, key not audited", pt.uoc(pt.lay(w[w.kiem != "ok"], "T"), nhom="truoc"))

    # both studies together: every question seen in both display orders
    t1 = w1.assign(ten=w1.mo_hinh)[["ten", "item_id", "T", "c_en", "c_vi"]].rename(columns={"T": "T1"})
    z = w.assign(ten=w.mo_hinh.str.replace(":", "-")).merge(t1, on=["ten", "item_id"])
    z["nhom"] = np.where(z.truoc == "en", "vi", "en")  # vi: Vietnamese shown first in Study 1
    z["gop"] = (z.T1 - z["T"]) / 2
    in_ra("6.3", "both studies, display order", pt.uoc(v(z, "gop"), nhom="nhom"))
    in_ra("6.3", "both studies, display order, audited key", pt.uoc(v(z[z.kiem == "ok"], "gop"), nhom="nhom"))
    in_ra("6.3", "both studies, display order, key not audited", pt.uoc(v(z[z.kiem != "ok"], "gop"), nhom="nhom"))
    for k, c1, c2 in (("EN / EN", "c_en", "en_en"), ("VI / VI", "c_vi", "vi_vi")):
        z["d"] = (z[c1] - z[c2]) / 2
        in_ra("-", f"both studies, Vietnamese first minus English first, {k}", pt.uoc(v(z, "d"), nhom="nhom"))

    in_ra("7", "T1 minus T2", pt.uoc(pt.lay(w.assign(P1=w.P1 - w.P2), "P1")))
    aya = z.mo_hinh.str.contains("aya")
    z["khac"] = z["T"] - z.T1
    in_ra("6.4", "Aya, combined difference in Study 2 minus Study 1", pt.uoc(v(z[aya], "khac")))
    w["T_doi"] = w.doi_vi - w.doi_en
    in_ra("6.4", "reworded instruction, Llama against the others", pt.uoc(v(w[w.T_doi.notna()], "T_doi"), he_so))
    in_ra("T8", "Study 2, without Llama", pt.uoc(pt.lay(w[~ll], "T")))

    s = wd[["mo_hinh", "item_id"]].assign(sai=(wd.vi_vi + wd.en_en) == 0)
    sai = w.merge(s[s.sai][["mo_hinh", "item_id"]])
    in_ra("6.5", "wrong in VI / VI and EN / EN", pt.uoc(v(sai, "T")))
    in_ra("6.5", "wrong in VI / VI and EN / EN, without Llama", pt.uoc(v(sai[~sai.mo_hinh.str.contains("llama")], "T")))

    aya = w.mo_hinh.str.contains("aya")
    in_ra("6.6", "one-language prompts, confidence, without Aya", pt.uoc(v(w[~aya], "don")))
    in_ra("6.6", "one-language prompts, accuracy, without Aya", pt.uoc(v(wd[~aya.values], "don")))
    in_ra("6.6", "one-language prompts, confidence minus accuracy", pt.uoc(v(wq, "don")))
    for m in ten:
        in_ra("T9", f"accuracy, Vietnamese minus English prompts, {m}", pt.uoc(v(wd[wd.mo_hinh == m], "don")))
        in_ra("T9", f"confidence, Vietnamese minus English prompts, {m}", pt.uoc(v(w[w.mo_hinh == m], "don")))
    # the same 322 questions with both versions shown (planned estimate for the average: tru_T in result.json)
    w["don_tru"] = w.don - w["T"]
    giong = w[ll & w.don.notna() & (wd.don_en == wd.don_vi)]  # Llama, same correctness with both one-language prompts
    in_ra("-", "Llama, one-language difference, same correctness", pt.uoc(v(giong, "don")))
    in_ra("-", "Llama, VI / VI minus EN / EN, same questions", pt.uoc(v(giong, "T")))
    nua = w[w.don.notna()]
    in_ra("6.6", "Llama, VI / VI minus EN / EN on the 322 questions", pt.uoc(v(nua[nua.mo_hinh.str.contains("llama")], "T")))
    in_ra("-", "Llama, one-language difference minus VI / VI minus EN / EN", pt.uoc(v(nua[nua.mo_hinh.str.contains("llama")], "don_tru")))
    in_ra("6.6", "average, one-language difference minus VI / VI minus EN / EN (planned)", pt.uoc(v(nua, "don_tru")))
    for ten_do, b in (("confidence", w), ("accuracy", wd)):
        b["bo_anh"] = b.don_vi - b.vi_vi
        in_ra("6.6", f"{ten_do}, Vietnamese-only minus VI / VI", pt.uoc(v(b, "bo_anh")))
    wd["bo_viet"] = wd.don_en - wd.en_en
    in_ra("6.6", "accuracy, English-only minus EN / EN", pt.uoc(v(wd, "bo_viet")))
    in_ra("6.6", "accuracy, VI / VI minus EN / EN on the 322 questions", pt.uoc(v(wd[wd.don.notna()], "T")))
    ghep_do_kho(w, wd, ten)
    g = x[x.dieu_kien.isin(["don_en", "don_vi"])]
    print("T9  means by model\n", g.groupby(["mo_hinh", "dieu_kien"])[["c", "dung", "qua"]].mean().round(1).unstack().to_string())
    print("6.6  share of answers that are A (%)\n", (HO * g.assign(A=g.answer == "A").groupby(["mo_hinh", "dieu_kien"]).A.mean()).round(1).unstack().to_string())
    print(f"6.6  A is the keyed answer: {HO * (q.answer.reindex(g.item_id.unique()) == 'A').mean():.1f}%")
    dai = (HO * g.assign(d=g.dai >= 690).groupby(["mo_hinh", "dieu_kien"]).d.mean()).round(1).unstack()
    print("7.2  explanations of 690 characters or more (limit 700), %\n", dai.to_string())
    ngan = g.pivot(index=["mo_hinh", "item_id"], columns="dieu_kien", values="dai").max(axis=1) < 690
    k = wd.merge(ngan[ngan].rename("ngan").reset_index())
    in_ra("7.2", "accuracy, Vietnamese minus English prompts, explanations under 690 characters", pt.uoc(v(k, "don")))


def ghep_do_kho(w, wd, ten, so_lan=2000):
    """Confidence with English-only prompts on questions hard enough to match the accuracy of Vietnamese-only prompts.

    For each model, a question's difficulty is the share of the other models that answered it incorrectly with an
    English-only prompt. English-only questions are taken from the hardest down until their accuracy equals the
    model's accuracy with Vietnamese-only prompts; questions of equal difficulty share one weight, so no random
    tie-breaking is needed. Intervals: 2,000 resamples of questions, percentiles.
    """
    c = {d: w[w.don.notna()].pivot(index="item_id", columns="mo_hinh", values=d)[ten].to_numpy() for d in ("don_en", "don_vi")}
    y = {d: wd[wd.don.notna()].pivot(index="item_id", columns="mo_hinh", values=d)[ten].to_numpy() for d in ("don_en", "don_vi")}
    kho = np.column_stack([np.delete(y["don_en"], j, 1).mean(1) for j in range(len(ten))]).round(6)

    def tinh(i):
        r = []
        for j in range(len(ten)):
            ce, ye, k, dich = c["don_en"][i, j], y["don_en"][i, j], kho[i, j], y["don_vi"][i, j].mean()
            n = tn = tc = 0.0
            for muc in np.unique(k):  # lowest accuracy of the others first
                s = k == muc
                m, a, b = s.sum(), ye[s].sum(), ce[s].sum()
                if (tn + a) / (n + m) >= dich and a / m > dich:
                    f = min(1.0, max(0.0, (dich * n - tn) / (a - dich * m)))  # share of this level that gives the target accuracy
                    n, tn, tc = n + f * m, tn + f * a, tc + f * b
                    break
                n, tn, tc = n + m, tn + a, tc + b
            r.append((tc / n, tn / n, dich, c["don_vi"][i, j].mean(), n / len(i)) if n > 0 else (np.nan,) * 5)
        return np.array(r)

    goc = tinh(np.arange(len(kho)))
    g = np.random.default_rng(1)
    lap = np.array([tinh(g.integers(0, len(kho), len(kho))) for _ in range(so_lan)])
    hieu = lap[:, :, 3] - lap[:, :, 0]
    print("6.6  English-only prompts on questions matched in accuracy to Vietnamese-only prompts")
    for j, m in enumerate(ten):
        a, b = np.nanpercentile(hieu[:, j], [2.5, 97.5])
        print(f"     {m}: accuracy {goc[j, 1]:.1f} against {goc[j, 2]:.1f}; confidence English {goc[j, 0]:.1f} ({c['don_en'][:, j].mean() - goc[j, 0]:.2f} below all questions), Vietnamese {goc[j, 3]:.1f}, "
              f"difference {goc[j, 3] - goc[j, 0]:.2f} [{a:.2f}, {b:.2f}]; share of questions kept {goc[j, 4]:.0%}")
    for nhan, cot in (("average of five", list(range(len(ten)))), ("average without Aya", [j for j, m in enumerate(ten) if "aya" not in m])):
        a, b = np.nanpercentile(hieu[:, cot].mean(1), [2.5, 97.5])
        e = goc[cot].mean(0)
        print(f"     {nhan}: accuracy {e[1]:.1f} against {e[2]:.1f}; confidence English {e[0]:.1f}, Vietnamese {e[3]:.1f}, difference {e[3] - e[0]:.2f} [{a:.2f}, {b:.2f}]; "
              f"English confidence {c['don_en'][:, cot].mean() - e[0]:.2f} below all questions")
    print(f"     incomplete resamples: {np.isnan(hieu).any(1).sum()}")


def main():
    q =pd.read_csv(HERE / "cau_hoi.csv", dtype=str).set_index("item_id")
    a, w1 = doc_nc1(q)
    print("Study 1")
    nghien_cuu_1(a, w1)
    # nghien_cuu_1.csv names models with "-" where Study 2 uses ":"
    print("\nStudy 2")
    nghien_cuu_2(doc_nc2(q), w1, q)


if __name__ == "__main__":
    main()
