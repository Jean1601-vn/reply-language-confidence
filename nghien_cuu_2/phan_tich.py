"""Phan tich nghien cuu 2. Moi so sanh va quy tac duoi day dinh truoc phan chinh.

  python phan_tich.py thu      kiem tra ky thuat: du cau tra loi, dung ngon ngu; KHONG in chenh lech do tu tin
  python phan_tich.py chinh    phan tich chinh, chi chay khi da khoa va da dong phan thu cau tra loi (dong.json)

Do tu tin c = 100 * xac suat cua dap an da chon / tong bon xac suat, moi cau tra loi, khong loc dung sai.
Bon kiem dinh chinh (trung binh cac mo hinh, trong so bang nhau, sai so gom cum theo cau, Holm):
  P1 YEU CAU ngon ngu tra loi   [(vi_vi + en_vi) - (vi_en + en_en)] / 2
  P2 ngon ngu cua cau lenh      [(vi_vi + vi_en) - (en_vi + en_en)] / 2
  P3 thu tu hien                T khi ban Viet truoc - T khi ban Anh truoc, voi T = vi_vi - en_en
                                duong: chenh lech di theo thu tu hien nhu nghien cuu 1; am: di theo nhom cau
  P4 Llama khac nhom            T cua Llama - trung binh T cua cac mo hinh con lai
P1, P2 chi duoc goi la tac dong cua ngon ngu khi tap cau tra loi dung ngon ngu o ca bon dieu kien cho cung ket luan.
"""
import json, pathlib, re, sys, unicodedata
import numpy as np, pandas as pd
from scipy import stats
import chay as ch

HERE, CFG = ch.HERE, ch.CFG
CO_DAU = set("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
CHINH = ["en_en", "vi_vi", "en_vi", "vi_en"]


def dung_ngon_ngu(s, lang):
    """Giong nghien cuu 1."""
    s = unicodedata.normalize("NFC", s)
    if any(c.isalpha() and not unicodedata.name(c, "").startswith(("LATIN", "GREEK", "MICRO", "FEMININE", "MASCULINE")) for c in s): return False
    for c in [c for c in re.split(r"(?<=[.!?])\s+", s) if len(c.split()) >= 6] or [s]:
        chu = [x for x in c.lower() if x.isalpha()]
        if (bool(chu) and sum(x in CO_DAU for x in chu) / len(chu) >= .08) != (lang == "vi"): return False
    return True


def doc(phan):
    q = pd.read_csv(HERE / "cau_hoi.csv", dtype=str).set_index("item_id"); x = []
    for f in sorted((HERE / "tra_loi").glob(f"{phan}_*.jsonl")):
        for l in open(f, encoding="utf-8"):
            try: x.append(json.loads(l))
            except ValueError: pass
    if {y["thiet_ke"] for y in x} - {ch.MA}: raise SystemExit("DUNG: co cau tra loi cua ban thiet ke khac")
    x = pd.DataFrame(x); x = x[x.ok == True].drop_duplicates(["mo_hinh", "item_id", "dieu_kien"], keep="first").copy()
    x["c"] = [100 * p[a] / sum(p.values()) for p, a in zip(x.chance, x.answer)]
    x["dung"] = 100. * (x.answer.values == q.answer.reindex(x.item_id).values); x["qua"] = x.c - x.dung
    x["tho"] = [p[a] for p, a in zip(x.chance, x.answer)]; x["cao"] = 100. * (x.c >= 90); x["dai"] = x.explanation.str.len().astype(float)
    x["tieng"] = [float(dung_ngon_ngu(s, d[-2:])) for s, d in zip(x.explanation, x.dieu_kien)]
    x["kiem"] = q.kiem_dap_an.reindex(x.item_id).values
    return x


def uoc(d, he_so=None, nhom=None):
    """Tong co trong so cua trung binh theo mo hinh (mac dinh: trung binh deu), hoac hieu hai nhom cau; SE gom cum theo cau."""
    d = d[d.v.notna()]; ms = sorted(d.mo_hinh.unique()); he_so = he_so or {m: 1 / len(ms) for m in ms}
    u, e = np.zeros(len(d)), 0.
    for m in ms:
        for muc, dau in ([(None, 1)] if nhom is None else [("vi", 1), ("en", -1)]):
            k = ((d.mo_hinh == m) & (True if muc is None else d[nhom] == muc)).to_numpy()
            if k.sum() < 2: return None
            mu = d.v.to_numpy()[k].mean(); e += dau * he_so[m] * mu; u[k] = dau * he_so[m] * (d.v.to_numpy()[k] - mu) / k.sum()
    s = pd.Series(u).groupby(d.item_id.to_numpy()).sum(); G = len(s); se = float(np.sqrt((s ** 2).sum() * G / (G - 1))); t = lambda p: stats.t.ppf(p, G - 1) * se
    return dict(uoc=float(e), se=se, p=float(2 * stats.t.sf(abs(e / se), G - 1)) if se > 0 else 1., kc95=[float(e - t(.975)), float(e + t(.975))],
                kc90=[float(e - t(.95)), float(e + t(.95))], n=int(len(d)), so_cau=G)


def holm(p):
    k = sorted(p, key=p.get); r, m = {}, 0
    for i, a in enumerate(k): m = max(m, min(1, (len(k) - i) * p[a])); r[a] = m
    return r


def bang(x, cot="c"):
    w = x.pivot(index=["mo_hinh", "item_id"], columns="dieu_kien", values=cot).astype(float).reindex(columns=ch.DU + ch.NUA)
    w["P1"] = (w.vi_vi + w.en_vi - w.vi_en - w.en_en) / 2; w["P2"] = (w.vi_vi + w.vi_en - w.en_vi - w.en_en) / 2
    w["T"] = w.vi_vi - w.en_en; w["tuong_tac"] = w.vi_vi - w.vi_en - w.en_vi + w.en_en
    w["don"] = w.don_vi - w.don_en; w["d_en"], w["d_vi"] = w.doi_en - w.en_en, w.doi_vi - w.vi_vi; w["dien_dat"] = (w.d_en + w.d_vi) / 2
    w["l_en"], w["l_vi"] = w.lap_en - w.en_en, w.lap_vi - w.vi_vi; w["lap"] = (w.l_en + w.l_vi) / 2; w["don_tru_T"] = w.don - w["T"]
    for k, i, j in (("lon_doi", "d_en", "d_vi"), ("lon_lap", "l_en", "l_vi")): w[k] = (w[i].abs() + w[j].abs()) / 2
    w["lon_T"] = w["T"].abs().where(w.d_en.notna()); w["lon_T_tru_doi"], w["lon_T_tru_lap"] = w.lon_T - w.lon_doi, w.lon_T - w.lon_lap
    w = w.reset_index(); w["truoc"] = w.item_id.map(x.drop_duplicates("item_id").set_index("item_id").hien_truoc); return w


def lay(w, c): return w.assign(v=w[c].where(w[CHINH].notna().all(axis=1)) if c in ("P1", "P2", "T", "tuong_tac") else w[c])


def wald(d):
    """Kiem dinh cac mo hinh co cung chenh lech."""
    g = d[d.v.notna()].pivot(index="item_id", columns="mo_hinh", values="v"); k, G = g.shape[1], len(g); mu = g.mean().to_numpy()
    I = ((g - g.mean()) / g.notna().sum()).fillna(0).to_numpy(); C = np.eye(k)[:-1] - np.eye(k)[-1]; e = C @ mu
    W = float(e @ np.linalg.solve(C @ (I.T @ I * G / (G - 1)) @ C.T, e)); return dict(wald=W, bac=k - 1, p=float(stats.chi2.sf(W, k - 1)))


def ket_hop_nc1(w):
    """Gop voi nghien cuu 1 (thu tu hien nguoc lai tren cung cau) de tach tac dong cua thu tu hien khoi khac biet giua hai nhom cau."""
    a = pd.read_csv(HERE / "nghien_cuu_1.csv"); a["c"] = [100 * r["p_" + r.answer] / sum(r["p_" + k] for k in "ABCD") for _, r in a.iterrows()]
    t = a.pivot(index=["model", "item_id"], columns="reply_language", values="c"); t = (t.vi - t.en).rename("T1").reset_index().rename(columns={"model": "ten"})
    z = lay(w, "T").assign(ten=w.mo_hinh.str.replace(":", "-")).merge(t, on=["ten", "item_id"]); z["nhom"] = np.where(z.truoc == "en", "vi", "en")     # vi: cau hien ban Viet truoc o nghien cuu 1
    return dict(thu_tu_hien=uoc(z.assign(v=(z.T1 - z.v) / 2), nhom="nhom"), nhom_cau=uoc(z.assign(v=(z.T1 + z.v) / 2), nhom="nhom"))


def auroc(x):
    """Hieu AUROC vi_vi - en_en, trung binh cac mo hinh; SE tu 500 lan lay mau lai theo cau."""
    x = x[x.dieu_kien.isin(["vi_vi", "en_en"])]; ids = np.array(sorted(x.item_id.unique())); vt = {k: i for i, k in enumerate(ids)}
    D = [(1 if d == "vi_vi" else -1, g.item_id.map(vt).to_numpy(), g.c.to_numpy(), g.dung.to_numpy() > 0) for (_, d), g in x.groupby(["mo_hinh", "dieu_kien"])]; M = x.mo_hinh.nunique()
    def tinh(f):
        e = 0.
        for dau, i, c, y in D:
            k = np.repeat(np.arange(len(i)), f[i]); n1 = y[k].sum(); n0 = len(k) - n1
            e += dau * (stats.rankdata(c[k])[y[k]].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) / M
        return e
    g = np.random.default_rng(1); n = len(ids); b = [tinh(np.bincount(g.integers(0, n, n), minlength=n)) for _ in range(500)]; e = tinh(np.ones(n, int)); se = float(np.std(b, ddof=1))
    return dict(uoc=float(e), se=se, kc95=[float(e - 1.96 * se), float(e + 1.96 * se)])


def nhan(h, p):
    g = CFG["nguong_diem"]; nho = -g < h["kc90"][0] and h["kc90"][1] < g
    return ("CO KHAC BIET" + (", nho hon %g diem" % g if nho else "")) if p < CFG["alpha"] else ("TUONG DUONG trong +-%g diem" % g if nho else "CHUA RO")


def phan_tich(x, q_n):
    ky, loi = kiem(x, q_n); giu = [m for m in ky if m not in loi]
    r = dict(ky_thuat=ky, bi_loai=loi, mo_hinh=giu)
    if len(giu) < CFG["min_mo_hinh"]: r["dung"] = "khong du mo hinh, khong uoc luong"; return r
    x = x[x.mo_hinh.isin(giu)]; w = bang(x); L = CFG["mo_hinh_tach_rieng"]
    c = dict(P1=uoc(lay(w, "P1")), P2=uoc(lay(w, "P2")), P3=uoc(lay(w, "T"), nhom="truoc"))
    if L in giu: c["P4"] = uoc(lay(w, "T"), {m: 1. if m == L else -1 / (len(giu) - 1) for m in giu})
    h = holm({k: v["p"] for k, v in c.items()})
    for k in c: c[k]["p_holm"] = h[k]
    for k in ("P3", "P4"):
        if k in c: c[k]["ket_luan"] = "CHUA RO" if h[k] >= CFG["alpha"] else "CO KHAC BIET" if k == "P4" else "DI THEO THU TU HIEN (lap lai nghien cuu 1)" if c[k]["uoc"] > 0 else "DI THEO NHOM CAU (nguoc nghien cuu 1)"
    r["chinh"] = c
    sai = w.merge(x[x.dieu_kien.isin(CHINH)].groupby(["mo_hinh", "item_id"]).dung.agg(["max", "size"]).reset_index()); sai = sai[(sai["max"] == 0) & (sai["size"] == 4)]
    dt = x[x.dieu_kien.isin(CHINH)].groupby(["mo_hinh", "item_id"]).tieng.min().reset_index(); dt = w.merge(dt[dt.tieng == 1][["mo_hinh", "item_id"]])
    for k in ("P1", "P2"):
        z = uoc(lay(dt, k)); c[k]["ket_luan"] = nhan(c[k], h[k]); c[k]["khac_giua_mo_hinh"] = wald(lay(w, k)); c[k]["tap_dung_ngon_ngu"] = z
        c[k]["xac_nhan"] = bool(h[k] < CFG["alpha"] and z and z["uoc"] * c[k]["uoc"] > 0 and z["p"] < CFG["alpha"])
        if h[k] < CFG["alpha"] and not c[k]["xac_nhan"]: c[k]["ket_luan"] += "; KHONG xac nhan o tap dung ngon ngu"
        if c[k]["khac_giua_mo_hinh"]["p"] < CFG["alpha"]: c[k]["ket_luan"] += "; CAC MO HINH KHAC NHAU, xem tung mo hinh"
    ok = w[w.item_id.isin(x[x.kiem == "ok"].item_id)]; wd, wq = bang(x, "dung"), bang(x, "qua"); p = {}
    for t, d in (("sai_ca_bon", sai), ("dung_ngon_ngu_ca_bon", dt), ("dap_an_da_kiem", ok), ("ty_le_dung", wd), ("tu_tin_tru_dung", wq),
                 ("ty_le_tu_tin_tu_90", bang(x, "cao")), ("xac_suat_chua_quy_ve_100", bang(x, "tho")), ("do_dai_giai_thich", bang(x, "dai"))):
        p[t] = {k: uoc(lay(d, k)) for k in ("P1", "P2", "T")}
    p["tuong_tac"] = uoc(lay(w, "tuong_tac")); p["T"] = uoc(lay(w, "T")); p["mot_ngon_ngu"] = {"tu_tin": uoc(lay(w, "don")), "ty_le_dung": uoc(lay(wd, "don"))}
    p["theo_thu_tu"] = {t: uoc(lay(w[w.truoc == t], "T")) for t in ("vi", "en")}
    p["mot_ngon_ngu"]["tru_T"] = uoc(lay(w, "don_tru_T")); p["khac_giua_mo_hinh_T"] = wald(lay(w, "T")); p["auroc_T"] = auroc(x)
    p["P3_tach"] = {k: uoc(lay(w, k), nhom="truoc") for k in ("P1", "P2")}; p["thu_tu_gop_nghien_cuu_1"] = ket_hop_nc1(w)
    if L in giu: p["P4_tach"] = {k: uoc(lay(w, k), {m: 1. if m == L else -1 / (len(giu) - 1) for m in giu}) for k in ("P1", "P2")}
    MOC = ("dien_dat", "lap", "lon_T", "lon_doi", "lon_lap", "lon_T_tru_doi", "lon_T_tru_lap")
    p["moc_nhieu"] = {k: dict(chung=uoc(lay(w, k)), **{m: uoc(lay(w[w.mo_hinh == m], k)) for m in giu}) for k in MOC}
    p["tung_mo_hinh"] = {k: {m: uoc(lay(w[w.mo_hinh == m], k)) for m in giu} for k in ("P1", "P2", "T", "don")}
    for k, v in p["tung_mo_hinh"].items():
        a = holm({m: z["p"] for m, z in v.items()})
        for m in v: v[m]["p_holm"] = a[m]
    p["bo_tung_mo_hinh"] = {k: {m: uoc(lay(w[w.mo_hinh != m], k)) for m in giu} for k in ("P1", "P2")}
    r["phu"] = p
    r["trung_binh"] = {c: x.groupby(["mo_hinh", "dieu_kien"])[c].mean().unstack().round(2).to_dict("index") for c in ("c", "dung")}
    return r


def kiem(x, q_n):
    ky, loi = {}, {}                                        # q_n: so cau can co o tung dieu kien
    for m in CFG["mo_hinh"]:
        a = x[x.mo_hinh == m]; ky[m] = {d: dict(du=round(float((a.dieu_kien == d).sum() / q_n[d]), 4), dung_tieng=round(float(a[a.dieu_kien == d].tieng.mean()), 4) if (a.dieu_kien == d).any() else 0.) for d in q_n}
        l = [f"{d}: thieu cau tra loi" for d in CHINH if ky[m][d]["du"] < CFG["min_tra_loi_du"]] + [f"{d}: sai ngon ngu" for d in CHINH if ky[m][d]["dung_tieng"] < CFG["min_dung_ngon_ngu"]]
        if l: loi[m] = l
    return ky, loi


def so_viec(phan):
    n = {}
    for _, ds in ch.viec(phan):
        for d in ds: n[d] = n.get(d, 0) + 1
    return n


def main():
    phan = sys.argv[1] if len(sys.argv) > 1 else ""
    if phan not in ("thu", "chinh"): raise SystemExit(__doc__)
    if phan == "chinh":
        ch.kiem_khoa()
        if not (HERE / "dong.json").exists(): raise SystemExit("DUNG: chua dong phan thu cau tra loi (python chay.py dong). Khong xem ket qua giua chung.")
        for f, h in json.loads((HERE / "dong.json").read_text())["ma_bam"].items():
            if ch.bam("tra_loi/" + f) != h: raise SystemExit(f"DUNG: {f} da doi sau khi dong")
    x = doc(phan)
    if phan == "thu":
        ky, loi = kiem(x, so_viec("thu"))
        for m, v in ky.items(): print(m, {d: f"du {z['du']:.0%}, dung tieng {z['dung_tieng']:.0%}" for d, z in v.items()})
        print("Khong dat nguong o phan thu:", loi or "khong co"); return
    r = phan_tich(x, so_viec("chinh")); o = HERE / "ket_qua"; o.mkdir(exist_ok=True)
    (o / "result.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    x.drop(columns=["goc", "token"], errors="ignore").to_csv(o / "cau_tra_loi_day_du.csv", index=False)
    print("Bi loai:", r["bi_loai"] or "khong")
    for k, v in r.get("chinh", {}).items(): print(f"{k}: {v['uoc']:.2f} [{v['kc95'][0]:.2f}; {v['kc95'][1]:.2f}] p Holm {v['p_holm']:.4f} | {v['ket_luan']}")


if __name__ == "__main__":
    main()
