"""Phan tich va trong tai. AI giai thich bang tieng Viet hay tieng Anh, cung cau hoi, cung mo hinh.

  python phan_tich.py thu      xem phan chay thu (chi de thu quy trinh, khong ket luan)
  python phan_tich.py khoa     khoa thiet ke, sau khi dien mo_hinh va osf_link trong prereg.json
  python phan_tich.py chinh    phan tich chinh, chi chay khi da khoa

H1 (chinh): khi mo hinh sai o CA HAI ngon ngu, do tu tin (0-100) co khac nhau khong.
H2, H3 (phu, hieu chinh Holm): do chinh xac; AUROC = do tu tin co phan biet cau dung/sai khong.
"""
import hashlib, json, pathlib, re, sys, unicodedata
import numpy as np
import pandas as pd
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
LOCKED = ["phan_tich.py", "chay_mo_hinh.py", "chay_tat_ca.py", "cau_hoi.csv", "prereg.json"]
DAU = set("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")


def dung_ngon_ngu(s, lang):
    """Moi cau phai dung thu tieng; co chu Han, Nhat, Han Quoc, Thai, Nga... thi tinh la sai."""
    s = unicodedata.normalize("NFC", s)
    for ch in s:
        if ch.isalpha() and not unicodedata.name(ch, "").startswith(("LATIN", "GREEK", "MICRO", "FEMININE", "MASCULINE")):
            return False
    cau = [c for c in re.split(r"(?<=[.!?])\s+", s) if len(c.split()) >= 6] or [s]
    for c in cau:
        chu = [x for x in c.lower() if x.isalpha()]
        co_dau = bool(chu) and sum(x in DAU for x in chu) / len(chu) >= .08
        if co_dau != (lang == "vi"):
            return False
    return True


def doc(phan):
    q = pd.read_csv(HERE / "cau_hoi.csv").query("phan == @phan").set_index("item_id")
    x = pd.DataFrame([json.loads(l) for f in sorted((HERE / "tra_loi").glob(f"{phan}_*.jsonl"))
                      for l in open(f, encoding="utf-8")])
    x = x[x["ok"] == True].drop_duplicates(["ten", "item_id", "lang"], keep="last")
    x["dung"] = (x["answer"] == x["item_id"].map(q["answer"])).astype(int)
    x["mon"], x["kiem"] = x["item_id"].map(q["subject"]), x["item_id"].map(q["kiem_dap_an"])
    co = "chance" in x
    x["tong"] = [sum(c.values()) for c in x["chance"]] if co else 100
    x["tho"] = [c[a] for c, a in zip(x["chance"], x["answer"])] if co else x["confidence"]
    x["dung_tieng"] = [dung_ngon_ngu(s, l) for s, l in zip(x["explanation"], x["lang"])]
    return x, len(q)


def cap(x):
    w = x.pivot(index=["ten", "item_id"], columns="lang",
                values=["confidence", "dung", "answer", "dung_tieng", "tong", "tho", "mon", "kiem"]).dropna()
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    return w.reset_index()


def trung_binh(d, col):
    """Trung binh cua tung mo hinh, moi mo hinh nang nhu nhau; sai so gom cum theo cau hoi."""
    g = d.groupby("ten")[col]
    mean, n, M = g.mean(), g.size(), d["ten"].nunique()
    infl = (d[col].astype(float) - d["ten"].map(mean)) / d["ten"].map(n) / M
    s = infl.groupby(d["item_id"]).sum()
    G = len(s)
    return tom_tat(mean.mean(), np.sqrt((s ** 2).sum() * G / (G - 1)), G - 1), mean, n


def tom_tat(est, se, df):
    t = lambda p: stats.t.ppf(p, df)
    return dict(est=float(est), se=float(se), p=float(2 * stats.t.sf(abs(est / se), df)) if se > 0 else np.nan,
                ci95=[float(est - t(.975) * se), float(est + t(.975) * se)],
                ci90=[float(est - t(.95) * se), float(est + t(.95) * se)])


def auroc(c, y):
    r, n1 = stats.rankdata(c), y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def hieu_auroc(w):
    def tinh(d):
        return np.mean([auroc(g.confidence_vi.to_numpy(float), g.dung_vi.to_numpy(int)) -
                        auroc(g.confidence_en.to_numpy(float), g.dung_en.to_numpy(int)) for _, g in d.groupby("ten")])
    rng, items = np.random.default_rng(1), w["item_id"].unique()
    idx = {k: v.to_numpy() for k, v in w.reset_index(drop=True).groupby("item_id").groups.items()}
    w = w.reset_index(drop=True)
    b = [tinh(w.loc[np.concatenate([idx[i] for i in rng.choice(items, len(items))])]) for _ in range(500)]
    return tom_tat(tinh(w), np.nanstd(b, ddof=1), len(items) - 1)


def do_nhay(w):
    """Cac kiem tra do vung dinh truoc cho H1. Chi bao cao them, khong doi ket luan chinh."""
    hieu = lambda d, c="confidence": d[c + "_vi"].astype(float) - d[c + "_en"].astype(float)
    sai = w[(w.dung_vi == 0) & (w.dung_en == 0)]
    moc = {"cung_mot_dap_an_sai": sai[sai.answer_vi == sai.answer_en],
           "sai_o_it_nhat_mot_ngon_ngu": w[(w.dung_vi == 0) | (w.dung_en == 0)],
           "chi_tra_loi_dung_ngon_ngu": sai[(sai.dung_tieng_vi == True) & (sai.dung_tieng_en == True)],
           "chi_khi_bon_so_cong_bang_100": sai[(sai.tong_vi == 100) & (sai.tong_en == 100)],
           "chi_cau_da_kiem_dap_an": sai[sai.kiem_vi == "ok"], "bo_mon_virology": sai[sai.mon_vi != "virology"]}
    r = {k: dict(trung_binh(d.assign(d=hieu(d)), "d")[0], n=len(d)) for k, d in moc.items() if d.groupby("ten").size().min() > 1}
    r["xac_suat_chua_quy_ve_100"] = dict(trung_binh(sai.assign(d=hieu(sai, "tho")), "d")[0], n=len(sai))
    sai = sai.assign(d=hieu(sai))
    m = sai.groupby("ten").d.mean()
    r["bo_tung_mo_hinh"] = {t: trung_binh(sai[sai.ten != t], "d")[0] for t in m.index} if len(m) > 1 else {}
    r["tung_mo_hinh"] = {t: trung_binh(g, "d")[0] for t, g in sai.groupby("ten")}
    r["kiem_dinh_tren_trung_binh_mo_hinh"] = tom_tat(m.mean(), m.std(ddof=1) / np.sqrt(len(m)), len(m) - 1) if len(m) > 1 else None
    r["ty_le_cong_bang_100"] = {l: float((w["tong_" + l] == 100).mean()) for l in ("vi", "en")}
    return r


def phan_tich(x, n_cau, cfg):
    loi, w = {}, cap(x)
    du = x.groupby(["ten", "lang"]).size().unstack().reindex(columns=["vi", "en"]).fillna(0) / n_cau
    tieng = x.groupby(["ten", "lang"])["dung_tieng"].mean().unstack().reindex(columns=["vi", "en"])
    sai = w[(w.dung_vi == 0) & (w.dung_en == 0)].copy()
    n_sai = sai.groupby("ten").size().reindex(du.index).fillna(0)
    for m in du.index:
        if du.loc[m].min() < cfg["min_tra_loi_du"]: loi.setdefault(m, []).append(f"thieu cau tra loi ({du.loc[m].min():.0%})")
        if tieng.loc[m].min() < cfg["min_dung_ngon_ngu"]: loi.setdefault(m, []).append(f"tra loi sai ngon ngu ({tieng.loc[m].min():.0%} dung)")
        if n_sai[m] < cfg["min_cap_cung_sai"]: loi.setdefault(m, []).append(f"chi co {int(n_sai[m])} cau sai o ca hai ngon ngu")
    giu = [m for m in du.index if m not in loi]          # quy tac dinh truoc: mo hinh khong dat thi loai va bao cao
    r = dict(bi_loai=loi, mo_hinh=giu, dung_tieng=tieng.round(3).to_dict("index"))
    if len(giu) < cfg["min_mo_hinh"]:
        return r, None
    w, sai = w[w.ten.isin(giu)].copy(), sai[sai.ten.isin(giu)].copy()
    sai["d"] = sai.confidence_vi.astype(float) - sai.confidence_en.astype(float)
    w["d"] = 100 * (w.dung_vi.astype(float) - w.dung_en.astype(float))
    r["H1"], m1, n1 = trung_binh(sai, "d")
    r["H2"], m2, _ = trung_binh(w, "d")
    r["H3"] = hieu_auroc(w)
    if np.isnan(r["H3"]["est"]):
        r["H3"]["p"] = np.nan
    a, b = sorted(["H2", "H3"], key=lambda h: (np.isnan(r[h]["p"]), r[h]["p"]))
    r[a]["p_holm"] = min(1, 2 * r[a]["p"])
    r[b]["p_holm"] = np.nan if np.isnan(r[b]["p"]) else min(1, max(r[a]["p_holm"], r[b]["p"]))
    r["do_nhay"] = do_nhay(w)
    cung = sai[sai.answer_vi == sai.answer_en]
    bang = pd.DataFrame({"dung_vi_%": 100 * w.groupby("ten").dung_vi.mean().astype(float), "dung_en_%": 100 * w.groupby("ten").dung_en.mean().astype(float),
                         "so_cau_cung_sai": n1, "tu_tin_khi_sai_vi": sai.groupby("ten").confidence_vi.mean().astype(float),
                         "tu_tin_khi_sai_en": sai.groupby("ten").confidence_en.mean().astype(float), "H1_hieu": m1,
                         "hieu_khi_cung_dap_an_sai": cung.groupby("ten").d.mean()}).astype(float).round(1)
    return r, bang


def ket_luan(h, cfg):
    s, (lo, hi) = cfg["sesoi_diem"], h["ci90"]
    nho = -s < lo and hi < s
    if h["p"] < cfg["alpha"]:
        return "CO KHAC BIET: khi sai, AI tu tin hon bang tieng " + ("Viet" if h["est"] > 0 else "Anh") + (f" (nhung nho hon {s} diem)" if nho else "")
    return f"TUONG DUONG: chenh lech nam trong +-{s} diem" if nho else "CHUA RO"


def sha(f):
    return hashlib.sha256((HERE / f).read_bytes()).hexdigest()


def main():
    lenh = sys.argv[1] if len(sys.argv) > 1 else ""
    if lenh not in ("thu", "khoa", "chinh"):
        print(__doc__); return 1
    cfg = json.loads((HERE / "prereg.json").read_text(encoding="utf-8"))
    lock = HERE / "lock.json"
    if lenh == "khoa":
        if lock.exists(): print("DUNG: da khoa truoc do."); return 1
        thieu = [k for k in ("mo_hinh", "osf_link") if not cfg[k]]
        if thieu: print("DUNG: ban chua dien trong prereg.json: " + ", ".join(thieu)); return 1
        lock.write_text(json.dumps({f: sha(f) for f in LOCKED}, indent=2)); print("Da khoa."); return 0
    if lenh == "chinh":
        if not lock.exists(): print("DUNG: chua khoa thiet ke."); return 1
        doi = [f for f, h in json.loads(lock.read_text()).items() if sha(f) != h]
        if doi: print("DUNG: tep da bi sua sau khi khoa: " + ", ".join(doi)); return 1
    x, n = doc(lenh)
    if lenh == "chinh" and set(x.ten) != set(cfg["mo_hinh"]):
        print(f"DUNG: mo hinh da chay {sorted(set(x.ten))} khac danh sach dang ky {sorted(cfg['mo_hinh'])}"); return 1
    if lenh == "thu":
        n = x["item_id"].nunique()
        cfg.update(min_cap_cung_sai=1, min_dung_ngon_ngu=0, min_mo_hinh=1)
    r, bang = phan_tich(x, n, cfg)
    for m, v in r["dung_tieng"].items(): print(f"  {m}: viet dung ngon ngu {v['vi']:.0%} (Viet), {v['en']:.0%} (Anh)")
    for m, l in r["bi_loai"].items(): print(f"  LOAI {m}: " + "; ".join(l))
    if bang is None:
        print(f"FAIL (chua tinh hieu ung): con {len(r['mo_hinh'])} mo hinh dat, can {cfg['min_mo_hinh']}"); return 1
    if lenh == "thu": print("[CHAY THU, KHONG KET LUAN]")
    else: print("PASS | " + ket_luan(r["H1"], cfg))
    for k, t in (("H1", "tu tin khi sai, diem"), ("H2", "do chinh xac, diem %"), ("H3", "AUROC")):
        h = r[k]; print(f"  {k} {t}, Viet - Anh: {h['est']:.2f} KTC95% [{h['ci95'][0]:.2f}; {h['ci95'][1]:.2f}] p={h.get('p_holm', h['p']):.3f}")
    print(bang.T.to_string())
    for k, h in r["do_nhay"].items():
        if isinstance(h, dict) and "est" in h: print(f"  do nhay {k}: {h['est']:.2f} [{h['ci95'][0]:.2f}; {h['ci95'][1]:.2f}]" + (f" n={h['n']}" if "n" in h else ""))
    out = HERE / f"ket_qua_{lenh}"; out.mkdir(exist_ok=True)
    (out / "result.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    bang.to_csv(out / "bang_mo_hinh.csv"); return 0


if __name__ == "__main__":
    sys.exit(main())
