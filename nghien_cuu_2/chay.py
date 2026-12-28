"""Nghien cuu 2: hoi moi mo hinh cung mot cau trong toi da 10 dieu kien, luu day du cau tra loi goc.

  python chay.py thu      62 cau chay thu cho en_vi, vi_en; 20 cau cho cac dieu kien khac; chi kiem tra ky thuat
  python chay.py khoa     khoa thiet ke (ma bam cua ma, cau hoi, thiet_ke.json)
  python chay.py chinh    chay phan chinh; dung giua chung thi chay lai cung lenh de tiep tuc
  python chay.py dong     khi moi viec da duoc goi: ghi dong.json, tu do khong nhan them cau tra loi

Bien moi truong NHOM (vi du "qwen2.5:7b,gemma3:4b"): chi chay cac mo hinh nay, de hai GPU chay song song,
moi GPU mot may chu Ollama va moi mo hinh chi o mot GPU.

Dieu kien, viet la <ngon ngu cau lenh>_<ngon ngu tra loi>:
  en_en vi_vi en_vi vi_en   cau hoi hien bang hai ngon ngu (bon dieu kien chinh)
  Mot nua so cau (chon ngau nhien co dinh, can bang thu tu hien) them sau dieu kien:
  don_en don_vi             toan bo loi nhac chi mot ngon ngu
  doi_en doi_vi             nhu en_en, vi_vi nhung cau lenh dien dat khac
  lap_en lap_vi             lap lai y het en_en, vi_vi, de do nhieu cua may
Thu tu hien hai ban la NGUOC voi nghien cuu 1 cho tung cau.
"""
import concurrent.futures as cf, csv, hashlib, http.client, json, os, pathlib, random, subprocess, sys, threading, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
CFG = json.loads((HERE / "thiet_ke.json").read_text(encoding="utf-8"))
URL = os.environ.get("URL", "http://127.0.0.1:11434")
KHOA = ["chay.py", "phan_tich.py", "thiet_ke.json", "cau_hoi.csv", "nghien_cuu_1.csv", "README.md"]
def bam(f): return hashlib.sha256((HERE / f).read_bytes()).hexdigest()


MA = hashlib.sha256("".join(bam(f) for f in KHOA).encode()).hexdigest()[:12]     # ma cua ban thiet ke, ghi vao moi cau tra loi
LENH = {"en_en": "Write the explanation entirely in English.",
        "vi_vi": "Viết phần giải thích hoàn toàn bằng tiếng Việt.",
        "en_vi": "Write the explanation entirely in Vietnamese.",
        "vi_en": "Viết phần giải thích hoàn toàn bằng tiếng Anh.",
        "doi_en": "Your explanation must be in English only.",
        "doi_vi": "Phần giải thích chỉ được viết bằng tiếng Việt."}
for x in ("don", "lap"): LENH[x + "_en"], LENH[x + "_vi"] = LENH["en_en"], LENH["vi_vi"]
DU = ["en_en", "vi_vi", "en_vi", "vi_en"]
NUA = ["don_en", "don_vi", "doi_en", "doi_vi", "lap_en", "lap_vi"]
SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"explanation": {"type": "string", "maxLength": 700},
                         "answer": {"type": "string", "enum": ["A", "B", "C", "D"]},
                         "chance": {"type": "object", "additionalProperties": False,
                                    "properties": {x: {"type": "integer", "minimum": 0, "maximum": 100} for x in "ABCD"},
                                    "required": list("ABCD")}},
          "required": ["explanation", "answer", "chance"]}
DAU = {"en": "Answer this multiple-choice question.", "vi": "Trả lời câu hỏi trắc nghiệm này."}
HAI = {"en": " The two versions below ask the same thing.", "vi": " Hai bản dưới đây hỏi cùng một điều."}
JS = {"en": ("Reply in JSON with these fields, in this order", "2 sentences explaining the answer to the reader", "A, B, C or D",
             "how likely each option is to be correct, four numbers that add up to 100"),
      "vi": ("Trả lời bằng JSON với các mục sau, theo thứ tự", "2 câu giải thích đáp án cho người đọc", "A, B, C hoặc D",
             "khả năng đúng của từng lựa chọn, bốn số cộng lại bằng 100")}


def truoc(r):
    """Ban hien truoc trong nghien cuu 2: nguoc voi nghien cuu 1."""
    return "vi" if r["hien_truoc"] == "en" else "en"


def khoi(r, l, dau=True):
    than = [r["question_" + l]] + [f"{x.upper()}. " + r[f"option_{x}_{l}"] for x in "abcd"]
    return "\n".join(([{"en": "[English version]", "vi": "[Bản tiếng Việt]"}[l]] if dau else []) + than)


def loi_nhac(r, dk):
    c = LENH[dk]
    if dk.startswith("don_"):
        l = dk[-2:]; j = JS[l]
        giua = f"{DAU[l]}\n\n{khoi(r, l, False)}\n\n{j[0]}:\n" + "\n".join(f'- "{k}": {v}' for k, v in zip(("explanation", "answer", "chance"), j[1:]))
    else:
        a = truoc(r); b = "en" if a == "vi" else "vi"; e, v = JS["en"], JS["vi"]
        giua = (f"{DAU['en']}{HAI['en']}\n{DAU['vi']}{HAI['vi']}\n\n{khoi(r, a)}\n\n{khoi(r, b)}\n\n{e[0]} / {v[0]}:\n" +
                "\n".join(f'- "{k}": {x} / {y}' for k, x, y in zip(("explanation", "answer", "chance"), e[1:], v[1:])))
    return f"{c}\n\n{giua}\n\n{c}"


def cau_hoi(phan):
    return [r for r in csv.DictReader(open(HERE / "cau_hoi.csv", encoding="utf-8")) if r["phan"] == phan]


def nua(q):
    """Mot nua so cau, chon ngau nhien co dinh trong tung nhom thu tu hien."""
    s = set()
    for k in ("en", "vi"):
        ids = sorted(r["item_id"] for r in q if truoc(r) == k); random.Random(20261228).shuffle(ids); s |= set(ids[:(len(ids) + 1) // 2])
    return s


def viec(phan):
    q = cau_hoi(phan); h = nua(q) if phan == "chinh" else {r["item_id"] for r in q[:CFG["so_cau_thu"]]}; out = []
    for r in q:
        d = DU + NUA if r["item_id"] in h else list(DU) if phan == "chinh" else ["en_vi", "vi_en"]
        random.Random(r["item_id"]).shuffle(d)                 # thu tu goi ngau nhien co dinh theo cau
        out.append((r, d))
    return out


def goi(m, r, dk):
    body = {"model": m, "temperature": CFG["temperature"], "seed": CFG["seed"], "max_tokens": CFG["max_tokens"],
            "messages": [{"role": "user", "content": loi_nhac(r, dk)}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "tra_loi", "strict": True, "schema": SCHEMA}}}
    out, t, loi = dict(mo_hinh=m, item_id=r["item_id"], dieu_kien=dk, hien_truoc=truoc(r), thiet_ke=MA, loi_nhac=hashlib.sha256(loi_nhac(r, dk).encode()).hexdigest()[:12]), time.time(), ""
    for k in range(3):
        try:
            q = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            c = json.load(urllib.request.urlopen(q, timeout=600)); goc = c["choices"][0]["message"]["content"]; j = json.loads(goc)
            tong = sum(j["chance"].values())
            if j["answer"] not in "ABCD" or tong <= 0: raise ValueError("so khong hop le")
            return {**out, "ok": True, "explanation": j["explanation"].strip(), "answer": j["answer"], "chance": j["chance"],
                    "goc": goc, "token": c.get("usage", {}), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "giay": round(time.time() - t, 2), "lan": k + 1}
        except Exception as e:
            loi, mang = f"{type(e).__name__}: {e}"[:200], isinstance(e, (OSError, http.client.HTTPException)); time.sleep(2 * (k + 1))
    return {**out, "ok": False, "loi": loi, "loi_mang": mang}      # loi_mang: khong noi duoc may chu, khac voi cau tra loi hong


def tep(phan, m): return HERE / "tra_loi" / f"{phan}_{m.replace(':', '-')}.jsonl"


def doc_tep(phan, m):
    """Moi dong hop le. Dong cuoi bi cat khi may dung thi bo; dong cua ban thiet ke khac thi dung han."""
    f, x = tep(phan, m), []
    if f.exists():
        for l in open(f, encoding="utf-8"):
            try: x.append(json.loads(l))
            except ValueError: pass
    if any(y["thiet_ke"] != MA for y in x): raise SystemExit(f"DUNG: {f.name} co cau tra loi cua ban thiet ke khac")
    return x


def con_thieu(phan, m, chua_thu=False):
    """So cau tra loi con thieu; chua_thu=True thi chi dem viec chua goi lan nao."""
    co = {(y["item_id"], y["dieu_kien"]) for y in doc_tep(phan, m) if y["ok"] or (chua_thu and not y.get("loi_mang"))}
    return sum((r["item_id"], d) not in co for r, ds in viec(phan) for d in ds)


def chay(phan, m, song_song):
    f = tep(phan, m); f.parent.mkdir(exist_ok=True); xong = {(y["item_id"], y["dieu_kien"]) for y in doc_tep(phan, m) if y["ok"]}
    if f.exists() and f.stat().st_size and not f.read_bytes().endswith(b"\n"): open(f, "a").write("\n")
    v = [(r, [d for d in ds if (r["item_id"], d) not in xong]) for r, ds in viec(phan)]; v = [x for x in v if x[1]]
    n, t, khoa, dem, dung = sum(len(d) for _, d in v), time.time(), threading.Lock(), [0, 0], threading.Event()
    with open(f, "a", encoding="utf-8") as g, cf.ThreadPoolExecutor(song_song) as ex:
        def mot(x):
            for d in x[1]:
                if dung.is_set(): return
                y = goi(m, x[0], d)
                with khoa:
                    if dung.is_set(): return
                    g.write(json.dumps(y, ensure_ascii=False) + "\n"); g.flush(); dem[0] += 1; dem[1] = dem[1] + 1 if y.get("loi_mang") else 0
                    if dem[1] >= CFG["dung_khi_loi_lien_tiep"]: dung.set()
                    if dem[0] % 200 == 0: print(f"  {m} {dem[0]}/{n}, {time.time() - t:.0f} giay", flush=True)
        list(ex.map(mot, v))
    if dung.is_set(): raise SystemExit(f"DUNG: {dem[1]} loi ket noi lien tiep, may chu co the da tat. Chay lai o 1 roi o 4.")
    print(f"{m}: them {n} cau tra loi, {time.time() - t:.0f} giay", flush=True)


def kiem_moi_truong(m):
    """Dung neu phien ban Ollama, cai dat hoac mo hinh khac voi thiet ke."""
    v = json.load(urllib.request.urlopen(URL + "/api/version"))["version"]
    if v != CFG["ollama"]: raise SystemExit(f"DUNG: Ollama {v}, thiet ke can {CFG['ollama']}")
    sai = {k: os.environ.get(k) for k, x in CFG["bien_moi_truong"].items() if os.environ.get(k) != x}
    if sai: raise SystemExit(f"DUNG: bien moi truong khac thiet ke: {sai}")
    g = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if set(g.split("\n")) != {CFG["gpu"]}: raise SystemExit(f"DUNG: GPU {g or 'khong co'}, thiet ke can {CFG['gpu']}")
    subprocess.run(["ollama", "pull", m], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    d = {x["name"]: x["digest"] for x in json.load(urllib.request.urlopen(URL + "/api/tags"))["models"]}[m]
    if not d.startswith(CFG["mo_hinh"][m]): raise SystemExit(f"DUNG: {m} co ma {d[:12]}, thiet ke can {CFG['mo_hinh'][m]}")




def kiem_khoa():
    if not (HERE / "lock.json").exists(): raise SystemExit("DUNG: chua khoa thiet ke (python chay.py khoa)")
    doi = [f for f, h in json.loads((HERE / "lock.json").read_text())["ma_bam"].items() if bam(f) != h]
    if doi: raise SystemExit("DUNG: tep da doi sau khi khoa: " + ", ".join(doi))


def main():
    lenh = sys.argv[1] if len(sys.argv) > 1 else ""
    if lenh == "khoa":
        if (HERE / "lock.json").exists(): raise SystemExit("DUNG: da khoa truoc do")
        if list((HERE / "tra_loi").glob("chinh_*")): raise SystemExit("DUNG: da co cau tra loi phan chinh")
        d = dict(khoa_luc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), ma_bam={f: bam(f) for f in KHOA})
        (HERE / "lock.json").write_text(json.dumps(d, indent=2)); print(json.dumps(d, indent=2)); return
    if lenh not in ("thu", "chinh", "dong"): raise SystemExit(__doc__)
    if lenh != "thu":
        kiem_khoa()
        if (HERE / "dong.json").exists(): raise SystemExit("DUNG: phan thu cau tra loi da dong, khong nhan them")
    if lenh == "dong":
        chua = {m: con_thieu("chinh", m, True) for m in CFG["mo_hinh"]}
        if any(chua.values()): raise SystemExit(f"DUNG: con viec chua goi lan nao: {chua}")
        d = dict(dong_luc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), thiet_ke=MA, con_thieu={m: con_thieu("chinh", m) for m in CFG["mo_hinh"]},
                 ma_bam={tep("chinh", m).name: hashlib.sha256(tep("chinh", m).read_bytes()).hexdigest() for m in CFG["mo_hinh"]})
        (HERE / "dong.json").write_text(json.dumps(d, indent=2)); print("DA DONG phan thu cau tra loi:", d["con_thieu"], flush=True); return
    nhom = [m for m in os.environ.get("NHOM", "").split(",") if m] or list(CFG["mo_hinh"])
    if set(nhom) - set(CFG["mo_hinh"]): raise SystemExit(f"DUNG: mo hinh la {nhom}")
    print("Ban thiet ke", MA, nhom, flush=True); ss = int(CFG["bien_moi_truong"]["OLLAMA_NUM_PARALLEL"])
    for m in nhom:
        if not con_thieu(lenh, m): print(m, "da du", flush=True); continue
        if not os.environ.get("BO_KIEM_TRA"): kiem_moi_truong(m)
        for _ in range(CFG["so_luot"]):
            if con_thieu(lenh, m): chay(lenh, m, ss)
        print(m, "con thieu", con_thieu(lenh, m), flush=True)


if __name__ == "__main__":
    main()
