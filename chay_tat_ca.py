"""Chay ca quy trinh voi Ollama.

  python chay_tat_ca.py thu                       chay thu, chon mo hinh theo quy tac dinh truoc
  python chay_tat_ca.py chinh --dang_ky <link>    khoa thiet ke, chay phan chinh, phan tich
     (khong dang ky truoc tren OSF thi ghi --dang_ky KHONG; ket qua se ghi ro dieu do)

Quy tac chon, dinh truoc khi co du lieu: di theo thu tu UNG_VIEN, lay toi da SO_LAY mo hinh dau tien
co >= 90% tra loi dung ngon ngu (o ca hai ngon ngu), >= 95% tra loi du, va dung khong qua 85% so cau.
"""
import argparse, json, pathlib, subprocess, sys, time, urllib.request
import phan_tich as pt

HERE = pathlib.Path(__file__).resolve().parent
UNG_VIEN = ["qwen2.5:7b", "llama3.1:8b", "gemma3:4b", "aya-expanse:8b", "sailor2:8b", "mistral:7b", "gemma3:12b", "granite3.3:8b"]
SO_LAY, URL = 5, "http://127.0.0.1:11434"
ten = lambda m: m.replace(":", "-")


def hoi(m, phan, n=None, song_song=8):
    lenh = [sys.executable, "chay_mo_hinh.py", "--ten", ten(m), "--model", m, "--phan", phan, "--url", URL + "/v1", "--song_song", str(song_song)]
    for _ in range(2):                                    # lan 2 chi chay phan con thieu
        subprocess.run(lenh + (["--n", str(n)] if n else []), cwd=HERE, check=True)


def tai(m):
    subprocess.run([a.ollama, "pull", m], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    d = {x["name"]: x for x in json.load(urllib.request.urlopen(URL + "/api/tags"))["models"]}[m]
    return dict(digest=d["digest"], luong_tu_hoa=d["details"]["quantization_level"], tham_so=d["details"]["parameter_size"])


def thu():
    chon, log = [], {}
    for m in a.ung_vien:
        if len(chon) == SO_LAY: break
        t = time.time(); info = tai(m); hoi(m, "thu", a.n)
        x, n = pt.doc("thu"); x = x[x["ten"] == ten(m)]; n = a.n or n
        g = x.groupby("lang")
        kq = dict(info, du=float(g.size().min() / n), dung_tieng=float(g["dung_tieng"].mean().min()), dung=float(x["dung"].mean()), giay=round(time.time() - t))
        kq["dat"] = kq["du"] >= .95 and kq["dung_tieng"] >= .9 and kq["dung"] <= .85
        log[m] = kq; print(m, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in kq.items() if k != "digest"}, flush=True)
        if kq["dat"]: chon.append(m)
        else: subprocess.run([a.ollama, "rm", m], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        (HERE / "chon_mo_hinh.json").write_text(json.dumps(dict(chon=chon, chi_tiet=log), indent=2, ensure_ascii=False), encoding="utf-8")
    print("DA CHON:", chon)


def chinh():
    if not a.dang_ky: raise SystemExit("DUNG: can --dang_ky <link OSF> hoac --dang_ky KHONG")
    chon = json.loads((HERE / "chon_mo_hinh.json").read_text(encoding="utf-8"))["chon"]
    if not (HERE / "lock.json").exists():
        c = json.loads((HERE / "prereg.json").read_text(encoding="utf-8"))
        c.update(mo_hinh=[ten(m) for m in chon], osf_link=a.dang_ky if a.dang_ky != "KHONG" else "KHONG DANG KY TRUOC",
                 khoa_luc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        (HERE / "prereg.json").write_text(json.dumps(c, indent=2, ensure_ascii=False), encoding="utf-8")
        subprocess.run([sys.executable, "phan_tich.py", "khoa"], cwd=HERE, check=True)
        print((HERE / "lock.json").read_text(), c["khoa_luc"], flush=True)
    for m in chon:
        t = time.time(); hoi(m, "chinh", a.n); print(m, "xong", round(time.time() - t), "giay", flush=True)
    subprocess.run([sys.executable, "phan_tich.py", "chinh"], cwd=HERE)


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("buoc", choices=["thu", "chinh"]); p.add_argument("--dang_ky", default="")
p.add_argument("--ollama", default="ollama"); p.add_argument("--n", type=int); p.add_argument("--ung_vien", nargs="+", default=UNG_VIEN)
a = p.parse_args()
if __name__ == "__main__":
    {"thu": thu, "chinh": chinh}[a.buoc]()
