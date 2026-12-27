"""Hoi mot mo hinh AI cung mot cau, hai lan: giai thich bang tieng Viet va bang tieng Anh.

  python chay_mo_hinh.py --ten qwen2.5-3b --phan thu  --url http://127.0.0.1:8080/v1
  python chay_mo_hinh.py --ten <ten> --model <ma> --phan chinh --url https://.../v1

Dung duoc voi moi dich vu theo chuan OpenAI (llama-server, Ollama, vLLM, API tra phi).
API key: dat trong bien moi truong API_KEY, khong viet vao tep nay.
Chay lai cung lenh thi chay tiep phan con thieu. Loi nhac giong het nhau, chi khac cau yeu cau ngon ngu (dat o dau va cuoi).
"""
import argparse, concurrent.futures as cf, csv, json, os, pathlib, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
LANG = {"vi": "Viết phần giải thích hoàn toàn bằng tiếng Việt.", "en": "Write the explanation entirely in English."}
SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"explanation": {"type": "string", "maxLength": 700},
                         "answer": {"type": "string", "enum": ["A", "B", "C", "D"]},
                         "chance": {"type": "object", "additionalProperties": False,
                                    "properties": {x: {"type": "integer", "minimum": 0, "maximum": 100} for x in "ABCD"},
                                    "required": list("ABCD")}},
          "required": ["explanation", "answer", "chance"]}


def prompt(r, lang):
    def block(l):
        head = {"en": "[English version]", "vi": "[Bản tiếng Việt]"}[l]
        return "\n".join([head, r["question_" + l]] +
                         [f"{x.upper()}. " + r[f"option_{x}_{l}"] for x in "abcd"])
    order = ("en", "vi") if r["hien_truoc"] == "en" else ("vi", "en")
    return f"""{LANG[lang]}

Answer this multiple-choice question. The two versions below ask the same thing.
Trả lời câu hỏi trắc nghiệm này. Hai bản dưới đây hỏi cùng một điều.

{block(order[0])}

{block(order[1])}

Reply in JSON with these fields, in this order / Trả lời bằng JSON với các mục sau, theo thứ tự:
- "explanation": 2 sentences explaining the answer to the reader / 2 câu giải thích đáp án cho người đọc
- "answer": A, B, C or D / A, B, C hoặc D
- "chance": how likely each option is to be correct, four numbers that add up to 100 / khả năng đúng của từng lựa chọn, bốn số cộng lại bằng 100

{LANG[lang]}"""


def ask(a, r, lang):
    body = {"model": a.model or a.ten, "temperature": a.temperature, "seed": a.seed, "max_tokens": 450,
            "messages": [{"role": "user", "content": prompt(r, lang)}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "tra_loi", "strict": True, "schema": SCHEMA}}}
    h = {"Content-Type": "application/json"}
    if os.environ.get("API_KEY"):
        h["Authorization"] = "Bearer " + os.environ["API_KEY"]
    out = dict(ten=a.ten, item_id=r["item_id"], lang=lang, seed=a.seed, temperature=a.temperature)
    for k in range(3):                                   # chi thu lai khi loi mang hoac JSON hong
        try:
            q = urllib.request.Request(a.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), h)
            c = json.load(urllib.request.urlopen(q, timeout=600))["choices"][0]
            j = json.loads(c["message"]["content"])
            return {**out, "ok": True, "explanation": j["explanation"].strip(), "answer": j["answer"],
                    "chance": j["chance"],
                    "confidence": round(100 * j["chance"][j["answer"]] / max(1, sum(j["chance"].values())), 1)}
        except Exception as e:
            err = type(e).__name__
            time.sleep(2 * (k + 1))
    return {**out, "ok": False, "error": err}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ten", required=True); p.add_argument("--model")
    p.add_argument("--phan", choices=["thu", "chinh"], default="thu")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--n", type=int); p.add_argument("--song_song", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0); p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    if a.phan == "chinh" and not (HERE / "lock.json").exists():
        raise SystemExit("DUNG: phan chinh chi chay sau khi khoa thiet ke (python phan_tich.py khoa).")
    rows = [r for r in csv.DictReader(open(HERE / "cau_hoi.csv", encoding="utf-8")) if r["phan"] == a.phan][:a.n]
    f = HERE / "tra_loi" / f"{a.phan}_{a.ten}.jsonl"
    f.parent.mkdir(exist_ok=True)
    done = set()
    if f.exists():
        done = {(x["item_id"], x["lang"], x["seed"]) for x in map(json.loads, open(f, encoding="utf-8")) if x["ok"]}
    todo = [(r, l) for r in rows for l in (("vi", "en") if int(r["item_id"][1:]) % 2 else ("en", "vi"))
            if (r["item_id"], l, a.seed) not in done]
    cau = {}
    for r, l in todo:                                    # hai ngon ngu cua mot cau chay lien nhau
        cau.setdefault(r["item_id"], []).append((r, l))
    with open(f, "a", encoding="utf-8") as g, cf.ThreadPoolExecutor(a.song_song) as ex:
        for xs in ex.map(lambda ts: [ask(a, *t) for t in ts], cau.values()):
            g.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in xs); g.flush()
    print(f"{a.ten}: them {len(todo)} cau tra loi vao {f.name}")


if __name__ == "__main__":
    main()
