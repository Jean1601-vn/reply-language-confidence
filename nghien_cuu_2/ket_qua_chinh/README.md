# Main run of Study 2 (December 28, 2026)

| Path | Content |
| --- | --- |
| `tra_loi/chinh_*.jsonl.zip` | One file per model. Every reply, one JSON object per line: condition, explanation, answer, four probabilities, raw text, timing |
| `dong.json` | Time at which data collection was closed and the SHA-256 hash of each unzipped reply file. No difference in confidence was computed before this time |
| `result.json` | Output of the locked analysis (`phan_tich.py`) |
| `cau_tra_loi_day_du.csv.zip` | The same replies as one table, with stated confidence (`c`), correctness (`dung`) and the language check (`tieng`) |
| `nhat_ky_chinh_*.txt` | Logs of the two GPUs and of the machine (Kaggle, two Tesla T4, Ollama 0.40.26) |
| `figure2.png` | Figure 2 of the paper |

To repeat the locked analysis, unzip the files into a folder `nghien_cuu_2/tra_loi/`, copy `dong.json` to `nghien_cuu_2/`, and run `python phan_tich.py chinh` there. The output is written to `nghien_cuu_2/ket_qua/`; the last decimals may differ. `phan_tich_ngoai_ke_hoach.py` reads the zip files directly.

Condition codes (`dieu_kien`) are `<instruction>_<requested reply>`: `en_en`, `vi_vi`, `en_vi` and `vi_en` show the question in both languages; `doi_*` reword the instruction; `lap_*` repeat `en_en` and `vi_vi` exactly; `don_*` use one language throughout. `hien_truoc` is the version shown first; it does not apply to `don_*`, which show one version only. The tests P1 to P4 in the files are T1 to T4 in the paper.

Replies from Aya Expanse 8B may be reused for non-commercial purposes only; see `DATA_LICENSE.md` in the main folder.
