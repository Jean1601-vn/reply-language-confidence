# Requested reply language and stated confidence

Question set, code and results for the paper "Does the Requested Reply Language Change Stated Confidence? Two Within-Question Studies of Vietnamese and English in Open-Weight Language Models" by Nguyen Le Anh Duc, independent researcher, Hanoi, Vietnam.

Study 1: five open-weight models answered 642 multiple-choice questions twice. Only the instruction that requests a Vietnamese or an English explanation changed. Study 2: the same models and questions, with the language of the instruction and the requested reply language crossed, the display order reversed, and reworded, repeated and one-language prompts added. No human participants took part.

## Files: Study 1

| Path | Content |
| --- | --- |
| `cau_hoi.csv` | 704 bilingual questions: 62 pilot (`thu`), 642 main (`chinh`) |
| `chay_mo_hinh.py` | Prompt and calls to a model |
| `chay_tat_ca.py` | Model screening, lock, main run |
| `phan_tich.py` | Analysis and decision rule |
| `mo_phong_co_mau.py` | Sample-size simulation |
| `prereg.json` | Blank settings file for a new run |
| `nghien_cuu_colab.ipynb` | Notebook that runs everything on a Colab T4 GPU |
| `vi_du_chay_thu/` | 32 pilot replies to the final prompt |
| `ket_qua_chinh/cau_tra_loi.csv` | Answer and four probabilities for all 6,420 main-run replies |
| `ket_qua_chinh/figure1.png` | Figure 1 of the paper |
| `ket_qua_chinh/result.json` | Output of the locked analysis |
| `ket_qua_chinh/lock.json`, `prereg.json` | SHA-256 hashes and settings of the main run (December 27, 2026) |
| `tac_tu/` | Instructions given to the AI agents that checked the manuscript (Vietnamese) |

## Files: Study 2

| Path | Content |
| --- | --- |
| `nghien_cuu_2/README.md` | Plan, fixed and published before the main run (Vietnamese; its tests P1 to P4 are T1 to T4 in the paper) |
| `nghien_cuu_2/lock.json` | SHA-256 hashes of the plan, code and questions |
| `nghien_cuu_2/chay.py`, `phan_tich.py` | Main run and locked analysis |
| `nghien_cuu_2/mo_phong.py` | Simulation of the error and detection rates of the four tests; added after the main run |
| `nghien_cuu_2/phan_tich_ngoai_ke_hoach.py` | Unplanned analyses of both studies and the planned tests of Study 1, recomputed from the released data; each line names the section of the paper that it supports, or is marked "-" if the paper does not report it |
| `nghien_cuu_2/ve_hinh.py` | Draws Figures 1 and 2 from the two `result.json` files |
| `nghien_cuu_2/ket_qua_chinh/` | All 22,500 replies with explanations, output of the locked analysis, run logs and Figure 2; see its `README.md` |

Code comments and `README_vi.md` are in Vietnamese.

## Run Study 1

Requires Python with `numpy`, `pandas` and `scipy`, and [Ollama](https://ollama.com). Work in a copy: the analysis writes to `ket_qua_chinh/` and overwrites the released `result.json`. To use the settings of the main run, start Ollama with `OLLAMA_NUM_PARALLEL=8 OLLAMA_CONTEXT_LENGTH=2048 OLLAMA_FLASH_ATTENTION=1 ollama serve`.

```
python chay_tat_ca.py thu
python chay_tat_ca.py chinh --dang_ky KHONG
```

The main run used Ollama 0.40.26, eight parallel requests, a context length of 2,048 tokens and flash attention.

## Run the analyses of Study 2

In `nghien_cuu_2/`, with `matplotlib` also installed for the figures:

```
python phan_tich_ngoai_ke_hoach.py
python ve_hinh.py
```

To repeat the locked analysis, follow `nghien_cuu_2/ket_qua_chinh/README.md`.

## Known limits

- The explanation texts of the main run of Study 1 were lost when the cloud session ended. The language-compliance rates and the analysis limited to compliant replies cannot be recomputed from these files.
- The plan of Study 1 was locked before its main run but was not publicly registered. The plan of Study 2 was public before its main run (commit aabe6c4).

## Licenses

Code: MIT (`LICENSE`). Questions (Apache 2.0): derived from [MMLU](https://github.com/hendrycks/test) (MIT) through [Global-MMLU](https://huggingface.co/datasets/CohereLabs/Global-MMLU) (Apache 2.0) and filtered with [MMLU-Redux 2.0](https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0) (CC BY 4.0). Model outputs: provider terms apply, and those of Aya Expanse 8B and Qwen 2.5 3B are non-commercial. See `DATA_LICENSE.md`.
