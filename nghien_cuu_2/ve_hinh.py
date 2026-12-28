"""Draws Figure 1 (Study 1) and Figure 2 (Study 2) of the paper from the output of the two locked analyses.

    python ve_hinh.py        writes figure1.png and figure2.png in the current folder

The layout can differ slightly from the published figures; the values are the same.
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
TEN = {"qwen2.5": "Qwen 2.5 7B", "llama3.1": "Llama 3.1 8B", "gemma3": "Gemma 3 4B", "aya-expanse": "Aya Expanse 8B", "sailor2": "Sailor2 8B"}
XANH, CAM = "#0B5394", "#B45309"


def lay(bang, dau):
    return next(v for k, v in bang.items() if k.startswith(dau))


def ve(hang, tep, chu_giai=None, rong=(-6.2, 10.2)):
    """hang: list of (label, None for a heading or a list of (estimate, interval, colour, marker, fill))."""
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "savefig.dpi": 400})
    fig, ax = plt.subplots(figsize=(3.1, 3.35), layout="constrained")
    ax.axvspan(-5, 5, color="#EDEDED", lw=0, zorder=0)
    ax.axvline(0, color="#6B6B6B", lw=0.8, zorder=1)
    y, vi_tri, nhan = 0.0, [], []
    for ten, ds in hang:
        y -= 1.35 if ds is None and vi_tri else 1
        vi_tri.append(y)
        nhan.append(ten)
        for i, (e, k, mau, dau, nen) in enumerate(ds or []):
            o = 0 if len(ds) == 1 else (0.17, -0.17)[i]
            ax.plot(k, [y + o] * 2, color=mau, lw=1.2, zorder=2)
            ax.plot(e, y + o, dau, ms=4, mfc=nen, mec=mau, zorder=3)
    ax.set_yticks(vi_tri, nhan)
    for t, (_, ds) in zip(ax.get_yticklabels(), hang):
        t.set_fontweight("bold" if ds is None else "normal")
    ax.tick_params(axis="y", length=0)
    ax.set(ylim=(y - 0.7, -0.4), xlim=rong, xticks=[x for x in (-5, 0, 5, 10) if x < rong[1]], xlabel="Vietnamese − English\n(points, 95% CI)")
    ax.spines[["left", "top", "right"]].set_visible(False)
    if chu_giai:
        ds = [plt.Line2D([], [], ls="none", marker=d, ms=4, mfc=n, mec=m, label=t) for t, m, d, n in chu_giai]
        fig.legend(handles=ds, loc="outside upper center", frameon=False)
    fig.savefig(tep)
    plt.close(fig)


def main():
    a = json.loads((HERE.parent / "ket_qua_chinh" / "result.json").read_text(encoding="utf-8"))
    d = a["do_nhay"]
    mot = lambda h, mau="#444444", dau="o": [(h["est"], h["ci95"], mau, dau, mau)]
    ve([("One model", None)] + [(t, mot(lay(d["tung_mo_hinh"], k))) for k, t in TEN.items()]
       + [("Average", None), ("All five (primary)", mot(a["H1"], XANH, "D"))]
       + [(f"Without {t}", mot(lay(d["bo_tung_mo_hinh"], k))) for k, t in TEN.items()], "figure1.png")

    b = json.loads((HERE / "ket_qua_chinh" / "result.json").read_text(encoding="utf-8"))
    p = b["phu"]
    hai = lambda f: [(h["uoc"], h["kc95"], *s) for h, s in zip((f("P1"), f("P2")), ((XANH, "o", XANH), (CAM, "s", "white")))]
    ve([("One model", None)] + [(t, hai(lambda x, k=k: lay(p["tung_mo_hinh"][x], k))) for k, t in TEN.items()]
       + [("Average", None), ("All five (primary)", hai(lambda x: b["chinh"][x])),
          ("Without Llama 3.1 8B", hai(lambda x: lay(p["bo_tung_mo_hinh"][x], "llama3.1")))], "figure2.png",
       (("Requested reply language", XANH, "o", XANH), ("Language of the instruction", CAM, "s", "white")), (-6.2, 6.6))


if __name__ == "__main__":
    main()
