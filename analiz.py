# -*- coding: utf-8 -*-
"""206-C analizi (eski bilgisayardan gelen cikti/ klasoru uzerinde, GPU gerekmez).

    python 12_bildiri_206c\\analiz.py [--cikti 12_bildiri_206c\\cikti]

Esik yontemleri (her biri alerjen basina konformal esik theta_a, alpha = 0,01):
  M0  temiz dogrulama (14 054 goruntunun tamami; dergideki ayar)
  M1  temiz + bozulmus dogrulama karisimi (agirlik 1/2 - 1/2; bozulmus kisim test ailesi HARIC,
      turler ve siddetler esit agirlikli)  -> hedef etiket gerekmez
  M2  en kotu durum: temiz ve her bozulma turu icin ayri esik, en kucugu (test ailesi haric)
  M3  hedefte kalibrasyon: Commons fotograflarinin %40'i (sinifa gore tabakali), kalan %60'ta test,
      20 tekrar (ust sinir; hedef etiket gerektirir)
Sicaklik tum yontemlerde temiz dogrulamadan uydurulur. Sonuclar: sonuc/*.json, *.csv, sekil_*.png
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJE = HERE.parent
sys.path.insert(0, str(PROJE / "02_kod"))
sys.path.insert(0, str(PROJE / "02_kod" / "scripts"))
sys.path.insert(0, str(HERE))
from bozulmalar import AILE, AILELER, TURLER  # noqa: E402
from foodallergen import metrics as M  # noqa: E402
from foodallergen import paths  # noqa: E402
from foodallergen.data import read_class_map  # noqa: E402
import evaluate_allergen_risk as E  # noqa: E402

ALFA = 0.01
AILE_EN = {"gurultu": "Noise", "bulaniklik": "Blur", "dijital": "Digital", "fotometrik": "Photometric",
           "geometrik": "Geometric"}
MIN_POZITIF = 30          # alerjen bazinda raporlama icin en az pozitif goruntu
SIDDETLER = [1, 2, 3, 4, 5]
RUN = paths.RUNS / "final" / "maxvit_t" / "seed1"


# ------------------------------------------------------------------ istatistik
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, m - h), min(1.0, m + h)


def agirlikli_esik(risk, agirlik, alfa=ALFA):
    """Agirlikli konformal esik: pozitiflerin agirlikli payi theta'nin altinda en fazla alfa olacak
    sekildeki en buyuk risk degeri (agirliklar esitse floor(alfa (n+1))'inci en kucuk deger)."""
    if len(risk) == 0:
        return None
    o = np.argsort(risk)
    r, w = risk[o], agirlik[o] / agirlik.sum()
    n_etkin = 1.0 / np.sum(w ** 2)                      # etkin orneklem buyuklugu
    hedef = alfa * (n_etkin + 1) / n_etkin               # sonlu orneklem duzeltmesi
    kum = np.cumsum(w)
    k = np.searchsorted(kum, hedef, side="right")        # kum[k-1] <= hedef
    return float(r[k - 1]) if k >= 1 else 0.0


# ------------------------------------------------------------------ veri
def yukle(cikti):
    siniflar = [c["class_id"] for c in read_class_map()]
    m, _, adlar = E.profile_matrix(paths.REPO_DATA / "allergen_db_v2", siniflar)
    zv = np.load(RUN / "logits_val.npz")
    T = M.fit_temperature(zv["logits"].astype(np.float32), zv["labels"])
    d = dict(m=m, adlar=adlar, T=T, siniflar=siniflar,
             val_tam=(M.calibrated_probs(zv["logits"].astype(np.float32), T), zv["labels"]))
    for bolum in ("val", "test"):
        y = np.load(cikti / bolum / "etiket.npy").astype(int)
        kos = {}
        for f in sorted((cikti / bolum).glob("*.npy")):
            if f.stem != "etiket":
                kos[f.stem] = M.calibrated_probs(np.load(f).astype(np.float32), T)
        d[bolum] = (kos, y)
    liste = list(csv.DictReader(open(cikti / "commons" / "liste.csv", encoding="utf-8")))
    idx = {c: i for i, c in enumerate(siniflar)}
    # insan etiket kontrolunde (cikti/kontrol/etiket_kontrol.xlsx) yanlis/karisik bulunan fotograflar
    elenen = {r["file"] for r in csv.DictReader(open(cikti / "commons" / "etiket_elenen.csv", encoding="utf-8"))}
    tut = np.array([str(r["screen_keep"]).strip() == "1" and r["file"] not in elenen for r in liste])
    assert sum(r["file"] in elenen for r in liste) == len(elenen)
    pc = M.calibrated_probs(np.load(cikti / "commons" / "temiz.npy").astype(np.float32), T)
    d["commons"] = (pc[tut], np.array([idx[r["cls"]] for r in liste])[tut])
    return d


def _esik(v):
    """Pozitif ornegi olmayan alerjen (ornegin hicbir yemekte bulunmayan aci bakla) asla uyari vermez."""
    return np.inf if v is None else v


def risk(p, m):
    return p @ m.astype(float)


# ------------------------------------------------------------------ esikler
def esik_M0(d):
    p, y = d["val_tam"]
    r, t = risk(p, d["m"]), d["m"][y]
    return np.array([_esik(E.threshold_for_sensitivity(r[:, j], t[:, j], 1 - ALFA)) for j in range(t.shape[1])])


def _havuz(d, haric_aile):
    """M1/M2 icin dogrulama kosullari: temiz ve test ailesi disindaki tur-siddetler."""
    kos, y = d["val"]
    return {k: v for k, v in kos.items() if k == "temiz" or AILE[k.rsplit("-", 1)[0]] != haric_aile}, y


def esik_M1(d, haric_aile):
    kos, y = _havuz(d, haric_aile)
    t = d["m"][y]
    bozuk = [k for k in kos if k != "temiz"]
    rs, ws, ts = [risk(kos["temiz"], d["m"])], [np.full(len(y), 0.5 / len(y))], [t]
    for k in bozuk:
        rs.append(risk(kos[k], d["m"]))
        ws.append(np.full(len(y), 0.5 / (len(y) * len(bozuk))))
        ts.append(t)
    R, W, Tt = np.concatenate(rs), np.concatenate(ws), np.concatenate(ts)
    return np.array([_esik(agirlikli_esik(R[Tt[:, j], j], W[Tt[:, j]])) for j in range(t.shape[1])])


def esik_M2(d, haric_aile):
    kos, y = _havuz(d, haric_aile)
    t = d["m"][y]
    gruplar = defaultdict(list)
    for k in kos:
        gruplar["temiz" if k == "temiz" else k.rsplit("-", 1)[0]].append(k)
    esikler = []
    for ks in gruplar.values():
        R = np.concatenate([risk(kos[k], d["m"]) for k in ks])
        Tt = np.concatenate([t] * len(ks))
        esikler.append([_esik(E.threshold_for_sensitivity(R[Tt[:, j], j], Tt[:, j][Tt[:, j]], 1 - ALFA))
                        for j in range(t.shape[1])])
    return np.min(np.array(esikler), axis=0)


# ------------------------------------------------------------------ olcutler
def olc(p, y, m, theta, adlar):
    r, t = risk(p, m), m[y]
    uyari = r >= theta[None, :]
    pred = p.argmax(1)
    g = 0  # gluten ilk duzenlenmis alerjen
    kg, ng = int((~uyari[:, g] & t[:, g]).sum()), int(t[:, g].sum())
    neg = ~t
    sonuc = dict(n=int(len(y)), top1=float((pred == y).mean()),
                 gluten_fn=kg, gluten_poz=ng, gluten_fnr=wilson(kg, ng),
                 gluten_ozgulluk=float((~uyari[:, g] & neg[:, g]).sum() / max(1, neg[:, g].sum())),
                 kacan_goruntu=float((t & ~uyari).any(1).mean()),
                 kacan_ga=wilson(int((t & ~uyari).any(1).sum()), int(len(y))),
                 ozgulluk_toplu=float((~uyari & neg).sum() / max(1, neg.sum())),
                 etiketi_kontrol=float(((uyari & (r < 0.5)).any(1)).mean()))
    acik = {}
    for j, ad in enumerate(adlar):
        n = int(t[:, j].sum())
        if n >= MIN_POZITIF:
            acik[ad] = dict(poz=n, fnr=float((~uyari[:, j] & t[:, j]).sum() / n))
    sonuc["alerjen"] = acik
    sonuc["kapsama_acigi_max"] = max([(v["fnr"] - ALFA) for v in acik.values()], default=float("nan"))
    sonuc["ece"] = float(M.ece(p, y)) if hasattr(M, "ece") else None
    return sonuc


# ------------------------------------------------------------------ deneyler
def deney1_2(d):
    """Her aile disarida birakilarak M0, M1, M2 esikleri; o ailenin test kosullarinda olcum."""
    kos, y = d["test"]
    th0 = esik_M0(d)
    tablo, egri = [], {}
    temiz = {"M0": olc(kos["temiz"], y, d["m"], th0, d["adlar"])}
    for aile, turler in AILELER.items():
        th = {"M0": th0, "M1": esik_M1(d, aile), "M2": esik_M2(d, aile)}
        for ad in ("M1", "M2"):
            temiz.setdefault(ad, []).append(olc(kos["temiz"], y, d["m"], th[ad], d["adlar"]))
        for tur in turler:
            for s in SIDDETLER:
                k = f"{tur}-{s}"
                if k not in kos:
                    continue
                for ad, t in th.items():
                    o = olc(kos[k], y, d["m"], t, d["adlar"])
                    egri.setdefault(aile, []).append(dict(tur=tur, siddet=s, yontem=ad, **_ozet(o)))
        for ad in th:
            satir = [e for e in egri.get(aile, []) if e["yontem"] == ad]
            if satir:
                tablo.append(dict(aile=aile, yontem=ad,
                                  gluten_fnr_ort=float(np.mean([e["gluten_fnr"] for e in satir])),
                                  gluten_fnr_s5=float(np.mean([e["gluten_fnr"] for e in satir if e["siddet"] == 5])),
                                  kacan_ort=float(np.mean([e["kacan_goruntu"] for e in satir])),
                                  ozgulluk_ort=float(np.mean([e["gluten_ozgulluk"] for e in satir]))))
    temiz_ozet = {"M0": _ozet(temiz["M0"])}
    for ad in ("M1", "M2"):
        temiz_ozet[ad] = {k: float(np.mean([_ozet(o)[k] for o in temiz[ad]]))
                          for k in ("gluten_fnr", "gluten_ozgulluk", "kacan_goruntu", "top1")}
    return dict(temiz=temiz_ozet, tablo=tablo, egri=egri)


def _ozet(o):
    return dict(gluten_fnr=o["gluten_fnr"][0], gluten_ozgulluk=o["gluten_ozgulluk"],
                kacan_goruntu=o["kacan_goruntu"], top1=o["top1"], etiketi_kontrol=o["etiketi_kontrol"])


def deney3(d, tekrar=20, oran=0.4, seed=2026):
    """Commons fotograflari: M0-M2 (hedef etiketsiz, tum aileler) ve M3 (hedefin %40'iyla kalibrasyon)."""
    p, y = d["commons"]
    th = {"M0": esik_M0(d), "M1": esik_M1(d, None), "M2": esik_M2(d, None)}
    tam = {ad: olc(p, y, d["m"], t, d["adlar"]) for ad, t in th.items()}
    rng = np.random.default_rng(seed)
    bolmeler = defaultdict(list)
    for _ in range(tekrar):
        kal = np.zeros(len(y), bool)
        for c in np.unique(y):
            i = np.flatnonzero(y == c)
            kal[rng.choice(i, int(np.floor(oran * len(i))), replace=False)] = True
        r, t = risk(p[kal], d["m"]), d["m"][y[kal]]
        th3 = np.array([_esik(E.threshold_for_sensitivity(r[:, j], t[:, j], 1 - ALFA))
                        for j in range(t.shape[1])])
        for ad, tt in {**th, "M3": th3}.items():
            bolmeler[ad].append(_ozet(olc(p[~kal], y[~kal], d["m"], tt, d["adlar"])))
    bolme_ozet = {ad: {k: (float(np.mean([b[k] for b in v])), float(np.std([b[k] for b in v], ddof=1)))
                       for k in v[0]} for ad, v in bolmeler.items()}
    return dict(tam=tam, bolme=bolme_ozet, n=int(len(y)), sinif=int(len(np.unique(y))))


def bootstrap_fark(d, a="M0", b="M1", n=1000, seed=2026):
    """Commons'ta gluten YNO farki (a - b) icin goruntu duzeyinde bootstrap %95 araligi."""
    p, y = d["commons"]
    th = {"M0": esik_M0(d), "M1": esik_M1(d, None), "M2": esik_M2(d, None)}
    r, t = risk(p, d["m"]), d["m"][y][:, 0]
    ka = (r[:, 0] < th[a][0]) & t
    kb = (r[:, 0] < th[b][0]) & t
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(t)
    farklar = []
    for _ in range(n):
        s = rng.choice(pos, len(pos), replace=True)
        farklar.append(ka[s].mean() - kb[s].mean())
    return dict(fark=float(ka[pos].mean() - kb[pos].mean()), ga=[float(np.percentile(farklar, 2.5)),
                                                                   float(np.percentile(farklar, 97.5))])


def sekil2(egri, hedef):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(AILELER), figsize=(10, 2.4), sharey=True)
    renk = {"M0": "#c0392b", "M1": "#2471a3", "M2": "#7d8a96"}
    for ax, aile in zip(axs, AILELER):
        for ad in ("M0", "M1", "M2"):
            e = [x for x in egri.get(aile, []) if x["yontem"] == ad]
            ys = [np.mean([x["gluten_fnr"] for x in e if x["siddet"] == s]) * 100 for s in SIDDETLER]
            ax.plot(SIDDETLER, ys, "-o", ms=3, color=renk[ad], label=ad)
        ax.axhline(ALFA * 100, ls="--", color="k", lw=0.8)
        ax.set_title(AILE_EN[aile], fontsize=9)
        ax.set_xticks(SIDDETLER)
        ax.set_xlabel("severity")
    axs[0].set_ylabel("gluten FNR (%)")
    axs[0].legend(frameon=False, fontsize=7, title="threshold", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(hedef, dpi=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default=str(HERE / "cikti"))
    args = ap.parse_args()
    d = yukle(Path(args.cikti))
    out = HERE / "sonuc"
    out.mkdir(exist_ok=True)
    s12 = deney1_2(d)
    s3 = deney3(d)
    bs = bootstrap_fark(d)
    (out / "deney1_2.json").write_text(json.dumps(s12, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "deney3.json").write_text(json.dumps(dict(**s3, bootstrap_M0_M1=bs), indent=1, ensure_ascii=False),
                                     encoding="utf-8")
    with open(out / "tablo_II.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s12["tablo"][0]))
        w.writeheader()
        w.writerows(s12["tablo"])
    sekil2(s12["egri"], out / "sekil2_aileler.png")
    g = s3["tam"]["M0"]
    print(f"Commons (n={s3['n']}, {s3['sinif']} sinif) M0 gluten YNO: {g['gluten_fn']}/{g['gluten_poz']} = "
          f"%{g['gluten_fnr'][0] * 100:.2f} [%{g['gluten_fnr'][1] * 100:.2f}, %{g['gluten_fnr'][2] * 100:.2f}]")
    for ad, o in s3["tam"].items():
        print(f"  {ad}: gluten YNO %{o['gluten_fnr'][0] * 100:.2f}, ozgulluk %{o['gluten_ozgulluk'] * 100:.1f}, "
              f"kacan goruntu %{o['kacan_goruntu'] * 100:.1f}")
    print("M0 - M1 gluten YNO farki:", bs)
    print("ciktilar ->", out)


if __name__ == "__main__":
    main()
