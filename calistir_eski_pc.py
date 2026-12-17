# -*- coding: utf-8 -*-
"""206-C cikarimi: ESKI bilgisayarda (01_veri, best.pt ve GPU orada) tek komutla calistirilir.

    python 12_bildiri_206c\\calistir_eski_pc.py            (tam calisma, bir gece)
    python 12_bildiri_206c\\calistir_eski_pc.py --deneme   (5 dakikalik kontrol: az goruntu, 2 tur)

Yaptiklari:
  1. Dogrulama ve test kumelerinden sinif oranlarini koruyan sabit tohumlu ornekler secer (6000 + 6000).
  2. Kullanima alinan modelle (MaxViT-T, final, tohum 1) temiz ve 12 tur x 5 siddet bozulmus kosulun
     logitlerini kaydeder. Her kosul ayri dosyadir; yarida kesilirse kaldigi yerden devam eder.
  3. Commons fotograflarinin (01_veri/dis_test, 922 goruntu) temiz logitlerini kaydeder.
  4. Elemeyi gecen fotograflar icin etiket kontrol sayfasi (kontrol/index.html) uretir.
  5. Ciktiyi 12_bildiri_206c/cikti.zip olarak paketler; bu dosya diger bilgisayara tasinir.
"""
import argparse
import csv
import html
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("FOOD_PROJECT_ROOT", str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "02_kod"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision.transforms as T  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from bozulmalar import TURLER, tohum, uygula  # noqa: E402
from foodallergen import paths  # noqa: E402
from foodallergen.data import gpu_preprocess, read_class_map, read_manifest  # noqa: E402
from foodallergen.models import build_model  # noqa: E402

OUT = HERE / "cikti"
EXT = paths.PROJECT / "01_veri" / "dis_test"
RUN = paths.RUNS / "final" / "maxvit_t" / "seed1"
KIRP = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])
SIDDETLER = [1, 2, 3, 4, 5]


class Kosul(Dataset):
    """Bir kosul (temiz ya da tur-siddet) altinda goruntuleri uint8 CHW tensor olarak verir."""

    def __init__(self, dosyalar, kimlikler, tur=None, siddet=None):
        self.dosyalar, self.kimlikler, self.tur, self.siddet = dosyalar, kimlikler, tur, siddet

    def __len__(self):
        return len(self.dosyalar)

    def __getitem__(self, i):
        with Image.open(self.dosyalar[i]) as im:
            img = KIRP(im.convert("RGB"))
        if self.tur:
            img = uygula(img, self.tur, self.siddet, tohum(self.kimlikler[i], self.tur, self.siddet))
        return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)


def ornekle(satirlar, sinif_idx, n, seed=2026):
    """Sinif oranlarini koruyan sabit tohumlu ornek (her siniftan en az bir goruntu)."""
    rng = np.random.default_rng(seed)
    grup = defaultdict(list)
    for r in satirlar:
        grup[r["cls"]].append(r)
    toplam = len(satirlar)
    secilen = []
    for c in sorted(grup):
        g = sorted(grup[c], key=lambda r: r["uid"])
        k = max(1, int(round(n * len(g) / toplam)))
        secilen += [g[i] for i in sorted(rng.choice(len(g), min(k, len(g)), replace=False))]
    return sorted(secilen, key=lambda r: (sinif_idx[r["cls"]], r["uid"]))


@torch.no_grad()
def logitler(model, ds, device, isci):
    dl = DataLoader(ds, batch_size=64, num_workers=isci, pin_memory=True)
    out = []
    for x in dl:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            out.append(model(gpu_preprocess(x, device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def kontrol_sayfasi(satirlar, sinif_ad):
    """Elemeyi gecen fotograflar: kucuk resim + atanan sinif; yanlis olanlar elle not edilir."""
    hedef = OUT / "kontrol"
    (hedef / "k").mkdir(parents=True, exist_ok=True)
    parcalar = []
    for i, r in enumerate(satirlar):
        ad = f"{i:04d}.jpg"
        with Image.open(EXT / r["file"]) as im:
            im = im.convert("RGB")
            im.thumbnail((320, 320))
            im.save(hedef / "k" / ad, quality=85)
        parcalar.append(f'<div class="k"><img src="k/{ad}"><b>{i:04d}</b> {html.escape(sinif_ad[r["cls"]])}'
                        f'<br><small>{html.escape(r["cls"])}</small></div>')
    sayfa = ("<!doctype html><meta charset='utf-8'><title>Etiket kontrolu</title><style>"
             "body{font-family:sans-serif}.k{display:inline-block;width:330px;margin:6px;vertical-align:top}"
             "img{max-width:320px;display:block}</style><h2>Commons fotograflari: etiket kontrolu</h2>"
             "<p>Yanlis etiketli ya da tek yemek gostermeyen fotograflarin numarasini not edin.</p>"
             + "".join(parcalar))
    (hedef / "index.html").write_text(sayfa, encoding="utf-8")
    with open(hedef / "liste.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "sinif", "ad", "dosya", "dogru_mu (e/h)", "not"])
        for i, r in enumerate(satirlar):
            w.writerow([f"{i:04d}", r["cls"], sinif_ad[r["cls"]], r["file"], "", ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000, help="dogrulama ve test icin ornek sayisi")
    ap.add_argument("--isci", type=int, default=8)
    ap.add_argument("--deneme", action="store_true")
    args = ap.parse_args()
    global OUT
    if args.deneme:
        OUT = HERE / "cikti_deneme"
    turler = TURLER[:2] if args.deneme else TURLER
    n = 200 if args.deneme else args.n

    siniflar = read_class_map()
    sinif_idx = {c["class_id"]: i for i, c in enumerate(siniflar)}
    sinif_ad = {c["class_id"]: (c["display_tr"] or c["display_en"]) for c in siniflar}
    manifest = read_manifest()
    for gerekli in (RUN / "best.pt", paths.V2_IMAGES, EXT / "manifest.csv"):
        if not gerekli.exists():
            sys.exit(f"BULUNAMADI: {gerekli}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("UYARI: GPU bulunamadi, CPU ile cok yavas olur.")
    model = build_model("maxvit_t", len(siniflar), pretrained=False)
    model.load_state_dict(torch.load(RUN / "best.pt", map_location="cpu"))
    model = model.to(device).eval()
    OUT.mkdir(exist_ok=True)

    for bolum in ("val", "test"):
        satirlar = ornekle([r for r in manifest if r["split"] == bolum], sinif_idx, n)
        d = OUT / bolum
        d.mkdir(exist_ok=True)
        with open(d / "ornek.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["uid", "cls", "path"])
            w.writeheader()
            w.writerows({k: r[k] for k in ("uid", "cls", "path")} for r in satirlar)
        np.save(d / "etiket.npy", np.array([sinif_idx[r["cls"]] for r in satirlar], np.int16))
        dosyalar = [paths.V2_IMAGES / r["path"] for r in satirlar]
        kimlik = [r["uid"] for r in satirlar]
        kosullar = [("temiz", None, None)] + [(f"{t}-{s}", t, s) for t in turler for s in SIDDETLER]
        t0 = time.time()
        for j, (ad, tur, s) in enumerate(kosullar):
            hedef = d / f"{ad}.npy"
            if hedef.exists():
                continue
            np.save(hedef, logitler(model, Kosul(dosyalar, kimlik, tur, s), device, args.isci))
            gecen = time.time() - t0
            print(f"{bolum} {j + 1}/{len(kosullar)} {ad}  ({gecen / 60:.1f} dk, kalan ~"
                  f"{gecen / (j + 1) * (len(kosullar) - j - 1) / 60:.0f} dk)", flush=True)

    # Commons fotograflari (922; elemeyi gecenler screen_keep = 1)
    ext = list(csv.DictReader(open(EXT / "manifest.csv", encoding="utf-8")))
    d = OUT / "commons"
    d.mkdir(exist_ok=True)
    if not (d / "temiz.npy").exists():
        ds = Kosul([EXT / r["file"] for r in ext], [r["file"] for r in ext])
        np.save(d / "temiz.npy", logitler(model, ds, device, args.isci))
    with open(d / "liste.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "cls", "screen_keep", "screen_reason", "make", "model", "licence"])
        for r in ext:
            w.writerow([r["file"], r.get("label") or r["cls"], r["screen_keep"], r.get("screen_reason", ""),
                        r.get("make", ""), r.get("model", ""), r.get("licence", "")])
    kontrol_sayfasi([r for r in ext if str(r["screen_keep"]).strip() == "1"], sinif_ad)

    # Saglama: ornegin temiz test logitleri, makaledeki kayitli test logitleriyle ayni tahmini vermeli
    kayit = np.load(RUN / "logits_test.npz")
    test_sira = {r["uid"]: i for i, r in enumerate(r for r in manifest if r["split"] == "test")}
    ornek = list(csv.DictReader(open(OUT / "test" / "ornek.csv", encoding="utf-8")))
    eski = kayit["logits"][[test_sira[r["uid"]] for r in ornek]].argmax(1)
    yeni = np.load(OUT / "test" / "temiz.npy").argmax(1)
    print(f"saglama: temiz test tahminlerinin kayitli tahminlerle uyumu %{(eski == yeni).mean() * 100:.2f}")

    shutil.make_archive(str(OUT), "zip", OUT)
    print("BITTI ->", OUT.with_suffix(".zip"))


if __name__ == "__main__":
    main()
