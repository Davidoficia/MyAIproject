"""Baixa um subconjunto de maçãs do Open Images (V4 boxable, train), recorta cada maçã pela caixa
e salva no formato do Nibble (32x32 RGB uint8, 3072 bytes por amostra).

Roda no CI (o runner do GitHub tem acesso à internet). Saída:
  data/dataset_openimages_apples.bin
  data/manifest_openimages_apples.json   (fonte, autor e licença por amostra)
  data/SOURCES_openimages.md             (atribuição)

Uso: python tools/fetch_openimages.py --n 1000 --out data
"""
import argparse
import csv
import io
import json
import os
import random
import sys
import time
import urllib.request

from PIL import Image

CLASS_URL = "https://storage.googleapis.com/openimages/2018_04/class-descriptions-boxable.csv"
BBOX_URL = "https://storage.googleapis.com/openimages/2018_04/train/train-annotations-bbox.csv"
META_URL = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
IMG_URL = "https://s3.amazonaws.com/open-images-dataset/train/{}.jpg"
UA = {"User-Agent": "nibble-dataset/0.1 (pesquisa pessoal; Open Images)"}
SIZE = 32


def stream_csv(url):
    req = urllib.request.Request(url, headers=UA)
    resp = urllib.request.urlopen(req, timeout=120)
    return csv.reader(io.TextIOWrapper(resp, encoding="utf-8", newline=""))


def apple_label():
    for row in stream_csv(CLASS_URL):
        if len(row) >= 2 and row[1].strip().lower() == "apple":
            return row[0]
    raise SystemExit("classe Apple não encontrada em class-descriptions")


def collect_boxes(label, min_frac):
    """ImageID -> lista de caixas normalizadas (xmin, xmax, ymin, ymax), só da classe Apple."""
    boxes = {}
    rows = stream_csv(BBOX_URL)
    idx = {h: i for i, h in enumerate(next(rows))}
    for r in rows:
        if r[idx["LabelName"]] != label or r[idx["IsGroupOf"]] == "1":
            continue
        xmin, xmax = float(r[idx["XMin"]]), float(r[idx["XMax"]])
        ymin, ymax = float(r[idx["YMin"]]), float(r[idx["YMax"]])
        if min(xmax - xmin, ymax - ymin) < min_frac:
            continue
        boxes.setdefault(r[idx["ImageID"]], []).append((xmin, xmax, ymin, ymax))
    return boxes


def collect_meta(ids):
    out = {}
    rows = stream_csv(META_URL)
    idx = {h: i for i, h in enumerate(next(rows))}
    for r in rows:
        iid = r[idx["ImageID"]]
        if iid in ids:
            out[iid] = {
                "license": r[idx["License"]],
                "author": r[idx["Author"]],
                "landing": r[idx["OriginalLandingURL"]],
            }
    return out


def fetch_img(iid, tries=3):
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(IMG_URL.format(iid), headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return Image.open(io.BytesIO(r.read())).convert("RGB")
        except Exception as e:  # noqa: BLE001 — queremos seguir e logar
            last = e
            time.sleep(2 * (attempt + 1))
    print(f"falha ao baixar {iid}: {last}", file=sys.stderr)
    return None


def crop_box(im, box, min_px, pad=0.1, size=SIZE):
    """Recorta um quadrado centrado na caixa, com folga, sempre dentro da imagem."""
    W, H = im.size
    xmin, xmax, ymin, ymax = box[0] * W, box[1] * W, box[2] * H, box[3] * H
    bw, bh = xmax - xmin, ymax - ymin
    if min(bw, bh) < min_px:
        return None
    side = int(min(max(bw, bh) * (1 + 2 * pad), W, H))
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    left = int(min(max(cx - side / 2, 0), W - side))
    top = int(min(max(cy - side / 2, 0), H - side))
    return im.crop((left, top, left + side, top + side)).resize((size, size), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="número de imagens-fonte")
    ap.add_argument("--max-per-image", type=int, default=4)
    ap.add_argument("--min-frac", type=float, default=0.08, help="lado mínimo da caixa, fração da imagem")
    ap.add_argument("--min-px", type=int, default=40, help="lado mínimo do recorte, em pixels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    label = apple_label()
    print(f"label Apple = {label}", flush=True)
    boxes = collect_boxes(label, args.min_frac)
    print(f"imagens com maçã (caixa válida): {len(boxes)}", flush=True)

    ids = sorted(boxes)
    pick = rng.sample(ids, min(args.n, len(ids)))
    meta = collect_meta(set(pick))
    print(f"metadados encontrados para {len(meta)}/{len(pick)} imagens", flush=True)

    blob, items = bytearray(), []
    for k, iid in enumerate(pick, 1):
        im = fetch_img(iid)
        if im is None:
            continue
        chosen = boxes[iid][:]
        rng.shuffle(chosen)
        for box in chosen[: args.max_per_image]:
            crop = crop_box(im, box, args.min_px)
            if crop is None:
                continue
            raw = crop.tobytes()
            assert len(raw) == SIZE * SIZE * 3
            m = meta.get(iid, {})
            items.append({
                "id": len(items), "image_id": iid, "box": list(box),
                "offset": len(blob), "bytes": len(raw),
                "license": m.get("license", "desconhecida"),
                "author": m.get("author", ""),
                "landing": m.get("landing", ""),
            })
            blob += raw
        if k % 100 == 0:
            print(f"{k}/{len(pick)} imagens, {len(items)} amostras", flush=True)

    if not items:
        print("nenhuma amostra gerada", file=sys.stderr)
        sys.exit(1)

    with open(os.path.join(args.out, "dataset_openimages_apples.bin"), "wb") as f:
        f.write(bytes(blob))
    with open(os.path.join(args.out, "manifest_openimages_apples.json"), "w") as f:
        json.dump({"size": SIZE, "count": len(items), "label": label,
                   "source": "Open Images V4 (2018_04), train, bbox Apple",
                   "items": items}, f, indent=2, ensure_ascii=False)

    seen = {}
    for it in items:
        seen.setdefault(it["image_id"], it)
    lines = ["# Open Images — maçãs (atribuição)", "",
             "Cada imagem abaixo deu origem a até 4 amostras de maçã. Licenças conforme o Open Images.", ""]
    for iid, it in sorted(seen.items()):
        lines.append(f"- {iid} — licença: {it['license']} — autor: {it['author'] or 'n/d'} — {it['landing'] or 'n/d'}")
    with open(os.path.join(args.out, "SOURCES_openimages.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"pronto: {len(items)} amostras de {len(seen)} imagens", flush=True)


if __name__ == "__main__":
    main()
