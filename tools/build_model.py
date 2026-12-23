"""Build everything the app needs to recognise things.

  build_model.py convert|text|photos <labels.json> <output dir>   (independent, run in parallel)
  build_model.py calibrate <labels.json> <output dir>             (needs text and photos)

Writes the Core ML image encoder, one text embedding per label, confidence
thresholds measured on labelled photos, and fixtures for the Swift tests.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import timm
import timm.layers
import torch
import torch.nn.functional as F

from decision import Hierarchy

MODEL, WEIGHTS = "ViT-B-16-SigLIP2", "webli"  # Apache-2.0
SURE, LIKELY = 0.95, 0.80  # precision each level has to reach


class Encoder(torch.nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def forward(self, image):
        return F.normalize(self.visual(image), dim=-1)


def prompts(label):
    n, kind = label["name"], label["kind"]
    out = [f"a photo of a {n}.", f"a close-up photo of a {n}.",
           f"a photo of a {n}, a type of {kind}." if kind else f"this is a photo of a {n}."]
    return out + [f"a photo of a {a}." for a in label["aliases"][:1]]


@torch.no_grad()
def embed_labels(model, tokenizer, labels):
    texts, owner = [], []
    for i, l in enumerate(labels):
        for p in prompts(l):
            texts.append(p)
            owner.append(i)
    chunks = [F.normalize(model.encode_text(tokenizer(texts[i:i + 256])), dim=-1)
              for i in range(0, len(texts), 256)]
    total = torch.zeros(len(labels), chunks[0].shape[1])
    total.index_add_(0, torch.tensor(owner), torch.cat(chunks))
    return F.normalize(total, dim=-1).numpy()


def convert(encoder, size, path):
    import coremltools as ct
    import coremltools.optimize.coreml as cto

    traced = torch.jit.trace(encoder, torch.zeros(1, 3, size, size))
    ml = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=(1, 3, size, size), scale=1 / 127.5,
                             bias=[-1, -1, -1], color_layout=ct.colorlayout.RGB)],
        outputs=[ct.TensorType(name="embedding")],
        minimum_deployment_target=ct.target.iOS17,
    )
    config = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", granularity="per_channel"))
    cto.linear_quantize_weights(ml, config).save(str(path))


def test_photos(count):
    """Labelled photos the thresholds are measured on, as (image, wnid)."""
    from datasets import load_dataset

    wnids = (Path(timm.__file__).parent / "data/_info/imagenet_synsets.txt").read_text().split()
    errors = []
    for repo, split in [("evanarlian/imagenet_1k_resized_256", "val"),
                        ("timm/mini-imagenet", "test")]:
        try:
            ds = load_dataset(repo, split=split).shuffle(seed=0)
        except Exception as e:  # dataset moved or gated: try the next one
            errors.append(f"{repo}: {e}")
            continue
        names = ds.features["label"].names if hasattr(ds.features["label"], "names") else None
        if names and names[0] in wnids:
            lookup = names
        elif names is None or len(names) == 1000:
            lookup = wnids
        else:
            errors.append(f"{repo}: unknown labels {names[:3]}")
            continue
        ds = ds.select(range(min(count, len(ds))))
        return repo, ((r["image"].convert("RGB"), lookup[r["label"]]) for r in ds)
    raise RuntimeError("no test photos: " + "; ".join(errors))


def threshold_for(target, answers):
    """Lowest threshold from which precision stays at or above the target."""
    best = None
    for t in sorted(answers, reverse=True):
        right, given = answers[t]
        if given and right / given >= target:
            best = t
        elif given >= 100:
            break
    if best is None:
        raise RuntimeError(f"no threshold reaches {target:.0%} precision")
    return best


def embed_photos(encoder, preprocess, count):
    repo, photos = test_photos(count)
    feats, wnids, batch = [], [], []

    def flush():
        if batch:
            with torch.no_grad():
                feats.append(encoder(torch.stack(batch)).numpy())
            batch.clear()

    for image, wnid in photos:
        batch.append(preprocess(image))
        wnids.append(wnid)
        if len(batch) == 32:
            flush()
    flush()
    return {"features": np.concatenate(feats), "wnids": np.array(wnids), "repo": repo}


def calibrate(photos, labels, text, base_scale):
    repo = str(photos["repo"])
    index = {l["wnid"]: i for i, l in enumerate(labels) if l["wnid"]}
    cos, truth = photos["features"] @ text.T, np.array([index[w] for w in photos["wnids"]])
    h = Hierarchy(labels)

    # Tune on half of the classes, report on the other half.
    classes = np.random.default_rng(0).permutation(np.unique(truth))
    tuning = np.isin(truth, classes[: len(classes) // 2])

    def nll(scale):
        sample = np.flatnonzero(tuning)[:1000]
        m = h.mass(cos[sample], scale)
        return -np.log(np.clip(m[np.arange(len(sample)), truth[sample]], 1e-9, 1)).mean()

    scale = min((base_scale * f for f in (0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.5)), key=nll)
    grid = [round(x, 3) for x in np.arange(0.30, 0.996, 0.01)]
    tune = {t: [0, 0] for t in grid}
    held = {t: [0, 0, 0] for t in grid}
    for i, row in enumerate(cos):
        m = h.mass(row, scale)
        for t in grid:
            c = h.choose(m, t)
            if c is None:
                continue
            right = c in h.lineage[truth[i]]
            if tuning[i]:
                tune[t][0] += right
                tune[t][1] += 1
            else:
                held[t][0] += right
                held[t][1] += 1
                held[t][2] += c == truth[i]
    sure, likely = threshold_for(SURE, tune), threshold_for(LIKELY, tune)
    n = int((~tuning).sum())
    result = {
        "scale": float(scale), "sure": max(sure, likely), "likely": likely,
        "testPhotos": n, "testSet": repo,
        "surePrecision": held[sure][0] / max(held[sure][1], 1),
        "sureCoverage": held[sure][1] / n,
        "sureExact": held[sure][2] / max(held[sure][1], 1),
        "likelyPrecision": held[likely][0] / max(held[likely][1], 1),
        "likelyCoverage": held[likely][1] / n,
        "top1": float((cos[~tuning].argmax(1) == truth[~tuning]).mean()),
    }
    print("CALIBRATION", json.dumps(result, indent=1))
    return result


def fixtures(encoder, preprocess, labels, text, cal, out):
    """Freely licensed sample photos with the answers Python gives for them."""
    from PIL import Image
    from skimage import data

    h, rows = Hierarchy(labels), []
    for name in ("coffee", "chelsea", "rocket", "astronaut"):
        image = Image.fromarray(getattr(data, name)()).convert("RGB")
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side))
        image.save(out / f"{name}.png")
        with torch.no_grad():
            e = encoder(preprocess(image)[None])[0].numpy()
        m = h.mass(e @ text.T, cal["scale"])
        choice = h.choose(m, cal["likely"])
        rows.append({"file": name, "embedding": e.tolist(),
                     "choice": -1 if choice is None else choice,
                     "mass": 0 if choice is None else float(m[choice])})
        print("FIXTURE", name, "->", None if choice is None else labels[choice]["name"],
              [(labels[i]["name"], round(float(m[i]), 2)) for i in np.argsort(-m)[:6]])
    (out / "fixtures.json").write_text(json.dumps(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["convert", "text", "photos", "calibrate"])
    ap.add_argument("labels")
    ap.add_argument("out", type=Path)
    ap.add_argument("--images", type=int, default=6000)
    args = ap.parse_args()

    import open_clip
    timm.layers.set_fused_attn(False)
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=WEIGHTS)
    model.eval()
    encoder = Encoder(model.visual).eval()
    labels = json.loads(Path(args.labels).read_text())

    app, tests, work = args.out / "app", args.out / "tests", args.out / "work"
    for d in (app, tests, work):
        d.mkdir(parents=True, exist_ok=True)

    if args.part == "convert":
        print("preprocess", preprocess)
        convert(encoder, 224, app / "ItemEncoder.mlpackage")
    elif args.part == "text":
        text = embed_labels(model, open_clip.get_tokenizer(MODEL), labels)
        text.astype("<f2").tofile(app / "embeddings.bin")
    elif args.part == "photos":
        np.savez(work / "photos.npz", **embed_photos(encoder, preprocess, args.images))
    else:
        text = np.fromfile(app / "embeddings.bin", "<f2").reshape(len(labels), -1).astype(np.float32)
        cal = calibrate(np.load(work / "photos.npz"), labels, text, model.logit_scale.exp().item())
        (app / "calibration.json").write_text(json.dumps(cal, indent=1))
        (app / "labels.json").write_text(json.dumps([
            {"name": l["display"], "ancestors": l["ancestors"], "depth": l["depth"]} for l in labels]))
        fixtures(encoder, preprocess, labels, text, cal, tests)


if __name__ == "__main__":
    main()
