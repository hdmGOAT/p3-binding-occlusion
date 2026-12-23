"""Internal probe of a video VLM (SmolVLM2-2.2B) on the P3 colour-pairing set: multimodal internals, not behaviour.

Same input as pair_vlm.py (16 frames ending at the query, then the tail question). Hidden states of the language
model at 4 depths, pooled over (a) the last frame's image tokens (hidden frame: identical across P and Q, so any
difference is retrieved from earlier frames through causal attention) and (b) the final prompt token (the answer
position). Then the within-scene 2AFC probe (pair_analyze.probe_2afc), CV by scene, and transfer from the pairing
set to the cross set (does the internal code follow a ball that crossed?).

    python scripts/probe/pair_vlm_probe.py
"""
import json
import pathlib
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pair_analyze import PALETTE, probe_2afc, fmt  # noqa: E402
from pair_vlm import MODEL, Q_TAIL  # noqa: E402

POS = ("last_frame", "answer")


def extract(root, vars_, proc, model, layers, img_id, frames=16, done=None):
    out = dict(done or {})
    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists() and d.name not in out)
    clock = time.time()
    for n, d in enumerate(scenes):
        p = json.loads((d / vars_[0] / "meta.json").read_text())["params"]
        feats = np.zeros((2, len(layers), 2, model.config.text_config.hidden_size), np.float32)
        for vi, v in enumerate(vars_):
            files = sorted((d / v).glob("rgba_*.png"))
            idx = np.unique(np.linspace(0, len(files) - 1, frames).round().astype(int))
            imgs = [Image.open(files[i]).convert("RGB") for i in idx]
            content = [{"type": "text", "text": f"These are {len(imgs)} frames of a video, in order."}]
            content += [{"type": "image"} for _ in imgs] + [{"type": "text", "text": Q_TAIL}]
            prompt = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
            inp = proc(text=prompt, images=[imgs], do_image_splitting=False, return_tensors="pt").to("cuda", torch.bfloat16)
            with torch.no_grad():
                hs = model(**inp, output_hidden_states=True).hidden_states
            ids = inp["input_ids"][0]
            im = torch.nonzero(ids == img_id).flatten()
            last = im[-(len(im) // len(imgs)):]  # image tokens of the last frame
            for li, l in enumerate(layers):
                h = hs[l][0].float()
                feats[vi, li, 0] = h[last].mean(0).cpu().numpy()
                feats[vi, li, 1] = h[-1].cpu().numpy()
        out[d.name] = dict(feats=feats, pair=p["pair"])
        print(f"{root.name} scene {n + 1}/{len(scenes)} ({(time.time() - clock) / (n + 1):.1f}s/scene)", flush=True)
    return out


def main():
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.image_processor.do_image_splitting = False
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    nl = model.config.text_config.num_hidden_layers
    layers = sorted({nl // 4, nl // 2, 3 * nl // 4, nl})
    img_id = model.config.image_token_id
    sets = {"pair": (pathlib.Path("out/pair_v1"), ("P", "Q")), "cross": (pathlib.Path("out/cross_v1"), ("X", "Y"))}
    F = {}
    for k, (root, vars_) in sets.items():
        cache = root / "feats" / "smolvlm2_probe.npz"
        done = np.load(cache, allow_pickle=True)["data"].item() if cache.exists() else {}
        F[k] = extract(root, vars_, proc, model, layers, img_id, done=done)
        if len(F[k]) > len(done):
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, data=np.array(F[k], dtype=object))
    del model
    torch.cuda.empty_cache()
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    res = {}
    print(f"\nSmolVLM2 internal probe; layers {layers}; 2AFC, chance 50%")
    for k in ("pair", "cross"):
        names = sorted(F[k])
        pairs = np.array([[PALETTE.index(c) for c in F[k][s]["pair"]] for s in names])
        yA = np.stack([pairs[:, 0], pairs[:, 1]], 1)
        for pi, pos in enumerate(POS):
            row = [probe_2afc(np.stack([F[k][s]["feats"][:, li, pi] for s in names]), None, yA, pairs)
                   for li in range(len(layers))]
            res[f"{k}_cv_{pos}"] = [float(np.nanmean(c)) for c in row]
            print(f"  {k:>5} CV  {pos:>10}: " + "  ".join(f"L{l} {fmt(c)}" for l, c in zip(layers, row)))
    # transfer pair -> cross
    tr = sorted(F["pair"])
    te = sorted(F["cross"])
    for pi, pos in enumerate(POS):
        row = []
        for li in range(len(layers)):
            X = np.concatenate([F["pair"][s]["feats"][:, li, pi] for s in tr])
            y = np.concatenate([[PALETTE.index(c) for c in F["pair"][s]["pair"]] for s in tr])
            clf = make_pipeline(StandardScaler(), PCA(32), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
            clf.fit(X, y)
            cls = list(clf.classes_)
            c = []
            for s in te:
                c1, c2 = (PALETTE.index(x) for x in F["cross"][s]["pair"])
                L = clf.decision_function(F["cross"][s]["feats"][:, li, pi])
                sc = L[:, cls.index(c1)] - L[:, cls.index(c2)]
                c.append(float(sc[0] > sc[1]))
            row.append(np.array(c))
        res[f"transfer_{pos}"] = [float(c.mean()) for c in row]
        print(f"  transfer pair->cross {pos:>10}: " + "  ".join(f"L{l} {fmt(c)}" for l, c in zip(layers, row)))
    pathlib.Path("out/pair_v1/vlm_probe_smolvlm2.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
