"""Behavioural read-out of the P3 colour-pairing set with a video VLM (multimodal arm of Direction 5).

The model sees frames 1..e of a clip (e = the last frame of the clip, or a visible frame for the positive control;
past-only by construction: the clip ends at the query) and is asked which colour ball is behind the left wall
(tail) or is on the left (visible control). Scored without generation: the next-token log-probabilities of the
four colour words after the prompt. Within-scene 2AFC as for the probes: correct if
s(P) > s(Q), s = logp(c1) - logp(c2), where P has c1 behind the left wall. Also reports the plain argmax accuracy.

    python scripts/probe/pair_vlm.py out/pair_v1 --frames 16
    python scripts/probe/pair_vlm.py out/cross_v1 --vars X,Y --frames 16
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch
from PIL import Image

PALETTE = ("red", "yellow", "green", "blue")
MODEL = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
Q_TAIL = ("Two balls rolled behind the two walls and are now hidden. Which colour is the ball behind the LEFT wall? "
          "Answer with one word: red, yellow, green or blue.")
Q_VIS = "Which colour is the ball on the LEFT? Answer with one word: red, yellow, green or blue."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--vars", default="P,Q")
    ap.add_argument("--frames", type=int, default=16, help="frames sampled evenly from 1..e")
    a = ap.parse_args()
    V = a.vars.split(",")
    root = pathlib.Path(a.root)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.image_processor.do_image_splitting = False  # one 384-px view per frame (tiling 16 frames does not fit 8 GB)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    tok = proc.tokenizer
    cand = {c: sorted({tok.encode(w, add_special_tokens=False)[0] for w in (c, c.capitalize(), " " + c, " " + c.capitalize())})
            for c in PALETTE}

    def score(d, v, e, question):
        files = sorted((d / v).glob("rgba_*.png"))[:e]
        idx = np.unique(np.linspace(0, len(files) - 1, min(a.frames, len(files))).round().astype(int))
        imgs = [Image.open(files[i]).convert("RGB") for i in idx]
        content = [{"type": "text", "text": f"These are {len(imgs)} frames of a video, in order."}]
        content += [{"type": "image"} for _ in imgs] + [{"type": "text", "text": question}]
        prompt = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        inp = proc(text=prompt, images=[imgs], do_image_splitting=False, return_tensors="pt").to("cuda", torch.bfloat16)
        with torch.no_grad():
            lp = torch.log_softmax(model(**inp).logits[0, -1].float(), -1)
        return {c: float(lp[ids].logsumexp(0)) for c, ids in cand.items()}

    scenes = sorted(d for d in (root / "scenes").iterdir() if (d / "DONE").exists())
    rows, clock = [], time.time()
    for n, d in enumerate(scenes):
        p = json.loads((d / V[0] / "meta.json").read_text())["params"]
        c1, c2 = p["pair"]  # V[0] has c1 behind / entering on the left
        nf = 64
        rec = dict(scene=d.name, pair=[c1, c2])
        for cond, e, q in (("vis", 4, Q_VIS), ("tail", nf, Q_TAIL)):
            s = {v: score(d, v, e, q) for v in V}
            rec[cond] = s
            rec[cond + "_2afc"] = float((s[V[0]][c1] - s[V[0]][c2]) > (s[V[1]][c1] - s[V[1]][c2]))
            # plain answer: argmax colour; correct colour on the left is c1 in V[0] and c2 in V[1] (tail);
            # for the visible control the left ball's colour is the entry colour (c1 in both for the cross set)
            want = {V[0]: c1, V[1]: c2 if (cond == "tail" or "entry" not in p) else c1}
            rec[cond + "_acc"] = float(np.mean([max(s[v], key=s[v].get) == want[v] for v in V]))
        rows.append(rec)
        print(f"scene {n + 1}/{len(scenes)} {d.name} vis 2AFC {rec['vis_2afc']:.0f} tail 2AFC {rec['tail_2afc']:.0f} "
              f"({(time.time() - clock) / (n + 1):.0f}s/scene)", flush=True)
    for cond in ("vis", "tail"):
        c = np.array([r[cond + "_2afc"] for r in rows])
        acc = np.array([r[cond + "_acc"] for r in rows])
        print(f"{cond}: 2AFC {100 * c.mean():.1f}% (n={len(c)}), answer accuracy {100 * acc.mean():.1f}%")
    dst = root / "vlm_smolvlm2.json"
    dst.write_text(json.dumps(rows, indent=1))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
