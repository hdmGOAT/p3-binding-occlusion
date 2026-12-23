# Probing binding through occlusion in video, 3D and multimodal world models

Code, results and paper for a contribution to Direction 5, problem **P3** ("Models may not bind entities compositionally") of the Elemental Research working paper *Open Problems in World Models and Interpretability*.

**Paper:** [`paper/p3_binding.pdf`](paper/p3_binding.pdf)

## Question

Do world models bind an object's identity to its location, and does that binding follow the object when it moves out of sight?

We test three model families from Direction 5: video encoders (V-JEPA 2, V-JEPA 2.1, VideoMAE), a recurrent 3D model (CUT3R) and a video-language model (SmolVLM2), with single-frame DINOv2 and random weights as controls. We render matched pairs of clips that are **pixel-identical once the objects are hidden** and differ only in which colour went behind which wall. Any difference between the two clips' hidden-frame representations therefore comes from memory of the binding. The benchmark has two conditions:

- **Last-seen set (60 scenes).** Two balls roll behind two identical walls and stop there. In the matched clip the colours are swapped.
- **Tracking set (120 scenes).** Each colour enters from a fixed side. The two clips differ only in whether each ball stops behind its near wall or crosses, unseen, to the far one. A memory of where each colour entered scores at chance.

![Sample stimuli](paper/fig_scenes.png)

*Top: a last-seen scene; P and Q swap the colours. Bottom: a tracking scene; in Y each ball crosses to the far wall while hidden. Frames outlined in blue are pixel-identical between the two clips.*

## Main results

| | V-JEPA 2 | V-JEPA 2.1 | VideoMAE | DINOv2 (frame) | Random weights | CUT3R | SmolVLM2 |
|---|---|---|---|---|---|---|---|
| Last-seen, 36 frames after hiding | 75 | 95 | 88 | 50 | 52 | 53 | — |
| Last-seen, unseen colour pair | 83 | 95 | 70 | 50 | 50 | — | — |
| Tracking, main-set probe transferred | 56 / 56 | 51 / 47 | 58 / 52 | 50 | 53 / 50 | 49 / 41 | 22 / 21 |
| Tracking, probe trained on crossing clips | **68 / 77** | 58 / **75** | **66 / 75** | 50 | 52 / 57 | 58 / 52 | **90 / 98** |

The scores are within-scene two-alternative forced-choice accuracy (%), where chance is 50%. Tracking cells give the linear / one-hidden-layer probe. **Bold** marks results above a permutation null at p ≤ 0.04. SmolVLM2 is read at layer 24, at the answer position.

**In brief:** current video, 3D and multimodal models bind an object to the place they last saw it, not to where it is. The information needed to update the binding is represented, but it does not enter the binding.

1. **Binding at an instant is present and used.**
   - The video encoders keep which colour went behind which wall for 36 hidden frames.
   - Transplanting the walls' tokens moves the V-JEPA forecast 5× more than random tokens.
   - The binding survives a 24-frame latent rollout.
2. **The binding does not follow a hidden object.** When a ball crosses while hidden, the transferred probe stays at chance in every video encoder.
3. **The crossing is represented but not used.** Probes trained on crossing clips recover it in all three video encoders, and most strongly in SmolVLM2 (98%), whose spoken answer is still at chance.

## Repository layout

```
paper/            p3_binding.tex / .pdf, fig_results.pdf
results/          result files behind every number in the paper (JSON + logs)
scripts/kubric/   scene generators (run inside the Kubric Docker image) and build driver
scripts/probe/    feature extraction, probes, permutation tests, VLM and CUT3R read-outs
scripts/run_all.sh        end-to-end reproduction
scripts/make_figure.py    results figure from results/ (no GPU)
scripts/make_scene_figure.py  sample-stimuli figure (needs rendered scenes in out/)
```

Rendered clips and features are not included. Clips are regenerated exactly from the seeds (seed = 1000 + scene id). The renderer's leak check confirms that matched hidden frames are pixel-identical.

## Reproducing

Requirements:
- A CUDA GPU with 8 GB (tested on an RTX 3050).
- Docker, for Kubric.
- Python 3.11.

```bash
pip install -r requirements.txt
git clone https://github.com/facebookresearch/vjepa2 ../vjepa2      # V-JEPA 2 / 2.1 hub code and weights
git clone https://github.com/CUT3R/CUT3R ../CUT3R                   # own environment; weights: src/cut3r_224_linear_4.pth
export VJEPA2_ROOT=../vjepa2 CUT3R_ROOT=../CUT3R
bash scripts/run_all.sh
```

**Paths.** Outputs go to `out/`. The analyses print the tables and write JSON next to the features. `results/` holds the copy used in the paper.

**Run times on one RTX 3050:**
- Rendering takes about 8.5 hours on CPU with 4 workers.
- Feature extraction takes about 3 hours.
- The permutation tests take about 20 minutes per subset on 16 cores.

**Individual pieces:**
- `python scripts/probe/pair_robust.py --subset all` reruns the tracking-set table from extracted features.
- `python scripts/make_figure.py` redraws the results figure from `results/`.

**Third-party models:**
- V-JEPA 2-L and V-JEPA 2.1-L come via the `vjepa2` hub.
- `MCG-NJU/videomae-large`, `facebook/dinov2-large` and `HuggingFaceTB/SmolVLM2-2.2B-Instruct` come from Hugging Face.
- CUT3R uses the 224 linear-head checkpoint. It is loaded with a restricted unpickler (`scripts/probe/safe_ckpt.py`) that admits only tensor and container types.

## Notes on the protocol

- **Past-only reads.** Features at a hidden frame use only frames up to that frame.
- **Pre-specified read-out.** The final block and the final layer were fixed before the tracking-set analysis. SmolVLM2 layer 18 is reported as exploratory.
- **Two probes on the tracking set:**
  - a probe trained on the last-seen set and transferred unchanged, which asks whether the binding code follows the object;
  - a probe trained on crossing clips, which asks whether the crossing is decodable at all.
- **Permutation null.** It exchanges the two clips of random scenes and reruns the cross-validation (`pair_robust.py`).

## License

MIT (see `LICENSE`). Third-party models and code keep their own licenses.
