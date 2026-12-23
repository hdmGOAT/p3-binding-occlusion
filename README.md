# Probing binding through occlusion in video, 3D and multimodal world models

Code, results and paper for a contribution to Direction 5, problem **P3** ("Models may not bind entities compositionally") of the Elemental Research working paper *Open Problems in World Models and Interpretability*.

**Paper:** [`paper/p3_binding.pdf`](paper/p3_binding.pdf)

## Questions

P3 asks whether world models represent scenes as bound, reusable objects. For a model that must act on objects it cannot see, that comes down to three questions:

- **Q1.** Does the model bind each object's identity to its location?
- **Q2.** Do its predictions use that binding?
- **Q3.** Does the binding follow an object that moves while out of sight?

## Answers

**In brief:** current video, 3D and multimodal models bind an object's identity to its location, and their predictions depend on that binding. But the binding is not updated when the object moves, even when the move is seen. The information needed to update it is represented; it just doesn't enter the binding.

- **Q1: Yes.** Video encoders keep which colour went behind which wall for 36 hidden frames. A recurrent 3D model holds the binding only briefly.
- **Q2: Yes, where we can test it (V-JEPA).** The binding is spread across the predictor's context:
  - Removing it from the hidden phase, or from the visible history, halves the binding in the forecast; keeping it only in the wall tokens leaves 4–5%.
  - Transplanting the walls' tokens moves the forecast 5× more than random tokens.
  - The binding survives a 24-frame latent rollout.
  - But it barely shapes what the forecast expects when the walls fall: V-JEPA 2.1 favours the true arrangement by a minute margin (63–68% of scenes), V-JEPA 2 not at all.
- **Q3: No.** When a ball crosses to the other wall in full view, the binding code does not follow it, not even to where it was last seen.
  - The crossing itself is still represented: it can be decoded from all three video encoders, and from SmolVLM2 at 98%.
  - SmolVLM2's spoken answer is still at chance.
  - In a reveal test (the walls fall), V-JEPA 2.1's forecast does not expect the balls where they went (45–50% of 88 scenes), although the same test detects its expectation when the balls stay put.

## How we ask

We test three model families from Direction 5: video encoders (V-JEPA 2, V-JEPA 2.1, VideoMAE), a recurrent 3D model (CUT3R) and a video-language model (SmolVLM2), with single-frame DINOv2 and random weights as controls. We render matched pairs of clips that are **pixel-identical once the objects are hidden** and differ only in which colour went behind which wall. Any difference between the two clips' hidden-frame representations therefore comes from memory of the binding. The benchmark has two conditions:

- **Static set (60 scenes).** Two balls roll behind two identical walls and stop there. In the matched clip the colours are swapped.
- **Tracking set (120 scenes).** Each colour enters from a fixed side. The two clips differ only in whether each ball stops behind its near wall or crosses the gap, in view, to the far one. A memory of where each colour entered scores at chance; a code that follows the ball, or records where it was last seen, does not.

![Sample stimuli](paper/fig_scenes.png)

*Top: a static scene; P and Q swap the colours. Bottom: a tracking scene; in Y each ball crosses in view to the far wall. Frames outlined in blue are pixel-identical between the two clips.*

## Main results

| | V-JEPA 2 | V-JEPA 2.1 | VideoMAE | DINOv2 (frame) | Random weights | CUT3R | SmolVLM2 |
|---|---|---|---|---|---|---|---|
| Static, 36 frames after hiding | 75 | 95 | 88 | 50 | 52 | 53 | — |
| Static, unseen colour pair | 83 | 95 | 70 | 50 | 50 | — | — |
| Tracking, static-set probe transferred | 56 / 56 | 51 / 47 | 58 / 52 | 50 | 53 / 50 | 49 / 41 | 22 / 21 |
| Tracking, probe trained on crossing clips | **68 / 77** | 58 / **75** | **66 / 75** | 50 | 52 / 57 | 58 / 52 | **90 / 98** |

The scores are within-scene two-alternative forced-choice accuracy (%), where chance is 50%. Tracking cells give the linear / one-hidden-layer probe. **Bold** marks results above a permutation null at p ≤ 0.04. SmolVLM2 is read at layer 24, at the answer position.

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
  - a probe trained on the static set and transferred unchanged, which asks whether the binding code follows the object;
  - a probe trained on crossing clips, which asks whether the crossing is decodable at all.
- **Permutation null.** It exchanges the two clips of random scenes and reruns the cross-validation (`pair_robust.py`).

## License

MIT (see `LICENSE`). Third-party models and code keep their own licenses.
