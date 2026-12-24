# Do world-model components bind objects? A matched-occlusion test in video, 3D and multimodal models

Code, results and paper for a contribution to Direction 5, problem **P3** ("Models may not bind entities compositionally") of the Elemental Research working paper *Open Problems in World Models and Interpretability*.

**Paper:** [`paper/p3_binding.pdf`](paper/p3_binding.pdf)

## Questions

P3 asks whether world models represent a scene as bound, reusable objects or as an entangled whole that fails under novel combinations. We study the most basic binding an agent needs, an object's identity tied to its location:

- **Q1.** Does the model bind each object's identity to its location, in a form that transfers to new combinations of objects?
- **Q2.** Do the model's predictions depend on that binding?
- **Q3.** Is the binding updated when an object moves?

## Answers

In the pretrained video encoders we test, an object's identity is bound to its location in a form that transfers to unseen combinations of objects, and V-JEPA's latent predictor carries this binding into its forecast; a recurrent 3D model holds it only briefly. When the object moves, even in full view, no model tested updates the binding, although the video encoders and the video-language model represent the movement.

- **Q1: Yes.** Video encoders keep which colour went behind which wall for at least 36 hidden frames (75–95%; guessing scores 50%), and the binding transfers to a colour pair never seen in training (70–95%). A recurrent 3D model (CUT3R) holds the binding only for a few frames.
- **Q2: Partly** (tested in V-JEPA, the only tested models that forecast frames).
  - The forecast carries the binding, spread across the context. Removing it from the hidden phase, or from the visible history, halves it in the forecast. Keeping it only in the wall tokens leaves 4–5%.
  - The binding survives a 24-frame latent rollout.
  - But it barely shapes what the forecast expects when the walls fall. V-JEPA 2.1 favours the true arrangement by a minute margin (63–68% of scenes); V-JEPA 2 not at all.
- **Q3: No.** When a ball crosses to the other wall in full view, the binding does not follow it, not even to where the ball was last seen.
  - When the walls fall, V-JEPA 2.1's forecast does not expect the balls where they went (45–50% of 88 scenes). The same test does detect its expectation when the balls stay put.
  - The crossing itself is represented: probes trained on crossing clips decode it from all three video encoders (up to 75–77%) and from SmolVLM2 (98%). SmolVLM2's spoken answer is still at chance, although it names the visible balls' colours (99–100%) and answers correctly when the balls stay put (100%).

## Scope within world models

The working paper defines a world model as an action-conditioned simulator. It analyses that simulator through a shared operator: an encoder (C1), a latent state and memory (C2), a transition operator (C3) and further parts. We test models that instantiate these parts:

| Model | Type | Operator part |
|---|---|---|
| V-JEPA 2-L, V-JEPA 2.1-L | latent video predictor (the working paper cites V-JEPA 2 as a predictive world model for robot planning) | encoder (C1), transition (C3), rollout (C5) |
| VideoMAE-L | masked video encoder | encoder (C1) |
| CUT3R | recurrent 3D reconstruction | state and memory (C2) |
| SmolVLM2-2.2B | video-language model (a sequence model that may hold an implicit world model) | state (C2), consumer (C6) |
| DINOv2-L, random weights | controls | — |

None of these models is action-conditioned, so the results concern the encoder, the memory and the action-free transition, not the action interface (C4). The next test is an action-conditioned model such as V-JEPA 2-AC, in scenes where the agent's own actions move an object out of sight.

## How we ask

While objects are visible, a probe can read colour and location from the current frame without any binding, so we hide them. We render matched pairs of clips that are pixel-identical once the objects are hidden and differ only in which colour went behind which wall. At a hidden frame, only a stored binding can tell the two clips apart. We test one form of binding, identity to location, with two objects. The benchmark has two conditions:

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

The scores are within-scene two-alternative forced-choice accuracy (%), where chance is 50%. Tracking cells give the linear / one-hidden-layer probe. Bold marks results above a permutation null at p ≤ 0.04. SmolVLM2 is read at layer 24, at the answer position. DINOv2 sees a single frame, and the two clips' frames are identical, so it scores exactly 50.

In the reveal test the walls fall, and each cell gives the share of scenes in which the true context predicts the revealed balls better (causal targets):

| | V-JEPA 2 | V-JEPA 2.1 |
|---|---|---|
| Static set (60 scenes) | 48–62% (n.s.) | **63–68%** (p ≤ 0.03) |
| Tracking set (88 scenes) | 41–49% (n.s.) | 45–50% (n.s.) |

## Repository layout

```
paper/            p3_binding.tex / .pdf, figures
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

Outputs go to `out/`. The analyses print the tables and write JSON next to the features; `results/` holds the copy used in the paper.

On one RTX 3050, rendering takes about 8.5 hours on CPU with 4 workers, plus about 6 hours for the reveal extension. Feature extraction takes about 3 hours, and the reveal test about 3 more for V-JEPA 2.1, whose causal targets need many passes of the ViT-G teacher. The permutation tests take about 20 minutes per subset on 16 cores.

To rerun single steps, `python scripts/probe/pair_robust.py --subset all` rebuilds the tracking-set table from extracted features, and `python scripts/make_figure.py` redraws the results figure from `results/`.

V-JEPA 2-L and V-JEPA 2.1-L come from the `vjepa2` hub; `MCG-NJU/videomae-large`, `facebook/dinov2-large` and `HuggingFaceTB/SmolVLM2-2.2B-Instruct` come from Hugging Face. CUT3R uses the 224 linear-head checkpoint, loaded with a restricted unpickler (`scripts/probe/safe_ckpt.py`) that admits only tensor and container types.

## Notes on the protocol

Features at a hidden frame use only frames up to that frame. The final block and the final layer were fixed before the tracking-set analysis; SmolVLM2 layer 18 is reported as exploratory.

The tracking set uses two probes. A probe trained on the static set and transferred unchanged asks whether the binding code follows the object; a probe trained on crossing clips asks whether the crossing is decodable at all.

The permutation null exchanges the two clips of random scenes and reruns the cross-validation (`pair_robust.py`).

## License

MIT (see `LICENSE`). Third-party models and code keep their own licenses.
