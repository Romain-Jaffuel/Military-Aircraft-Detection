# Case study — A10 on `fighter_video3`

The A-10 is the clearest single case for judging what the video-enrichment pipeline actually buys.
It is one of the 37 classes that received auto-labeled frames, it scores well on still images, and it
is almost entirely missed in one short shot of the demo video. Both facts have the same explanation.

## What the class looks like in the data

| | Images | Instances |
|---|---:|---:|
| Kaggle train | 322 | 539 |
| Kaggle val | 64 | 96 |
| Kaggle test | 68 | 95 |
| Auto-labeled video frames (train only) | 213 | 240 |

The video pass adds 66% more A10 images.

## On still images, the class is healthy

AP50-95 on the held-out test split: **V1 0.683 → V2 0.721, +0.038**. Above the +0.037 average of the
enriched classes, so nothing anomalous here.

## On the video, it is nearly invisible

The A-10 is on screen from 2.73 s to 3.87 s — frames 82 to 115, 34 frames — filmed from a low rear
quarter, in near darkness: **mean luminance 36.7 / 255**.

![V1 and V2 on the A10 shot](figures/a10_video3.jpg)

At `conf≥0.25`, over those 34 frames:

| | Frames with a box | Frames called A10 | Best A10 conf | What it called the aircraft instead |
|---|---:|---:|---:|---|
| V1 | 11 | **0** | — | F18 ×5, E7 ×3, Be200 ×2, An72 ×1 |
| V2 | 17 | **3** | 0.95 | F16 ×8, F14 ×5 |

Lowering the threshold to 0.10 does not give V1 a single A10. What fails is classification, not
detection: V2 puts a box on the aircraft in half the frames and still names it a fighter jet.

## Is it the darkness or the viewpoint?

Re-running the same 34 frames through four variants:

| Variant | V1 A10 boxes | V2 A10 boxes |
|---|---:|---:|
| as is | 0 | 4 |
| brightened (+60) | 0 | **8** |
| CLAHE auto-contrast | 0 | 1 |
| mirrored | 0 | 5 |

For **V1 the answer is neither** — no amount of exposure correction produces an A10, so this rear
silhouette is simply outside what it learned. For **V2 exposure is part of it**: brightening doubles
the hits. The video frames moved the class from "unrecognizable" to "recognizable when lit".

## Why V2 does better — and why the gain is limited

Re-running V1 over the 213 frames it auto-labeled reproduces 228 boxes. **V1 itself called only 67%
of them A10**; the rest it called C17 ×13, C390 ×8, Su25 ×7, RQ4 ×5, V22 ×5, and others. The folder
name overrode every one of them.

That is the mechanism behind the whole experiment: the pipeline feeds V2 precisely the views V1 gets
wrong, with the correct label attached, as long as V1's *box* is right. Classification errors become
training signal; localization errors do not.

The limit is coverage. The A-10 video frames average 121 / 255 luminance and the Kaggle A10 images
135 / 255, against 37 / 255 in this shot. The pipeline never supplied a dark, motion-blurred rear
view, so V2 cannot produce one.

## The cost side: what those 240 boxes contain

![Sample of the auto-labeled A10 frames](figures/a10_training_frames.jpg)

Of the 240 A10 video boxes, **36% cover more than half the frame and 22% more than 85%**. In a random
sample of ten frames, half show no aircraft at all: a pilot's helmet, a flight vest, ground crew in
front of an "A10 THUNDERBOLT II" title card. All of them are labeled A10 with full confidence.

So roughly a third of the supervision added for this class is wrong, and the class still gains
0.038 AP. The pipeline is robust to that level of label noise, which is worth knowing, but it is not
a reason to leave it unfiltered.

## Aggregating over the shot recovers the answer

Treating the 34 frames as one shot and voting:

| Strategy | V1 verdict | V2 verdict |
|---|---|---|
| majority of detections | F18 (5) | F16 (8) — wrong |
| sum of confidences | F18 (2.97) | F16 (2.68) — wrong |
| **max confidence** | F18 (0.91) | **A10 (0.95)** — right |

A single high-confidence frame carries the correct class while the noisy majority does not. For V1 no
strategy helps, since A10 never appears at all. If this detector were used on video, picking the
shot's label by peak confidence rather than by frame count would be the cheapest available fix.

## What this says about the pipeline

- It works through **viewpoint coverage, not label quality**: a third of the added boxes are junk and
  the class still improves.
- Its reach stops at the source material. Nothing in the YouTube footage resembles this shot, so the
  gain does not transfer to it.
- Per-frame class output is unstable by nature; any video use needs temporal aggregation on top.
- The obvious next step is filtering, not more frames: dropping boxes above ~85% of the frame area
  would remove the title cards and cockpit close-ups at almost no cost in real examples.

Numbers produced by the scripts described in the repository README; raw per-frame detections for this
shot are reproducible with `predict(conf=0.10, agnostic_nms=True)` on `test_data/fighter_video3.mp4`.
