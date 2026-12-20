# Team sketch: two-branch recognition

![Team sketch, redrawn](diagram.svg)

This is a clean redraw of the team's hand-drawn sketch. The original photo is `eskiz.png` in this
folder. PNG files are git-ignored, so the photo stays local.

## How we read the sketch

```
User → Photo
  ├─ "pest detection"    → Few-shot  → compare with the most similar photos ─┐
  └─ "feature detection" → Zero-shot → compare with information ─────────────┴→ Classify the pest
```

### Left branch: few-shot

The photo is turned into an embedding and compared with a small set of example photos per species,
for example the nearest neighbours or the mean of each species.

- A new species needs only a few photos, not a retrain.
- The label "pest detection" probably means finding the pest in the photo first. That matters for
  small pests such as aphids, mites and thrips, which fill only a small part of a phone photo.

### Right branch: zero-shot

Visible features of the pest are compared with what we know about each species, such as its name and
description, without any example photo of it.

- This covers species we have no photos for. The library lists more species than the model was
  trained on, for example *Tuta absoluta*.

### Output

The two branches meet in one "classify the pest" step.

## Strengths

- **Few-shot makes adding species cheap.** The `prototype` and `kNN` scorers in Hüseyn's engine
  (`../v1-huseyn/`) already compare embeddings with training photos. There they are used only to
  reject unknowns, not to name the species.
- **Zero-shot targets a real gap.** Today the app names a pest that is not in the model's 15
  classes with a wrong species at high confidence. For example, a *Tuta absoluta* photo came back as
  *Delia platura* at 100 % in the app on 2026-12-09. Descriptions exist for these species in
  `pests.csv` of the mobile app; photos do not.

## Open questions in the sketch

1. **Zero-shot needs an image–text model.** DINOv3 (Hüseyn's backbone) only sees images, so "compare
   with information" cannot be done with it. A CLIP-style model that puts images and text in one
   space is needed. BioCLIP is the obvious candidate: it was trained on organisms and works with
   Latin species names.
2. **Zero-shot is weak for look-alike insects.** Text such as "brown, shield-shaped body" rarely
   separates close species. It is safer as a fallback, for species without photos, than as the main
   answer.
3. **How are the two branches combined?** The sketch does not say what happens when the branches name
   different species. This is the most important design decision left open.
4. **There is no "I don't know" and no "retake".** The sketch always ends in a species. That is
   exactly the FastViT failure. Hüseyn's quality gate and unknown rejection should stay.
5. **"Pest detection" as localisation is a good idea**, but it needs a detector. A detector needs
   bounding-box labels, which we do not have yet.

The combined architecture in [`../v2-birlesmis/`](../v2-birlesmis/) answers these points.
