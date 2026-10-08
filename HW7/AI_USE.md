# AI Use — HW7

Shriram Dundigalla · SJSU ID 019099015

## 1. Which parts did you use an assistant for, and which did you write yourself?

I used Cursor as an assistant throughout. The split is by kind of work rather than by file.

**Mine, decided before any code existed:** the experimental design. The decision to hold the
encoder and decoder widths, optimiser, batch size, epoch budget and data order fixed across both
models so that the only differences are the VAE's second head, its sampling step and its KL term —
without that constraint the comparison measures nothing in particular. The choice to summarise
reconstruction in both BCE and MSE, because BCE is what the models optimise and MSE is what is
comparable to other people's numbers. The decision to add a second pair at latent 2 purely to draw
the decoder's whole manifold. Using the posterior mean rather than a sample for the VAE's reported
reconstruction, so the headline number is deterministic. Reporting the interpolation result that
contradicted what I expected instead of dropping it.

**Mine, and the answers in Part 1 in particular.** The three written answers are my own
understanding. The CycleGAN section draws on the model I actually trained for Lab 1, and the
observation in it — that cycle consistency is trivially satisfied by a generator that does too
little, which is what my own content-cosine figures showed — is mine, from my own run.

**Assistant-heavy:** boilerplate. The matplotlib layout for seven figures, the decoded-grid tiling
in figure 7, the `nbformat` scaffolding that assembles the notebook, and the table formatting in
`METRICS.md`.

**Collaborative, and the part I checked hardest:** the evaluation metrics. A reconstruction number
is hard to get wrong — it is a loss you are already computing. Judging *generated* samples is where
a plausible-looking metric can be silently meaningless, and that is exactly what happened, below.

**Mine:** every number in `METRICS.md`, `README.md` and the findings PDF is read off my own
executed run via `results.json`, and the interpretation is my reading of my own figures.

## 2. Name one specific thing the assistant produced that was wrong. Paste the wrong output.

I needed a way to say how good the generated samples were without hand-waving at a figure. The
assistant proposed the mean L2 distance from each generated sample to its nearest real test image —
the idea being that a realistic sample should resemble *some* real garment. On the short run I was
using to shake the notebook out before committing to the full one, it produced this:

```
                                   nearest-real L2
real training images (floor)                 4.001
VAE reconstructions                          3.108
VAE prior samples                            3.124
FC-AE prior samples                          2.934

FC-AE prior samples are 0.94x further from real data than the VAE's
```

Read the table in the direction the metric claims and it says the FC-AE's samples are the **most**
realistic thing in it — closer to real data than the VAE's samples, closer than the VAE's
reconstructions, and closer than actual held-out images of clothing. That is the opposite of what
the samples look like. `figure_4.png` in the committed run shows the FC-AE emitting dark, murky
smears of overlapping garment outlines, all of them much the same, against a VAE panel of
recognisable sneakers, boots, pullovers and trousers. The metric and the picture disagreed
completely, and the metric was the one that was wrong.

## 3. How did you find out? What did the failure look like?

It did not announce itself as an error — there was no exception, and the numbers were all plausible
magnitudes in a sensible order of size. What gave it away was the `real training images (floor)` row
I had asked for as a sanity check. I had expected real images to be the *closest* to real data and
to act as a lower bound that nothing else could beat. They came last. A reference row that loses to
the thing it is supposed to bound is not a surprising result, it is a broken instrument.

So I tested the metric on three inputs whose answers I already knew:

```
  real images                nearest-real L2 0.005
  the mean image repeated    nearest-real L2 3.788
  uniform noise              nearest-real L2 9.977
```

That isolates it. Real images score 0.005 only because they are *in* the reference set and match
themselves, which is why my floor row had to use held-out training images and scored 4.001 instead.
And the middle row is the actual bug: a single constant image — the pixel-wise average of the whole
test set, carrying no information whatsoever — scores 3.788, which **beats real held-out images at
4.001**.

The cause is that nearest-neighbour L2 in pixel space rewards being blurry. A blurred average sits
near the centroid of the data, so it is moderately close to everything and far from nothing. A real
image is very close to a handful of similar images and far from the rest, and because the metric
only reports the minimum it should have won — but on FashionMNIST, where garments are centred
silhouettes on black, the average garment is close enough to every class that the minimum stays
small. Uniform noise scores 9.977, so the metric does detect *noise*; what it cannot detect is
confident mush, which is precisely the FC-AE's failure mode and therefore precisely the case I
needed it for.

## 4. What did you change, and why does your version work?

I threw the distance metric out and replaced it with a reference classifier: a separate
784-256-128-10 MLP, trained once for 5 epochs to 87.01% test accuracy, never trained on either
autoencoder's output. It reports three things about a batch of samples, and the point of using
three is that each one catches something the others miss:

- **confidence**, the mean maximum softmax — does a sample look like *some* specific garment
- **coverage**, the entropy in bits of the predicted-label histogram — are the samples *varied*
- **sharpness**, the mean absolute difference between neighbouring pixels — a blur detector

This cannot be fooled the way L2 was, because a classifier's confidence is not a distance. Confident
mush has no class, so it scores low on confidence no matter how centrally it sits in pixel space,
and the mean image would be assigned to one class and so would score near-zero coverage. The new
table orders itself correctly, and the reference rows now behave:

```
                          confidence  coverage bits  classes  sharpness
real test images               0.867          3.314       10     0.0788
VAE reconstructions            0.854          3.302       10     0.0527
VAE prior samples              0.728          3.256       10     0.0476
FC-AE prior samples            0.443          2.788       10     0.0452
```

Real data is now the ceiling it should have been, reconstructions sit just below it, prior samples
below that, and the FC-AE is last on every column.

Keeping all three columns earned its keep immediately, because it separated two different FC-AE
failures that the single L2 number had merged. Confidence 0.443 says its samples do not look like
any particular garment. Coverage 2.788 bits against the VAE's 3.256 says they are also not varied —
the predicted labels pile into a few classes. That second failure is the autoencoder analogue of
the mode collapse I describe in Part 1, and I would not have found it with a distance metric at all.

The honest limit of my replacement: it is better, not correct. The classifier is only 87.01%
accurate, so its confidence is a noisy instrument, and it can only recognise the ten things it was
trained on — a genuinely novel but perfectly plausible garment would score badly. I report its
accuracy next to every number it produces so the reader can discount accordingly, and I kept the
real-data row in the table permanently rather than treating it as a one-off check, because that row
is what would reveal the same class of breakage next time.

The broader lesson, which cost me a rewrite: a metric needs a case whose answer you already know
before it is allowed to produce a number you don't. The reason this took one diagnostic rather than
a day of confusion is that I had asked for the reference row in the first place.
