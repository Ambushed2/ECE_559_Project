# Design decisions in the code

Every choice below is one you may be asked to defend. Each has the reason it was
made and what the alternative would be. Items marked UNTUNED were set to common
defaults and have not been checked on the full-size network.

## Dataset (`src/dominoes.py`)

| Decision | Reason | Alternative |
|---|---|---|
| MNIST {0,1} on top, CIFAR-10 {car, truck} below, label from the bottom | Matches Kirichenko et al. (2022), Section 4 | `core="mnist"` for the swap experiment |
| 20% of training images held out as validation, groups balanced | Same as Kirichenko et al.; needed to choose any threshold without touching test | None that keeps test clean |
| Val and test have p = 0.5 | All four groups are the same size, so each group's accuracy is estimated equally well | Skewed test would leave about 10 to 100 minority images |
| Same number of images per class whichever half is core (4000 / 1000 / 980) | Otherwise the swap also changes dataset size and class balance | `n_per_class` |
| No source image used twice within a split | Removes repeated-image memorisation as a confound | Sampling with replacement |
| No data augmentation | A horizontal flip would also flip the digit; keeps the dataset exactly as constructed | Flip the CIFAR half only |

## Model (`src/model.py`)

| Decision | Reason | Alternative |
|---|---|---|
| ResNet-18, exits after each of the 4 stages | The Sept 24 plan; same layout as Chiu et al. | More exits (after every block) |
| Exit head = global average pool + one linear layer | The plan; the smallest head, so the exit measures what the backbone has computed, not what a big head can add | Small conv heads (Kaya et al. use feature reduction + linear) |
| CIFAR-style stem (3x3, no downsampling) | The ImageNet stem shrinks a 32-pixel-wide image 4x before stage 1 | ImageNet stem (`stem: imagenet`) |
| Inputs scaled to [-1, 1] with fixed constants | Nothing fitted to data, so nothing can differ between splits | Per-channel dataset mean and std |

## Training (`src/train.py`)

| Decision | Reason | Alternative |
|---|---|---|
| Joint training: sum of the 4 exits' cross-entropy losses | The plan's main setting | Frozen backbone, heads trained after (planned ablation) |
| Equal exit weights [1, 1, 1, 1] | Simplest; no exit is favoured. UNTUNED | Larger weight on later exits |
| SGD, momentum 0.9, lr 0.05, cosine decay, weight decay 5e-4, batch 128, 30 epochs | Common from-scratch ResNet settings. UNTUNED | Kirichenko et al. use batch 32, lr 0.01, weight decay 1e-3, 500 epochs on a ResNet-20 |
| The seed changes the weight init, the batch order AND the training-set draw | The spread across seeds then includes variation from which examples are the minority ones | Fix the data, vary only init and order |
| Val and test are identical for every run (`eval_seed`) | Runs are compared on the same images | |
| The last epoch's weights are used; no early stopping | Avoids selecting a checkpoint with group labels, which would be a form of tuning for robustness | Pick the epoch with the best validation worst-group accuracy |

How long the network trains matters for this project in particular: a network
tends to learn the easy (spurious) feature first and the harder one later, so
the number of epochs can change how much the early exits rely on the digit.
Treat the epoch count as a variable to report, and consider it for an ablation.

## Compute (`src/compute.py`)

| Decision | Reason | Alternative |
|---|---|---|
| Compute = MACs counted by fvcore | Hardware-independent; the convention in early-exit papers | Wall-clock time (machine-dependent) |
| Cost of exit k = backbone to stage k + heads 1..k | A confidence rule must evaluate every earlier head before continuing | Backbone + head k only; both parts are saved in `meta.json` |
| Same cost table for all rules | Equal exit fractions then mean exactly equal average compute | |
| fvcore's count includes batch-norm layers | It is fvcore's default; they are under 2% of the total | Exclude them (they fold into the convolutions at deployment) |

Heads are a few hundred MACs against tens of millions for the backbone, so the
head convention does not change any number visibly.

## Routing and metrics (`src/routing.py`)

| Decision | Reason | Alternative |
|---|---|---|
| Confidence = largest softmax probability; exit at the first exit with confidence >= threshold | The standard rule (Kaya et al.; Chiu et al.) | Entropy, patience (stretch goals) |
| No temperature scaling / calibration of the exits | Studies the rule as commonly deployed | Calibrate each exit on validation first (changes which inputs exit; a good ablation) |
| "Matched compute" = same number of images at every exit | Stronger than matching only the average; implies equal average MACs | Match average MACs only |
| Random routing reported as an exact expectation: acc_g = sum_k pi_k * A[g,k] | No sampling noise; derivable on paper for the theory section | Monte Carlo draws |
| Worst-group accuracy of random routing = min over groups of the expected accuracy | Matches the definition of worst-group accuracy as a property of the rule | Mean of the per-draw minimum (also saved, as `wga_draw_mean`; slightly lower) |
| Thresholds are a fixed grid, dense near 1 | The curve is a sweep, not a selection, so it can be drawn on test | |
| Any single operating point is chosen on validation, reported on test | Avoids tuning on the reported data | |
| Average accuracy is over the balanced test set | Stated plainly because some benchmarks instead reweight test groups to training proportions | Reweight by training group sizes |

## Not built yet

- Frozen-backbone ablation, other exit rules, group-balanced head retraining, CelebA.
