"""How much computation each exit costs, in multiply-accumulate operations (MACs).

One MAC is one "multiply two numbers and add the result to a running sum". A
convolution or a linear layer is made almost entirely of these, so the number
of MACs is the standard, hardware-independent way early-exit papers measure
compute.

For an image that leaves at exit k, the network had to run:
    the stem and stages 1..k           ("backbone" cost, by far the largest)
    plus the exit heads 1..k           (tiny: one linear layer each)

Heads 1..k-1 are included because a confidence rule has to LOOK at each earlier
exit's prediction before deciding to continue. The same cost table is used for
every exit rule, so two rules that send the same fraction of images to each
exit have exactly the same average compute. The backbone and head parts are
also reported separately so either convention can be quoted in the paper.

The counts come from fvcore (Facebook's counter). They depend only on the
architecture and the input size, not on the trained weights, so this is run
once per architecture.
"""

import logging

import torch
import torch.nn as nn
from fvcore.nn import FlopCountAnalysis


class _BackboneUpTo(nn.Module):
    """The stem and stages 0..k, with no exit head: what fvcore will count."""

    def __init__(self, model, k):
        super().__init__()
        self.model, self.k = model, k

    def forward(self, x):
        return self.model.features(x, self.k)


def count_macs(model, input_shape):
    """Returns the cost of leaving at each exit.

    input_shape: (channels, height, width) of one image, e.g. (3, 64, 32).

    Returns a dict:
        backbone      [k] MACs of the stem + stages 1..k+1
        head          [k] MACs of exit head k alone
        cumulative    [k] backbone[k] + head[0] + ... + head[k]   <- used everywhere
        fraction      [k] cumulative[k] / cumulative[last]        (1.0 = full network)
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    x = torch.zeros(1, *input_shape, device=device)

    # fvcore warns about operations it does not count (the input normalisation,
    # additions, ReLU, pooling). None of those contain multiplications by
    # weights, so leaving them out is the usual convention. Silence the noise.
    logging.getLogger("fvcore").setLevel(logging.ERROR)

    backbone = []
    for k in range(len(model.stages)):
        analysis = FlopCountAnalysis(_BackboneUpTo(model, k), x)
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)
        backbone.append(int(analysis.total()))

    # A linear layer with `in_features` inputs and `out_features` outputs does
    # in_features * out_features multiplications. (The average pool before it
    # has no multiplications by weights.)
    head = [h.in_features * h.out_features for h in model.heads]

    cumulative = [backbone[k] + sum(head[: k + 1]) for k in range(len(backbone))]
    fraction = [c / cumulative[-1] for c in cumulative]

    model.train(was_training)
    return {"backbone": backbone, "head": head, "cumulative": cumulative, "fraction": fraction}
