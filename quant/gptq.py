import math

import torch


class MinMaxQuant:
    """Uniform quantizer on the min-max grid, one (scale, zero) per output row.

    The range is widened to always contain 0, as in the reference implementation.
    """

    def __init__(self, bits, sym=False):
        self.maxq = 2 ** bits - 1
        self.sym = sym

    def fit(self, w):
        xmin = w.min(dim=1).values.clamp(max=0)
        xmax = w.max(dim=1).values.clamp(min=0)
        if self.sym:
            xmax = torch.maximum(xmin.abs(), xmax)
            xmin = -xmax
        flat = (xmin == 0) & (xmax == 0)
        xmin[flat], xmax[flat] = -1, 1
        scale = (xmax - xmin) / self.maxq
        if self.sym:
            zero = torch.full_like(scale, (self.maxq + 1) / 2)
        else:
            zero = torch.round(-xmin / scale)
        self.scale, self.zero = scale.unsqueeze(1), zero.unsqueeze(1)
        return self

    def __call__(self, w):
        q = torch.clamp(torch.round(w / self.scale) + self.zero, 0, self.maxq)
        return self.scale * (q - self.zero)


def rtn_(linear, bits, groupsize=-1):
    W = linear.weight.data.float()
    if groupsize == -1:
        Q = MinMaxQuant(bits).fit(W)(W)
    else:
        Q = torch.empty_like(W)
        for g in range(0, W.shape[1], groupsize):
            blk = W[:, g:g + groupsize]
            Q[:, g:g + groupsize] = MinMaxQuant(bits).fit(blk)(blk)
    linear.weight.data = Q.to(linear.weight.dtype)


class GPTQ:
    def __init__(self, linear):
        self.linear = linear
        cols = linear.weight.shape[1]
        self.H = torch.zeros(cols, cols, device=linear.weight.device)
        self.n = 0

    def add_batch(self, x):
        # H = 2/n * sum_i X_i X_i^T, n counted in sequences (matches the reference code;
        # the overall scale doesn't matter since damping is relative).
        if x.dim() == 2:
            x = x.unsqueeze(0)
        b = x.shape[0]
        x = x.reshape(-1, x.shape[-1]).t().float()
        self.H *= self.n / (self.n + b)
        self.n += b
        x = math.sqrt(2 / self.n) * x
        self.H += x @ x.t()

    @torch.no_grad()
    def quantize(self, bits, blocksize=128, percdamp=0.01, groupsize=-1, actorder=False):
        W = self.linear.weight.data.clone().float()
        cols = W.shape[1]
        H = self.H
        self.H = None

        # grid is fitted on the original W, before dead columns are zeroed (reference order;
        # a dead column can hold a row's min/max)
        quant = MinMaxQuant(bits)
        if groupsize == -1:
            quant.fit(W)

        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        if actorder:
            perm = torch.argsort(torch.diag(H), descending=True)
            W, H = W[:, perm], H[perm][:, perm]

        damp = percdamp * torch.mean(torch.diag(H))
        H[range(cols), range(cols)] += damp
        # upper Cholesky factor of H^-1: row i holds what's needed to update the
        # not-yet-quantized columns after quantizing column i
        Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)

        Q = torch.zeros_like(W)
        losses = torch.zeros_like(W)
        for i1 in range(0, cols, blocksize):
            i2 = min(i1 + blocksize, cols)
            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            E1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]
            for i in range(i2 - i1):
                if groupsize != -1 and (i1 + i) % groupsize == 0:
                    quant.fit(W[:, i1 + i:i1 + i + groupsize])
                w = W1[:, i]
                d = Hinv1[i, i]
                q = quant(w.unsqueeze(1)).flatten()
                Q1[:, i] = q
                losses[:, i1 + i] = (w - q) ** 2 / d ** 2 / 2
                err = (w - q) / d
                W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
                E1[:, i] = err
            Q[:, i1:i2] = Q1
            # lazy batch update of everything to the right of this block
            W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]

        if actorder:
            Q = Q[:, torch.argsort(perm)]
        self.linear.weight.data = Q.to(self.linear.weight.dtype)
        return losses.sum().item()
