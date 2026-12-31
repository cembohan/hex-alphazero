"""The policy and value network, and how the search calls it.

    python -m hex_lab.network            # parameters and speed of several sizes

Input: the planes of `crates/hex-core/src/planes.rs`, always in the view of the player to move.
Output, in the same view: `size * size + 1` policy logits, the last one for swap, and one logit for the chance
that the player to move wins. There are no draws.

No layer depends on the board size: the same weights work on every board.
"""
import argparse
import dataclasses
import hashlib
import os
import time
from pathlib import Path

import hexgame
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# Raise this whenever planes.rs changes what the planes mean: old weights would read them wrongly without any error.
INPUT_VERSION = 1


@dataclasses.dataclass(frozen=True)
class Shape:
    """Everything needed to rebuild the network. Saved with every checkpoint."""

    blocks: int = 6
    channels: int = 96
    hidden: int = 128  # between the summary of the whole board and the swap and win logits


def summarise(x):
    """Average and maximum of each channel over the whole board: (n, c, rows, columns) -> (n, 2c)."""
    return torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)


def conv(a, b):
    return nn.Conv2d(a, b, 3, padding=1, bias=False)  # the normalisation after it has the bias


class Block(nn.Module):
    """Two convolutions whose result is added to the input. In between, every cell is told the summary of the
    whole board."""

    def __init__(self, c):
        super().__init__()
        self.conv1, self.norm1 = conv(c, c), nn.BatchNorm2d(c)
        self.summary = nn.Linear(2 * c, c)
        self.conv2, self.norm2 = conv(c, c), nn.BatchNorm2d(c)
        nn.init.zeros_(self.norm2.weight)  # each block starts by changing nothing, which trains more smoothly

    def forward(self, x):
        y = self.norm1(self.conv1(x)).relu()
        y = y + self.summary(summarise(y))[:, :, None, None]
        return (x + self.norm2(self.conv2(y))).relu()


class Network(nn.Module):
    def __init__(self, shape=Shape()):
        super().__init__()
        self.shape, c = shape, shape.channels
        self.first = nn.Sequential(conv(hexgame.INPUT_PLANES, c), nn.BatchNorm2d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[Block(c) for _ in range(shape.blocks)])
        self.cells = nn.Conv2d(c, 1, 1)
        # Swap and win share a layer: swapping is right when the position would be lost without it.
        self.whole = nn.Sequential(nn.Linear(2 * c, shape.hidden), nn.ReLU())
        self.swap, self.win = nn.Linear(shape.hidden, 1), nn.Linear(shape.hidden, 1)

    def forward(self, planes):
        """(policy logits (n, size * size + 1), win logits (n,))."""
        x = self.blocks(self.first(planes))
        whole = self.whole(summarise(x))
        return torch.cat([self.cells(x).flatten(1), self.swap(whole)], 1), self.win(whole)[:, 0]

    def play(self, planes):
        """What the search wants: policy logits, and values from -1 (lost) to 1 (won)."""
        policy, win = self(planes)
        return policy, torch.tanh(win.float() / 2)  # the same as 2 * sigmoid(win) - 1


def legal_actions(planes):
    """(n, size * size + 1) True where an action is legal: the empty cells, and swap if its plane is on."""
    return torch.cat([planes[:, 0].add(planes[:, 1]).flatten(1) == 0, planes[:, 4, :1, 0] == 1], 1)


def losses(policy, win, target, legal, won, policy_weight=None):
    """(policy loss, value loss), both cross-entropies.

    `target`: (n, size * size + 1) search visit shares in the mover's view.
    `legal`: the same shape, True where an action is legal (see `legal_actions`). The others take no part.
    `won`: (n,) 1 if the player to move won the game, else 0.
    `policy_weight`: (n,) how much each position counts for the policy. 0 for quick searches: they only teach the
    value, and their `target` is ignored. The policy loss is the average over the weights, so its size doesn't
    depend on how many quick searches are in the batch.
    """
    logs = F.log_softmax(policy.float().masked_fill(~legal, float("-inf")), 1).masked_fill(~legal, 0.0)
    each, value = -(target * logs).sum(1), F.binary_cross_entropy_with_logits(win.float(), won.float())
    if policy_weight is None:
        return each.mean(), value
    total = policy_weight.sum()
    return (each * policy_weight).sum() / torch.where(total > 0, total, 1), value


def optimiser(net, learning_rate=1e-3, weight_decay=1e-4):
    """AdamW. Only weights are pulled towards 0. Doing that to biases and to the scales of the normalisation
    does not make a network simpler."""
    weights, rest = ([p for p in net.parameters() if (p.ndim > 1) == many] for many in (True, False))
    return torch.optim.AdamW([{"params": weights, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}],
                             lr=learning_rate, fused=weights[0].is_cuda)  # fused: never waits for the GPU


class Evaluator:
    """Runs a network for `hexgame.Search`. The network needs `play(planes)`, as `Network` has.

    Simple use, for `hex_lab.search`:   policy, values = evaluator(planes)

    Without waiting, so that the CPU can work on another group of games meanwhile (one Evaluator per group, all with
    the same network):

        n = search.collect(evaluator.planes)
        evaluator.submit(n)                       # returns at once
        ...
        search.deliver(*evaluator.wait())         # valid until the next submit

    The network is moved to `device` and switched to evaluation, where every position is judged by itself. Training
    the same object would switch it back, so train a copy.
    """

    def __init__(self, net, rows=0, size=7, device=None, dtype=torch.float16, clock=None):
        """`rows`: the most positions at once, `search.max_batch`; a direct call makes room by itself.
        `clock`: a list that receives a (begin, end) pair of CUDA events per batch."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = net.to(self.device, memory_format=torch.channels_last).eval()
        self.dtype, self.clock, self.done, self.n = dtype, clock, None, 0
        self._reserve(rows, size)

    def _reserve(self, rows, size):
        def memory(*shape):  # pinned: the GPU can read and write it by itself
            return torch.empty(shape, dtype=torch.float32, pin_memory=self.device.type == "cuda")

        self._input, self._policy = memory(rows, hexgame.INPUT_PLANES, size, size), memory(rows, size * size + 1)
        self._values, self.planes = memory(rows), self._input.numpy()

    @torch.inference_mode()
    def submit(self, n):
        """Start on the first `n` rows of `self.planes`."""
        if self.net.training:
            raise RuntimeError("the network is in training mode")
        cuda, self.n = self.device.type == "cuda", n
        if cuda:
            begin, self.done = (torch.cuda.Event(enable_timing=self.clock is not None) for _ in range(2))
            begin.record()
        x = self._input[:n].to(self.device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, self.dtype, enabled=cuda):
            policy, values = self.net.play(x)
        self._policy[:n].copy_(policy, non_blocking=True)
        self._values[:n].copy_(values, non_blocking=True)
        if cuda:
            self.done.record()
            if self.clock is not None:
                self.clock.append((begin, self.done))

    def wait(self):
        """(policy logits, values) of the last `submit`, float32."""
        if self.done is not None:
            self.done.synchronize()
        return self._policy[:self.n].numpy(), self._values[:self.n].numpy()

    def __call__(self, planes):
        n, size = len(planes), planes.shape[-1]
        if n > len(self._input) or size != self._input.shape[-1]:
            self._reserve(max(n, len(self._input)), size)
        self.planes[:n] = planes
        self.submit(n)
        return tuple(a.copy() for a in self.wait())


def save(path, net, **more):
    """Write a checkpoint. `more`: anything else worth keeping, in plain Python types and tensors."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    torch.save({**more, "net": net.state_dict(), "shape": dataclasses.asdict(net.shape), "input_version": INPUT_VERSION}, part)
    os.replace(part, path)  # a crash can't leave half a checkpoint under the real name


def load(path):
    """(network, everything saved with it)."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["input_version"] != INPUT_VERSION:
        raise ValueError(f"{path} was trained on input layout {saved['input_version']}, but this is {INPUT_VERSION}")
    net = Network(Shape(**saved["shape"]))
    net.load_state_dict(saved["net"])
    return net.eval(), saved


def file_hash(path):
    """Identifies a checkpoint in player IDs."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parameters(module):
    return sum(p.numel() for p in module.parameters())


def _per_second(rows, call, seconds):
    """Rows per second on the GPU, after a warm-up."""
    for _ in range(20):
        call()
    torch.cuda.synchronize()
    began, n = time.perf_counter(), 0
    while time.perf_counter() - began < seconds:
        for _ in range(5):
            call()
        torch.cuda.synchronize()  # the GPU works in the background; wait before looking at the clock
        n += 5
    return n * rows / (time.perf_counter() - began)


def inference_speed(net, rows, size=7, seconds=3.0, dtype=torch.float16):
    """Positions per second through two Evaluators taking turns, copies to and from the GPU included."""
    sides = [Evaluator(net, rows, size, "cuda", dtype) for _ in range(2)]
    for s in sides:
        s.planes[:] = np.random.default_rng(0).integers(0, 2, s.planes.shape)
        s.submit(rows)

    def both():
        for s in sides:
            s.wait()
            s.submit(rows)

    return _per_second(2 * rows, both, seconds)


def training_speed(net, rows=512, size=7, seconds=3.0):
    """Positions per second, with random data that is already on the GPU."""
    # Not channels_last: that is faster for play, but makes training 4 times slower.
    net = net.cuda().to(memory_format=torch.contiguous_format).train()
    x = torch.randint(2, (rows, hexgame.INPUT_PLANES, size, size), device="cuda").float()
    x[:, 1] *= 1 - x[:, 0]
    legal = legal_actions(x)
    target, won = legal / legal.sum(1, keepdim=True).clamp(min=1), torch.randint(2, (rows,), device="cuda")
    adam, scaler = optimiser(net), torch.amp.GradScaler()

    def step():
        with torch.autocast("cuda", torch.float16):
            out = net(x)
        adam.zero_grad(set_to_none=True)
        scaler.scale(sum(losses(*out, target, legal, won))).backward()
        scaler.step(adam)
        scaler.update()

    return _per_second(rows, step, seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shapes", nargs="+", default=["4x64", "6x96", "8x128"], help="blocks x channels")
    p.add_argument("--size", type=int, default=7)
    p.add_argument("--seconds", type=float, default=3)
    a = p.parse_args()
    torch.backends.cudnn.benchmark = True
    print(f"{a.size}x{a.size}\n{'shape':<8}{'parameters':>12}{'play 1024':>12}{'play 2048':>12}{'train 512':>12}   positions/s")
    for name in a.shapes:
        net = Network(Shape(*map(int, name.split("x"))))
        play = [inference_speed(net, rows, a.size, a.seconds) for rows in (1024, 2048)]
        print(f"{name:<8}{parameters(net):>12,}" + "".join(f"{v:>12,.0f}" for v in (*play, training_speed(net, 512, a.size, a.seconds))), flush=True)


if __name__ == "__main__":
    main()
