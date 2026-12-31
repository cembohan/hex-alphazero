"""The network of the old project (https://github.com/cembohan/hex_game_MCTS), usable by the new search.

    evaluator = Evaluator(load_old(230))          # `Evaluator` from hex_lab.network

`HexPVNet` and `ResBlock` are copied from its agents/AZ_agent/agent1.py; only unused arguments are gone. The
names of the layers must stay, because the checkpoints use them. What differs from our own network:

- 3 planes: my stones, the opponent's stones, and one that is 1 everywhere if RED is to move, 0 for BLUE, and -1
  on turn 2 (BLUE to move, swap legal).
- The board is NOT mirrored for BLUE, neither in the planes nor in the policy.
- The value is already from -1 to 1 for the player to move (`z = 1 if current_colour == winner_colour`). The labels of
  turns 1 and 2 were the wrong way round in games with a swap, so values of the first two turns are unreliable.
  That is how the network was trained; it is not corrected here.
- The number of cells is built into its last layers, so it only works on the size it was trained on.
"""
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# The 7x7 run. In spite of the name, "small" was 5x5 only in an earlier run, now in archive/checkpoints_small.
FOLDER = Path(os.environ.get("HEX_OLD_CHECKPOINTS", "old_checkpoints"))
SIZE = 7
# The last one was saved while epoch 233 was still playing, so it has learned from 232 epochs.
EPOCHS = [*range(10, 231, 10), 233]


class ResBlock(nn.Module):
    def __init__(self, num_hidden):
        super().__init__()
        self.conv1 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_hidden)
        self.conv2 = nn.Conv2d(num_hidden, num_hidden, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_hidden)

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + x)


class HexPVNet(nn.Module):
    def __init__(self, board_size=SIZE, num_resBlocks=8, num_hidden=128):
        super().__init__()
        self.board_size = board_size
        self.startBlock = nn.Sequential(nn.Conv2d(3, num_hidden, kernel_size=3, padding=1), nn.BatchNorm2d(num_hidden), nn.ReLU())
        self.backBone = nn.ModuleList([ResBlock(num_hidden) for _ in range(num_resBlocks)])
        self.policyHead = nn.Sequential(nn.Conv2d(num_hidden, 2, kernel_size=1), nn.BatchNorm2d(2), nn.ReLU(), nn.Flatten(),
                                        nn.Linear(2 * board_size * board_size, board_size * board_size + 1))
        self.valueHead = nn.Sequential(nn.Conv2d(num_hidden, 1, kernel_size=1), nn.BatchNorm2d(1), nn.ReLU(), nn.Flatten(),
                                       nn.Linear(board_size * board_size, 256), nn.ReLU(), nn.Linear(256, 1), nn.Tanh())

    def forward(self, x):
        x = self.startBlock(x)
        for block in self.backBone:
            x = block(x)
        return self.policyHead(x), self.valueHead(x)


def old_input(planes):
    """(the old 3 planes on the real board, True where BLUE is to move), from our planes.

    Our planes don't say who is to move, but the stones do: RED starts and the colours alternate, so BLUE is to move
    exactly when RED has one stone more. That also holds after a swap: one red stone, and BLUE moves. (Had BLUE begun,
    our planes would be those of the colour mirror, so that is what gets played: the same game.)
    A single stone in a game without the swap rule looks to the old network like the position after a swap, which it is.
    """
    mine, theirs, swap = planes[:, 0], planes[:, 1], planes[:, 4, 0, 0] == 1
    more = (theirs - mine).sum((1, 2))
    blue = more == 1
    if not (blue | (more == 0)).all():
        raise ValueError("the old network needs positions where RED began and the colours alternate")
    if (swap & ~(blue & (theirs.sum((1, 2)) == 1))).any():
        raise ValueError("swap is only possible with a single red stone")
    turn = torch.where(blue, -swap.float(), 1.0)[:, None, None].expand_as(mine)
    return torch.stack([_mirror(mine, blue), _mirror(theirs, blue), turn], 1), blue


def _mirror(boards, blue):
    """Mirror along the diagonal where BLUE is to move, from our view to the real board or back."""
    return torch.where(blue[:, None, None], boards.mT, boards)


class OldNetwork(nn.Module):
    """Takes our planes, and answers in our view."""

    def __init__(self, model, epoch=None):
        super().__init__()
        self.model, self.epoch = model, epoch

    def play(self, planes):
        size = planes.shape[-1]
        if size != self.model.board_size:
            raise ValueError(f"this network only plays {self.model.board_size}x{self.model.board_size}")
        x, blue = old_input(planes)
        policy, value = self.model(x.contiguous(memory_format=torch.channels_last))
        cells = _mirror(policy[:, :-1].unflatten(1, (size, size)), blue)
        return torch.cat([cells.flatten(1), policy[:, -1:]], 1), value[:, 0]


def old_checkpoint(epoch):
    return FOLDER / ("best_model.pt" if epoch == EPOCHS[-1] else f"checkpoint_{epoch}.pt")


def load_old(epoch=EPOCHS[-1]):
    """The old 7x7 network after this many epochs. Checks that the file itself says so too."""
    path = old_checkpoint(epoch)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["iteration"], saved["board_size"]) != (epoch, SIZE):
        raise ValueError(f"{path} holds epoch {saved['iteration']} on board size {saved['board_size']}")
    model = HexPVNet(SIZE)
    model.load_state_dict(saved["model_state_dict"])
    return OldNetwork(model, epoch).eval()
