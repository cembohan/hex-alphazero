"""Runs the OLD project's own code, in a process of its own because its `src` package has the same name as ours.

    python -B old_code.py PROJECT checkpoint.pt games.json out.npz

games.json: lists of actions. For the position after each, writes what the old encoder and network say, and who the
old code thinks is to move.
"""
import json
import sys

project, checkpoint, games, out = sys.argv[1:]
sys.path.insert(0, project)
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import torch  # noqa: E402
from agents.AZ_agent import mcts  # noqa: E402
from agents.AZ_agent.agent1 import Agent1  # noqa: E402
from src.Board import Board  # noqa: E402
from src.Colour import Colour  # noqa: E402

torch.set_num_threads(4)
SIZE = 7
mcts.init_board_config(SIZE)
model = Agent1(Colour.RED, model_path=checkpoint, board_size=SIZE).model
device, inputs, red = next(model.parameters()).device, [], []
for actions in json.load(open(games)):
    board, colour, turn = Board(SIZE), Colour.RED, 1
    for action in actions:
        assert action in mcts.get_valid_moves(board, turn)
        board, colour, turn, over, _ = mcts.apply_move(board, colour, turn, action)
        assert not over
    # As in MCTS.search
    inputs.append(mcts.encode_state(board, colour, device, turn=turn if turn == 2 else None))
    red.append(colour == Colour.RED)
with torch.no_grad():
    policy, value = zip(*[model(x) for x in torch.cat(inputs).split(256)])
np.savez(out, inputs=torch.cat(inputs).cpu(), policy=torch.cat(policy).cpu(), value=torch.cat(value)[:, 0].cpu(), red=red)
