"""Train the 43-drive Tiangong tracker with SuperMimic or SONIC PPO."""

from .runners.checkpoints import warm_start
from .runners.config import parse_args

__all__ = ["run", "warm_start"]


def run(args):
    from .runners.training import run as train

    return train(args)


if __name__ == "__main__":
    run(parse_args())
