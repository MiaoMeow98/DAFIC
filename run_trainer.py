# -*- coding: utf-8 -*-
import sys
import os

sys.dont_write_bytecode = True

import torch
from core.config import Config
from core import Trainer


def main(rank, config):
    trainer = Trainer(rank, config)
    trainer.train_loop(rank)


if __name__ == "__main__":
    args = Config().console_dict
    yaml_name = args.get("model_yaml", "")
    if not yaml_name:
        raise SystemExit("Please pass --model_yaml <config_name.yaml>")

    # Resolve config next to this script (works for local runs and $TMPDIR copies)
    repo_root = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(repo_root, "config", yaml_name)
    if not os.path.isfile(config_path):
        raise SystemExit(f"Config not found: {config_path}")

    config = Config(config_path).get_config_dict()

    if config["n_gpu"] > 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = config["device_ids"]
        torch.multiprocessing.spawn(main, nprocs=config["n_gpu"], args=(config,))
    else:
        main(0, config)
