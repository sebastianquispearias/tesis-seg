import json
import os
import random
from copy import deepcopy

import numpy as np
import torch


def seed_everything(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(data: dict, path: str):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def count_parameters_m(model) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def clone_model_weights(student, teacher):
    teacher.load_state_dict(deepcopy(student.state_dict()))


@torch.no_grad()
def update_ema(student, teacher, ema_decay: float = 0.99, copy_buffers: bool = False):
    """Update the teacher as an exponential moving average of the student.

    The learnable parameters always follow the moving average. The buffers, which hold the BatchNorm
    running mean and variance, are not parameters: with ``copy_buffers=False`` the teacher keeps the
    buffers it was created with, so a teacher evaluated in ``eval()`` mode normalises its activations
    with statistics that never saw the training data. With ``copy_buffers=True`` the buffers are copied
    from the student after every step, which is what a standard Mean Teacher does. The default keeps
    the earlier behaviour so that existing runs remain reproducible.
    """
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.data.mul_(ema_decay).add_(ps.data, alpha=1.0 - ema_decay)
    if copy_buffers:
        for bs, bt in zip(student.buffers(), teacher.buffers()):
            bt.data.copy_(bs.data)