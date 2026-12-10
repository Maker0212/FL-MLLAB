
"""Resumable central optimizer loop and reconstructed FL policies."""
import ast
import copy
from contextlib import nullcontext
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
from torchcfm.models.unet.unet import UNetModelWrapper

from .io import atomic, read_json, sha256, write_json


@dataclass(frozen=True)
class Plan:
    policy: str
    units: int
    clients: int
    local: int = 1
    partition: str = "iid"
    batch: int = 128
    seed: int = 0
    lr: float = 2e-4
    warmup: int = 5000
    decay: float = 0.9999
    clip: float = 1.0
    checkpoint_every: int = 20000

    @property
    def updates_per_unit(self):
        return self.clients * self.local if self.policy == "fedavg" else 1


PLANS = {
    "B2-R1": Plan("central", 400001, 1),
    "B2-FFM": Plan("ffm", 400000, 3, partition="dir03"),
    "B2-FA-IID": Plan("fedavg", 800, 10, 50),
    "B2-FA-D03": Plan("fedavg", 800, 10, 50, "dir03"),
    "B2-FA-2C": Plan("fedavg", 400, 20, 50, "two-class"),
}


def model(channels=128):
    return UNetModelWrapper(
        dim=(3, 32, 32), num_res_blocks=2, num_channels=channels,
        channel_mult=[1, 2, 2, 2], num_heads=4, num_head_channels=64,
        attention_resolutions="16", dropout=0.1,
    )


def seed_all(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def split(labels, clients, policy, seed, batch):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    if policy == "iid":
        groups = np.array_split(rng.permutation(len(labels)), clients)
    else:
        pieces = [[] for _ in range(clients)]
        classes = np.unique(labels)
        if policy == "two-class":
            if clients != 20 or len(classes) != 10:
                raise ValueError("two-class contract requires 20 clients and 10 classes")
            order = rng.permutation(classes)
            owners = {c: [i for i in range(clients)
                          if c in (order[i % 10], order[(i + 1) % 10])] for c in classes}
        for c in classes:
            ids = rng.permutation(np.flatnonzero(labels == c))
            if policy == "dir03":
                counts = rng.multinomial(len(ids), rng.dirichlet([0.3] * clients))
                for i, chunk in enumerate(np.split(ids, counts.cumsum()[:-1])):
                    pieces[i].append(chunk)
            elif policy == "two-class":
                for i, chunk in zip(owners[c], np.array_split(ids, 4), strict=True):
                    pieces[i].append(chunk)
            else:
                raise ValueError(f"unknown partition {policy}")
        groups = [np.concatenate(parts) for parts in pieces]
    if any(len(g) < batch for g in groups):
        raise ValueError("client smaller than batch with drop_last")
    return groups


class Batches:
    """Resume by cursor. The epoch shuffle and flips use independent keyed RNG."""
    def __init__(self, images, ids, batch, seed, client):
        self.images, self.ids, self.batch = images, ids, batch
        self.seed, self.client = seed, client
        self.cursor, self.epoch = 0, -1

    def __next__(self):
        epoch, offset = divmod(self.cursor, len(self.ids) // self.batch)
        if self.epoch != epoch:
            rng = np.random.default_rng([self.seed, self.client, epoch, 0])
            self.order = rng.permutation(self.ids)
            self.epoch = epoch
        ids = self.order[offset * self.batch:(offset + 1) * self.batch]
        x = torch.from_numpy(self.images[ids]).permute(0, 3, 1, 2).contiguous()
        rng = np.random.default_rng([self.seed, self.client, self.cursor, 1])
        flip = torch.from_numpy(rng.random(self.batch) < 0.5)
        x[flip] = x[flip].flip(-1)
        self.cursor += 1
        return x.float().div_(255).sub_(0.5).div_(0.5)


def official_update(upstream):
    """Extract the pinned author's actual statements before its sample/save block."""
    folder = Path(upstream) / "examples/images/cifar10"
    path = folder / "train_cifar10.py"
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    train = next(node for node in source.body
                 if isinstance(node, ast.FunctionDef) and node.name == "train")
    loop, = [node for node in ast.walk(train) if isinstance(node, ast.For)
             and isinstance(node.iter, ast.Name) and node.iter.id == "pbar"]
    update = loop.body[:-1]
    if not isinstance(loop.body[-1], ast.If) or len(update) != 11:
        raise ValueError("unexpected upstream optimizer loop")
    spec = importlib.util.spec_from_file_location("b1_author_utils", folder / "utils_cifar.py")
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return compile(ast.Module(body=update, type_ignores=[]), str(path), "exec"), utils.ema


def ema(source, target, decay):
    with torch.no_grad():
        target_state = target.state_dict()
        for key, value in source.state_dict().items():
            dst = target_state[key]
            dst.copy_(dst * decay + value * (1 - decay))


def finite(tensor, message):
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(message)


def finite_state(value):
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        finite(value, "nonfinite model, EMA or optimizer state")
    elif isinstance(value, dict):
        for item in value.values():
            finite_state(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            finite_state(item)


class Trainer:
    def __init__(self, plan, net, streams, device, upstream, precision="fp32"):
        self.plan, self.net, self.streams, self.device = plan, net, streams, device
        self.ema_model = copy.deepcopy(net)
        self.fm = ConditionalFlowMatcher(sigma=0.0)
        self.unit = 0
        self.precision = precision
        self.optim, self.sched = self.optimizer(net)
        if plan.policy == "central":
            self.official, self.author_ema = official_update(upstream)
        if plan.policy == "fedavg":
            self.local_net = copy.deepcopy(net)

    def optimizer(self, net, offset=0):
        optim = torch.optim.Adam(net.parameters(), lr=self.plan.lr)
        sched = torch.optim.lr_scheduler.LambdaLR(
            optim, lambda step: min(step + offset, self.plan.warmup) / self.plan.warmup
        )
        return optim, sched

    def loss(self, net, batch):
        x1 = next(batch).to(self.device)
        x0 = torch.randn_like(x1)
        t, xt, ut = self.fm.sample_location_and_conditional_flow(x0, x1)
        context = (torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
                   if self.precision == "bf16" else nullcontext())
        with context:
            vt = net(t, xt)
        loss = torch.mean((vt - ut) ** 2)
        finite(loss, "nonfinite training loss")
        return loss

    def step_grad(self, net, optimizer, scheduler, streams):
        optimizer.zero_grad()
        count = sum(len(stream.ids) for stream in streams)
        losses = []
        for stream in streams:
            loss = self.loss(net, stream)
            weighted = loss if len(streams) == 1 else loss * (len(stream.ids) / count)
            weighted.backward()
            losses.append(weighted.detach())
        torch.nn.utils.clip_grad_norm_(net.parameters(), self.plan.clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        return torch.stack(losses).sum().item()

    def central(self):
        def mean(value):
            loss = torch.mean(value)
            finite(loss, "nonfinite official training loss")
            return loss

        def clip(parameters, limit):
            return torch.nn.utils.clip_grad_norm_(parameters, limit, error_if_nonfinite=True)

        scope = dict(
            torch=SimpleNamespace(
                randn_like=torch.randn_like, mean=mean,
                nn=SimpleNamespace(utils=SimpleNamespace(clip_grad_norm_=clip)),
            ),
            FLAGS=SimpleNamespace(grad_clip=self.plan.clip, ema_decay=self.plan.decay),
            optim=self.optim, sched=self.sched, net_model=self.net, ema_model=self.ema_model,
            datalooper=self.streams[0], device=self.device, FM=self.fm, ema=self.author_ema,
        )
        exec(self.official, scope)
        return scope["loss"].item()

    def fedavg(self):
        # Every client starts with identical round weights and fresh Adam.
        net = self.local_net
        count = sum(len(s.ids) for s in self.streams)
        merged = {name: torch.zeros_like(value) for name, value in self.net.state_dict().items()}
        losses = []
        for stream in self.streams:
            net.load_state_dict(self.net.state_dict())
            optim, sched = self.optimizer(net, offset=self.unit * self.plan.local)
            for _ in range(self.plan.local):
                losses.append(self.step_grad(net, optim, sched, [stream]))
            with torch.no_grad():
                for key, value in net.state_dict().items():
                    merged[key].add_(value, alpha=len(stream.ids) / count)
        self.net.load_state_dict(merged)
        ema(self.net, self.ema_model, self.plan.decay ** self.plan.local)
        return sum(losses) / len(losses)

    def advance(self):
        if self.plan.policy == "central":
            loss = self.central()
        elif self.plan.policy == "fedavg":
            loss = self.fedavg()
        else:
            loss = self.step_grad(self.net, self.optim, self.sched, self.streams)
            ema(self.net, self.ema_model, self.plan.decay)
        self.unit += 1
        return loss

    def checkpoint(self, path, config):
        np_state = np.random.get_state()
        data = {
            "format": 1, "config": config, "unit": self.unit,
            "net_model": self.net.state_dict(), "ema_model": self.ema_model.state_dict(),
            "optim": self.optim.state_dict(), "sched": self.sched.state_dict(),
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
                "numpy": [np_state[0], torch.from_numpy(np_state[1].astype(np.int64)), *np_state[2:]],
                "python": random.getstate(),
            },
            "cursors": [s.cursor for s in self.streams],
        }
        finite_state(data)
        atomic(path, lambda f: torch.save(data, f))
        restored = torch.load(path, map_location="cpu", weights_only=True)
        if restored["config"] != config or restored["unit"] != self.unit:
            raise ValueError("checkpoint round-trip failed")
        write_json(path.with_suffix(".json"), {"sha256": sha256(path), "unit": self.unit})

    def resume(self, path, config):
        path = Path(path)
        receipt = read_json(path.with_suffix(".json"))
        if sha256(path) != receipt["sha256"]:
            raise ValueError("checkpoint checksum mismatch")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["format"] != 1 or data["config"] != config:
            raise ValueError("checkpoint contract mismatch")
        self.unit = data["unit"]
        if not 0 < self.unit <= self.plan.units or self.unit != receipt["unit"]:
            raise ValueError("checkpoint step mismatch")
        self.net.load_state_dict(data["net_model"])
        self.ema_model.load_state_dict(data["ema_model"])
        self.optim.load_state_dict(data["optim"])
        self.sched.load_state_dict(data["sched"])
        expected_cursor = self.unit * (self.plan.local if self.plan.policy == "fedavg" else 1)
        for stream, cursor in zip(self.streams, data["cursors"], strict=True):
            if type(cursor) is not int or cursor != expected_cursor:
                raise ValueError("checkpoint cursor mismatch")
            stream.cursor, stream.epoch = cursor, -1
        rng = data["rng"]
        torch.set_rng_state(rng["torch"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], self.device)
        state = rng["numpy"]
        np.random.set_state((state[0], state[1].numpy().astype(np.uint32), *state[2:]))
        random.setstate(rng["python"])


def build(plan, dataset, device, upstream, precision="fp32", channels=128):
    seed_all(plan.seed, device)
    groups = split(dataset.targets, plan.clients, plan.partition, plan.seed, plan.batch)
    streams = [Batches(dataset.data, ids, plan.batch, plan.seed, i)
               for i, ids in enumerate(groups)]
    return Trainer(plan, model(channels).to(device), streams, device, upstream, precision)
