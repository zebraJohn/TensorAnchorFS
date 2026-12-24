import copy

import pytest
import torch
import torch.nn as nn

from tensor_anchor_fs.config import Config
from tensor_anchor_fs.engine import TensorAnchorFS


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Linear(32, 4),
            nn.Linear(4, 4, bias=False),
        )

    def forward(self, x):
        return self.net(x)


def train_steps(model, opt, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        x = torch.randn(8, 16, generator=g)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


@pytest.fixture()
def engine(tmp_path):
    fs = TensorAnchorFS(
        tmp_path / "store",
        config=Config(enable_delta=True, pack_max_size=4 * 1024 * 1024, buffer_flush_size=1024 * 1024),
    )
    yield fs
    fs.close()


class TestSaveLoadCheckpoint:
    def test_model_and_optimizer_roundtrip(self, engine, tmp_path):
        torch.manual_seed(0)
        model = TinyModel()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        train_steps(model, opt, 3)
        saved_model = copy.deepcopy(model.state_dict())
        saved_opt = copy.deepcopy(opt.state_dict())

        engine.save_checkpoint("ckpt_001", model=model, optimizer=opt, step=3)

        # mutate the live model / optimizer
        train_steps(model, opt, 2, seed=1)
        assert not all(bits_equal(model.state_dict()[k], saved_model[k]) for k in saved_model)

        model2 = TinyModel()
        opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
        train_steps(model2, opt2, 1, seed=2)  # give the fresh optimizer some state

        loaded = engine.load_checkpoint("ckpt_001", model=model2, optimizer=opt2)
        assert isinstance(loaded, dict)
        assert "model" in loaded and "optimizer" in loaded

        for k, v in saved_model.items():
            assert bits_equal(model2.state_dict()[k], v), k

        sd2 = opt2.state_dict()
        assert set(sd2["state"].keys()) == set(saved_opt["state"].keys())
        for pid in saved_opt["state"]:
            for field, v in saved_opt["state"][pid].items():
                got = sd2["state"][pid][field]
                if isinstance(v, torch.Tensor):
                    assert bits_equal(got, v), (pid, field)
                else:
                    assert got == v, (pid, field)
        for pg_new, pg_old in zip(sd2["param_groups"], saved_opt["param_groups"]):
            assert pg_new["lr"] == pg_old["lr"]
            assert pg_new["betas"] == pg_old["betas"]
            assert pg_new["params"] == pg_old["params"]

        # restored optimizer continues training consistently
        train_steps(model2, opt2, 1, seed=3)
        assert all(torch.isfinite(p).all() for p in model2.parameters())

    def test_scheduler_and_scaler_state(self, engine):
        torch.manual_seed(1)
        model = TinyModel()
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        train_steps(model, opt, 2)
        sched.step()
        sched_before = copy.deepcopy(sched.state_dict())

        engine.save_checkpoint(
            "ckpt_sched", model=model, optimizer=opt, scheduler=sched, scaler=scaler, step=2
        )

        model2 = TinyModel()
        opt2 = torch.optim.SGD(model2.parameters(), lr=0.1, momentum=0.9)
        sched2 = torch.optim.lr_scheduler.StepLR(opt2, step_size=2, gamma=0.5)
        scaler2 = torch.amp.GradScaler("cpu", enabled=False)
        engine.load_checkpoint(
            "ckpt_sched", model=model2, optimizer=opt2, scheduler=sched2, scaler=scaler2
        )
        sd = sched2.state_dict()
        for k, v in sched_before.items():
            if isinstance(v, torch.Tensor):
                assert bits_equal(sd[k], v), k
            else:
                assert sd[k] == v, k

    def test_extra_payload_and_training_state(self, engine):
        torch.manual_seed(2)
        model = TinyModel()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        train_steps(model, opt, 1)
        extra = {
            "epoch": 7,
            "rng_tensor": torch.tensor([1, 2, 3], dtype=torch.int64),
            "rng_state": {"notes": "json-scalar-ok", "lr_scale": 0.5},
        }
        engine.save_checkpoint("ckpt_extra", model=model, optimizer=opt, step=1, extra=extra)
        loaded = engine.load_checkpoint("ckpt_extra")
        assert loaded["extra"]["epoch"] == 7
        assert bits_equal(loaded["extra"]["rng_tensor"], extra["rng_tensor"])
        assert loaded["extra"]["rng_state"]["lr_scale"] == 0.5

    def test_empty_save_checkpoint_raises(self, engine):
        with pytest.raises(ValueError):
            engine.save_checkpoint("empty")

    def test_load_checkpoint_requires_existing(self, engine):
        with pytest.raises(FileNotFoundError):
            engine.load_checkpoint("missing")

    def test_step_recorded_in_manifest(self, engine):
        model = TinyModel()
        engine.save_checkpoint("ckpt_step", model=model, step=42)
        m = engine.manifests.load("ckpt_step")
        assert m["step"] == 42
        assert m["structure"] is not None
        loaded = engine.load_checkpoint("ckpt_step")
        assert "model" in loaded
