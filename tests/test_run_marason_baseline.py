"""scripts/run_marason_baseline.py: stale checkpoints, gradient accumulation and max-ref-count."""
import argparse
import importlib.util
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_marason_baseline", REPO / "scripts/run_marason_baseline.py")
rmb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rmb)

DATASETS = ["msg_simulation", "nplib1", "massbank", "msnlib"]


@pytest.fixture
def make_runner(tmp_path, monkeypatch):
    """Runner in an empty folder whose commands are recorded instead of executed."""
    (tmp_path / "configs").symlink_to(REPO / "configs")
    monkeypatch.chdir(tmp_path)

    def make(dataset="nplib1", **overrides):
        args = argparse.Namespace(gpus="0", num_workers=0, gen_batch=32, inten_batch=16, inten_grad_accumulate=1,
                                  gen_pred_batch=8, inten_pred_batch=64, max_epochs=200, force=False,
                                  retrieval_add_ref="yes")
        vars(args).update(overrides)
        runner = rmb.Runner(args, rmb.dataset_profile(dataset), 1)
        runner.cmds = []
        runner.sh = lambda cmd, gpu=False: runner.cmds.append([str(c) for c in cmd])
        return runner

    return make


def save_ckpt(path, max_ref_count=3, **hparams):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hyper_parameters": {"max_ref_count": max_ref_count, **hparams}}, path)


def option(cmd, name):
    return cmd[cmd.index(name) + 1]


# ----- stale checkpoints -----

@pytest.mark.parametrize("step,kind", [("B1", "gen"), ("B4", "inten")])
@pytest.mark.parametrize("name", ["best.ckpt", "best-v1.ckpt", "last.ckpt"])
def test_training_refuses_a_folder_with_checkpoints(make_runner, step, kind, name):
    runner = make_runner()
    old = runner.base / "ckpt" / kind / name
    save_ckpt(old)
    marker = runner.base / ".done_B5"
    marker.touch()
    with pytest.raises(RuntimeError, match=name):
        runner.check_before_run([step], ["marason"])
    with pytest.raises(RuntimeError, match=name):
        getattr(runner, step.lower())("marason")
    assert runner.cmds == []
    assert old.exists() and marker.exists()      # nothing deleted


def test_finished_training_is_not_reported(make_runner):
    runner = make_runner()
    save_ckpt(runner.base / "ckpt/gen/best.ckpt")
    save_ckpt(runner.base / "ckpt/inten/best.ckpt")
    for step in rmb.STEPS[:4]:
        (runner.base / f".done_{step}").touch()
    runner.check_before_run(rmb.STEPS, ["marason"])
    # rerunning B1 also reruns B4: its old checkpoint must be reported before B1 starts
    (runner.base / ".done_B1").unlink()
    (runner.base / "ckpt/gen/best.ckpt").unlink()
    with pytest.raises(RuntimeError, match="ckpt/inten"):
        runner.check_before_run(rmb.STEPS, ["marason"])


@pytest.mark.parametrize("step,kind", [("B2", "gen"), ("B5", "inten"), ("B6", "inten"), ("B6", "gen")])
def test_later_steps_refuse_ambiguous_best(make_runner, step, kind):
    runner = make_runner()
    for k in ("gen", "inten"):
        save_ckpt(runner.base / f"ckpt/{k}/best.ckpt")
    save_ckpt(runner.base / f"ckpt/{kind}/best-v1.ckpt")
    with pytest.raises(RuntimeError, match="best-v1.ckpt"):
        runner.check_before_run([step], ["marason"])


# ----- gradient accumulation and max-ref-count -----

@pytest.mark.parametrize("dataset", DATASETS)
def test_same_max_ref_count_in_training_prediction_and_retrieval(make_runner, dataset, monkeypatch):
    runner = make_runner(dataset, inten_batch=4, inten_grad_accumulate=4)
    save_ckpt(runner.base / "ckpt/gen/best.ckpt")

    def launch(cmd, gpu=False):
        runner.cmds.append([str(c) for c in cmd])
        if "run_from_config.py" in str(cmd[1]):
            save_ckpt(runner.base / "ckpt/inten/best.ckpt")

    runner.sh = launch
    runner.b4("marason")
    train = yaml.safe_load(open(runner.cmds[0][-1]))["universal_args"]
    assert train["batch-size"] == [4] and train["grad-accumulate"] == [4]
    assert train["max-ref-count"] == [3]

    for r in runner.prof["retrieval"]:
        table = runner.data / "retrieval" / r["table"]
        table.parent.mkdir(parents=True, exist_ok=True)
        table.touch()
    runner.cmds.clear()
    runner.b5("marason")
    runner.b6("marason")
    predictions = [c for c in runner.cmds if "/marason/predict_" in c[1]]
    assert len(predictions) == 1 + len(runner.prof["retrieval"])
    assert {option(c, "--max-ref-count") for c in predictions} == {"3"}


def test_model_trained_with_other_max_ref_count_is_refused(make_runner):
    runner = make_runner()
    save_ckpt(runner.base / "ckpt/inten/best.ckpt", max_ref_count=1)
    with pytest.raises(RuntimeError, match="max-ref-count 1"):
        runner.b5("marason")
    assert runner.cmds == []


# ----- behaviour of Lightning that the script relies on -----

class Tiny(pl.LightningModule):
    learning_rate, lr_decay_rate, weight_decay, warmup = 0.01, 0.5, 0.0, 2

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 1)
        self.lrs = []

    def training_step(self, batch, batch_idx):
        loss = (self.layer(batch[0]) - batch[1]).pow(2).mean()
        self.log("val_loss", loss, on_epoch=True, on_step=False)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=self.learning_rate)

    def on_train_batch_end(self, *args):
        self.lrs.append(self.trainer.optimizers[0].param_groups[0]["lr"])


def fit(model, folder, batch, accumulate, callbacks=()):
    gen = torch.Generator().manual_seed(0)
    data = torch.utils.data.TensorDataset(torch.randn(64, 4, generator=gen), torch.randn(64, 1, generator=gen))
    trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=1, accumulate_grad_batches=accumulate,
                         gradient_clip_val=5, gradient_clip_algorithm="value", default_root_dir=folder, logger=False,
                         enable_checkpointing=bool(callbacks), callbacks=list(callbacks),
                         enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(model, torch.utils.data.DataLoader(data, batch_size=batch))
    return trainer


def test_scheduler_counts_optimizer_steps(tmp_path):
    """4 x 4 gives the updates and learning rates of batch 16, with IntenGNN's own optimizer and scheduler."""
    inten_model = pytest.importorskip("ms_pred.marason.inten_model")

    class TinyWithIntenOptimizer(Tiny):
        configure_optimizers = inten_model.IntenGNN.configure_optimizers
        lr_scheduler_step = inten_model.IntenGNN.lr_scheduler_step

    models = {}
    for batch, accumulate in ((16, 1), (4, 4), (4, 1)):
        torch.manual_seed(0)
        model = TinyWithIntenOptimizer()
        trainer = fit(model, tmp_path, batch, accumulate)
        models[batch, accumulate] = model
        assert trainer.global_step == 64 // (batch * accumulate)
        assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == trainer.global_step
    assert models[4, 4].lrs[3::4] == pytest.approx(models[16, 1].lrs)
    assert torch.allclose(models[4, 4].layer.weight, models[16, 1].layer.weight, atol=1e-6)
    assert not torch.allclose(models[4, 1].layer.weight, models[16, 1].layer.weight, atol=1e-6)


def test_lightning_renames_the_new_best_checkpoint(tmp_path):
    """The reason for the check: a second training in the same folder leaves the old best.ckpt in place."""
    for expected in ("best.ckpt", "best-v1.ckpt"):
        callback = pl.callbacks.ModelCheckpoint(monitor="val_loss", dirpath=tmp_path, filename="best")
        fit(Tiny(), tmp_path, 16, 1, [callback])
        assert Path(callback.best_model_path).name == expected
    with pytest.raises(RuntimeError, match="best-v1.ckpt"):
        rmb.require_no_checkpoints(tmp_path)
