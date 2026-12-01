"""Atomic epoch checkpoints that share the best model with the restart state."""

import os

import torch

from runtime import read_json, save_tensor, write_json
from .optimizer_archive import FILENAME as COMPRESSED_OPTIMIZER, load_optimizer, save_optimizer


def link_model(source, target):
    """Publish a hard link on the same run filesystem without copying model weights."""
    if target.exists() and source.samefile(target):
        return
    temporary = target.with_name(".cir-partial-" + target.name)
    temporary.unlink(missing_ok=True)
    os.link(source, temporary)
    os.replace(temporary, target)


def state_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(state_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(state_bytes(v) for v in value)
    return 0


class EpochCheckpoints:
    def __init__(self, output):
        self.output = output
        self.epochs = output / "checkpoints"
        self.restart = output / "restart.json"
        self.best = output / "best.pt"
        self.complete = output / "complete.json"
        self.legacy = output / "restart.pt"

    def directory(self, epoch):
        return self.epochs / f"epoch-{epoch}"

    def prune(self, current=None, best=None):
        # Keep the committed epoch intact until its successor has been published.
        for directory in self.epochs.glob("epoch-*"):
            if not directory.is_dir() or not directory.name[6:].isdigit():
                continue
            epoch = int(directory.name[6:])
            if epoch != current:
                (directory / "optimizer.pt").unlink(missing_ok=True)
                (directory / COMPRESSED_OPTIMIZER).unlink(missing_ok=True)
                if epoch != best:
                    (directory / "model.pt").unlink(missing_ok=True)
                if not any(directory.iterdir()):
                    directory.rmdir()

    def recover(self):
        """Reconcile derived links if the prior process stopped during publication."""
        if self.complete.exists():
            if not self.best.is_file():
                raise FileNotFoundError(f"Completed COMBINER run is missing {self.best}")
            self.restart.unlink(missing_ok=True)
            self.legacy.unlink(missing_ok=True)
            self.prune()
        elif self.restart.exists():
            meta = read_json(self.restart)
            link_model(self.directory(meta["best_epoch"]) / "model.pt", self.best)
            write_json(self.output / "history.json", meta["history"])
            self.prune(current=meta["epoch"], best=meta["best_epoch"])
            self.legacy.unlink(missing_ok=True)
        elif self.legacy.exists():
            # Preserve the best referenced by an older, combined restart.pt.
            state = torch.load(self.legacy, map_location="cpu", weights_only=True, mmap=True)
            best_epoch = max(state["history"], key=lambda row: row["selection_score"])["epoch"]
            path = self.directory(best_epoch)
            path.mkdir(parents=True, exist_ok=True)
            link_model(self.best, path / "model.pt")
        elif not (self.output / "history.json").exists():
            self.prune()

    def restore(self, model, optimizer, scaler):
        if not self.restart.exists() and not self.legacy.exists():
            return 0, []
        if self.restart.exists():
            meta = read_json(self.restart)
            directory = self.directory(meta["epoch"])
            weights = torch.load(directory / "model.pt", map_location="cpu", weights_only=True, mmap=True)
            if weights["epoch"] != meta["epoch"]:
                raise ValueError("Restart manifest and model checkpoint refer to different epochs")
            model.load_state_dict(weights["model"], strict=True)
            del weights
            optimizer_file = meta.get("optimizer_file", "optimizer.pt")
            if optimizer_file == COMPRESSED_OPTIMIZER:
                state = load_optimizer(directory / optimizer_file)
            elif optimizer_file == "optimizer.pt":
                state = torch.load(directory / optimizer_file, map_location="cpu", weights_only=True, mmap=True)
            else:
                raise ValueError(f"Unsupported optimizer checkpoint file: {optimizer_file!r}")
            if state["epoch"] != meta["epoch"]:
                raise ValueError("Restart manifest and optimizer checkpoint refer to different epochs")
        else:
            state = torch.load(self.legacy, map_location="cpu", weights_only=True, mmap=True)
            model.load_state_dict(state["model"], strict=True)
            meta = state
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        return meta["epoch"], meta["history"]

    def publish(self, weights, optimizer, scaler, history, save_restart, final):
        epoch = weights["epoch"]
        best_row = max(history, key=lambda row: row["selection_score"])
        best_epoch = best_row["epoch"]
        directory = self.directory(epoch)
        restart = save_restart and not final
        if restart or best_epoch == epoch:
            save_tensor(directory / "model.pt", weights)
        if restart:
            optimizer_state = optimizer.state_dict()
            path = directory / COMPRESSED_OPTIMIZER
            save_optimizer(path, dict(epoch=epoch, optimizer=optimizer_state, scaler=scaler.state_dict()))
            print(f"AdamW restart | {state_bytes(optimizer_state['state']) / 2**30:.2f} GiB tensors"
                  f" → {path.stat().st_size / 2**30:.2f} GiB on disk", flush=True)
            # Both files are durable to ordinary process interruption before the
            # manifest advances. A restart never mixes model and optimizer epochs.
            write_json(self.restart, dict(epoch=epoch, history=history, best_epoch=best_epoch,
                                          optimizer_file=COMPRESSED_OPTIMIZER))
        if best_epoch == epoch:
            link_model(directory / "model.pt", self.best)
        write_json(self.output / "history.json", history)
        if final:
            write_json(self.complete, dict(epochs=epoch, best_epoch=best_epoch, best_score=best_row["selection_score"]))
            self.restart.unlink(missing_ok=True)
        if restart or final:
            self.legacy.unlink(missing_ok=True)
        self.prune(current=epoch if restart else None, best=best_epoch if not final else None)
