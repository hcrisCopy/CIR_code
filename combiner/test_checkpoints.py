"""Regression checks for interrupted COMBINER checkpoint publication (CPU)."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from runtime import read_json, write_json
from .checkpoints import EpochCheckpoints
from .optimizer_archive import FILENAME, load_optimizer, save_optimizer


class CheckpointRecoveryTest(unittest.TestCase):
    def test_archive_preserves_bit_patterns_and_interrupted_overwrite(self):
        # Include both signed zeros, subnormals, infinities and a noncanonical NaN.
        bits = torch.tensor([0, -2147483648, 1, -1, 2139095040, -8388608, 2143363909], dtype=torch.int32)
        first = bits.view(torch.float32).repeat(13).reshape(7, 13).T
        second = torch.tensor([0.0, -0.0, 3.125, -7.5], dtype=torch.float64)
        moment = dict(step=torch.tensor(17.), exp_avg=first, exp_avg_sq=second, empty=second[:0], label="adam")
        groups = [{"params": [0], "lr": 1e-6, "betas": (0.9, 0.999)}]
        payload = dict(optimizer=dict(state={0: moment}, param_groups=groups), epoch=4, scaler={"scale": 65536.})
        with TemporaryDirectory() as run:
            path = Path(run) / FILENAME
            with patch("combiner.optimizer_archive.BLOCK_BYTES", 48):
                save_optimizer(path, payload)
            original = path.read_bytes()
            with patch("combiner.optimizer_archive._write_tensor", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    save_optimizer(path, payload)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(run).iterdir()), [path])
            stored = load_optimizer(path)
            self.assertEqual(stored["epoch"], 4)
            self.assertEqual(stored["scaler"], payload["scaler"])
            self.assertEqual(stored["optimizer"]["param_groups"], groups)
            restored = stored["optimizer"]["state"][0]
            self.assertEqual(restored["label"], moment["label"])
            for key in ("step", "exp_avg", "exp_avg_sq", "empty"):
                before, after = moment[key], restored[key]
                self.assertEqual((before.shape, before.dtype), (after.shape, after.dtype))
                self.assertTrue(torch.equal(before.reshape(-1).view(torch.uint8), after.reshape(-1).view(torch.uint8)))

    def test_previous_optimizer_pt_restores(self):
        with TemporaryDirectory() as run:
            store = EpochCheckpoints(Path(run))
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters())
            model(torch.ones(1, 2)).sum().backward()
            optimizer.step()
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            history = [dict(epoch=1, selection_score=10)]
            expected = optimizer.state[model.weight]["exp_avg_sq"].clone()
            directory = store.directory(1)
            directory.mkdir(parents=True)
            torch.save(dict(epoch=1, model=model.state_dict()), directory / "model.pt")
            torch.save(dict(epoch=1, optimizer=optimizer.state_dict(), scaler=scaler.state_dict()),
                       directory / "optimizer.pt")
            write_json(store.restart, dict(epoch=1, best_epoch=1, history=history))
            optimizer.state.clear()
            store.recover()
            self.assertEqual(store.restore(model, optimizer, scaler), (1, history))
            self.assertTrue(torch.equal(optimizer.state[model.weight]["exp_avg_sq"], expected))

    def test_interruptions_on_both_sides_of_manifest_switch(self):
        with TemporaryDirectory() as run:
            store = EpochCheckpoints(Path(run))
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters())
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            history = []

            def epoch(number, score, final=False):
                optimizer.zero_grad()
                model(torch.ones(1, 2)).sum().backward()
                optimizer.step()
                history.append(dict(epoch=number, selection_score=score))
                store.publish(dict(epoch=number, model=model.state_dict()),
                              optimizer, scaler, history, save_restart=True, final=final)

            epoch(1, 10)
            self.assertEqual(read_json(store.restart)["optimizer_file"], FILENAME)
            self.assertTrue(store.best.samefile(store.directory(1) / "model.pt"))
            with patch("combiner.checkpoints.link_model", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    epoch(2, 20)
            store.recover()
            self.assertTrue(store.best.samefile(store.directory(2) / "model.pt"))
            self.assertFalse(store.directory(1).exists())
            expected_weights = model.weight.detach().clone()
            expected_moment = optimizer.state[model.weight]["exp_avg"].clone()

            with patch("combiner.checkpoints.write_json", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    epoch(3, 30)
            store.recover()
            self.assertFalse(store.directory(3).exists())
            resumed_epoch, history = store.restore(model, optimizer, scaler)
            self.assertEqual(resumed_epoch, 2)
            self.assertEqual(len(history), 2)
            torch.testing.assert_close(model.weight, expected_weights, rtol=0, atol=0)
            torch.testing.assert_close(optimizer.state[model.weight]["exp_avg"], expected_moment, rtol=0, atol=0)

            epoch(3, 15, final=True)
            store.recover()
            self.assertTrue(store.complete.exists())
            self.assertFalse(store.restart.exists())
            self.assertEqual(list(store.epochs.iterdir()), [])
            self.assertEqual(torch.load(store.best, weights_only=True)["epoch"], 2)


if __name__ == "__main__":
    unittest.main()
