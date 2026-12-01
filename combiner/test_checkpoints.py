"""Regression checks for interrupted COMBINER checkpoint publication (CPU)."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from .checkpoints import EpochCheckpoints


class CheckpointRecoveryTest(unittest.TestCase):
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
