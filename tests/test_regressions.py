import os
import runpy
import sys
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import model


class DcganRegressionTests(unittest.TestCase):
    def _load_main(self, tmp):
        argv = [
            "main.py",
            "--out_images", os.path.join(tmp, "imgs"),
            "--out_folder", os.path.join(tmp, "checkpoints"),
            "--dataroot", os.path.join(tmp, "dataset"),
            "--manualSeed", "0",
        ]
        with mock.patch.object(sys, "argv", argv):
            return runpy.run_path(os.path.join(REPO, "main.py"), run_name="dcgan_main_under_test")

    def test_generator_and_discriminator_forward_cpu(self):
        generator = model.Generator().eval()
        with torch.no_grad():
            fake = generator(torch.randn(1, 100, 1, 1))
        self.assertEqual(tuple(fake.shape), (1, 3, 96, 96))
        self.assertTrue(torch.isfinite(fake).all())
        discriminator = model.Discriminator().eval()
        with torch.no_grad():
            output = discriminator(fake)
        self.assertEqual(tuple(output.shape), (1, 1, 1, 1))
        self.assertTrue(bool((output >= 0).all() and (output <= 1).all()))

    def test_train_executes_one_full_step_on_cpu(self):
        class StopAfterOneBatch(Exception):
            pass

        class OneBatchLoader:
            def __len__(self):
                return 1

            def __iter__(self):
                yield (torch.randn(1, 3, 96, 96), torch.zeros(1, dtype=torch.long))
                raise StopAfterOneBatch()

        with tempfile.TemporaryDirectory() as tmp:
            namespace = self._load_main(tmp)
            train_fn = namespace["train"]
            saved_images = []
            module_globals = train_fn.__globals__
            with mock.patch.object(module_globals["dset"], "ImageFolder", return_value=object()), \
                 mock.patch.object(torch.utils.data, "DataLoader", return_value=OneBatchLoader()), \
                 mock.patch.object(module_globals["vutils"], "save_image",
                                   side_effect=lambda *args, **kwargs: saved_images.append(1)), \
                 mock.patch.object(nn, "BCEWithLogitsLoss",
                                   side_effect=AssertionError("discriminator already applies sigmoid")), \
                 mock.patch.object(nn, "BCELoss", wraps=nn.BCELoss) as bce_loss:
                with self.assertRaises(StopAfterOneBatch):
                    train_fn()
            self.assertEqual(len(saved_images), 2)
            self.assertTrue(bce_loss.called)


if __name__ == "__main__":
    unittest.main()
