from typing import Any, Dict, Tuple

import torch
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy


class DiffusionModule(LightningModule):
    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool,
    ) -> None:
        """Initialize a `DiffusionModule`.

        :param net: The model to train.
        :param optimizer: The optimizer to use for training.
        :param scheduler: The learning rate scheduler to use for training.
        :param compile: Whether to `torch.compile` the net for training.
        """
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        self.net = net

        # for averaging loss across batches
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Not used; training and evaluation go through `model_step`."""
        return self.net(x)

    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.val_loss.reset()

    def model_step(self, batch) -> torch.Tensor:
        """Compute the training losses on a batch of configurations.

        :param batch: PyG batch with `pos`, `temperature`, `batch` and optionally `species`.
        :return: (total loss, denoising loss, virial loss or None).
        """
        pos = batch.pos
        batch_size = batch.num_graphs
        temperature = batch.temperature
        species = batch.species if hasattr(batch, "species") else None

        loss, denoise_loss, virial_loss = self.net(
            pos, temperature, batch.batch, batch_size, species
        )
        return loss, denoise_loss, virial_loss

    def log_gauge_loss(self, stage: str, batch, on_step: bool) -> None:
        """Log the gauge-offset regression loss if the net has a gauge (it is already part of
        the total loss; this only makes it visible)."""
        gauge_loss = getattr(self.net, "last_gauge_loss", None)
        if getattr(self.net, "gauge", None) is not None and gauge_loss is not None:
            self.log(
                f"{stage}/gauge_loss",
                gauge_loss,
                on_step=on_step,
                on_epoch=True,
                prog_bar=False,
                batch_size=batch.num_graphs,
            )

    def training_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Perform a single training step on a batch of data from the training set.

        :param batch: A PyG batch of configurations.
        :param batch_idx: The index of the current batch.
        :return: The total training loss.
        """
        loss, denoise_loss, virial_loss = self.model_step(batch)

        # update and log metrics
        self.train_loss(loss)
        if virial_loss is not None:
            self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)
            self.log(
                "train/denoise_loss",
                denoise_loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch.batch_size,
            )
            self.log(
                "train/virial_loss",
                virial_loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch.batch_size,
            )
        else:
            self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log_gauge_loss("train", batch, on_step=True)

        # return loss or backpropagation will fail
        return loss

    def on_train_epoch_end(self) -> None:
        "Lightning hook that is called when a training epoch ends."
        # calculate log_Z from sampling the net
        default_device = torch.get_default_device()
        torch.set_default_device("cuda")
        with torch.enable_grad():
            x, _, log_Z = self.net.sample(10, 100, 1000)

        # calculate pressure from x
        with torch.enable_grad():
            x, species, log_Z = self.net.sample(10, 200, 1000)
            x = x.reshape(10, 200, 3)
            species = species.reshape(10, 200)
            pressure_list = []
            energy_list = []

            tmp_sigma = self.net.target_system.sigma.clone().detach()
            self.net.target_system.sigma = self.net.target_system.sigma * 6.0
            tmp_truncation_distance = self.net.target_system.truncation_distance
            self.net.target_system.truncation_distance = (
                self.net.target_system.truncation_distance * 6.0
            )

            for j, pos in enumerate(x):
                T = 1.0

                species_i = torch.Tensor(species[j]).to(device=x.device).long()

                pos = pos * 6
                pos = torch.Tensor(pos).to(device=x.device)
                pos.requires_grad_(True)
                box_size = torch.Tensor([6.0]).to(device=x.device)
                box_size.requires_grad_(True)

                pos_expanded = pos.unsqueeze(1) - pos.unsqueeze(0)
                pos_expanded = pos_expanded - box_size * torch.round(pos_expanded / box_size)
                dist = torch.sum(pos_expanded.pow(2), dim=-1)

                mask = torch.eye(len(pos)).to(pos.device)
                R2 = dist + mask
                energy = (self.net.target_system.U_ij(R2, species_i, 0.0) * (1 - mask)).sum()

                dU_dx, dU_dL = torch.autograd.grad(energy, [pos, box_size])

                energy_list.append(energy.item() + (3 / 2) * pos.shape[0] * T)

                rho = pos.shape[0] / (box_size**3)

                pressure = (
                    rho * T
                    - (dU_dx * pos).sum() / (3 * box_size**3)
                    - (1 / (3 * box_size**2)) * dU_dL
                )
                pressure_list.append(pressure.item())

            self.net.target_system.sigma = tmp_sigma
            self.net.target_system.truncation_distance = tmp_truncation_distance

            self.log(
                "val/pressure",
                torch.tensor(pressure_list).mean(),
                on_step=False,
                on_epoch=True,
                prog_bar=True,
            )

        self.log("val/log_Z", log_Z, on_step=False, on_epoch=True, prog_bar=False)
        torch.set_default_device(default_device)

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        """Perform a single validation step on a batch of data from the validation set.

        :param batch: A PyG batch of configurations.
        :param batch_idx: The index of the current batch.
        """
        loss, denoise_loss, virial_loss = self.model_step(batch)

        # update and log metrics
        self.val_loss(loss)
        if virial_loss is not None:
            self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
            self.log(
                "val/denoise_loss",
                denoise_loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch.batch_size,
            )
            self.log(
                "val/virial_loss",
                virial_loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch.batch_size,
            )
        else:
            self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log_gauge_loss("val", batch, on_step=False)

        # log the learning rate
        lightning_optimizer = self.optimizers()
        for i, param_group in enumerate(lightning_optimizer.optimizer.param_groups):
            self.log(
                "learning_rate",
                param_group["lr"],
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch.batch_size,
            )

    def on_validation_epoch_end(self) -> None:
        "Lightning hook that is called when a validation epoch ends."
        pass

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        """Perform a single test step on a batch of data from the test set.

        :param batch: A PyG batch of configurations.
        :param batch_idx: The index of the current batch.
        """
        torch.set_grad_enabled(True)
        loss, denoise_loss, virial_loss = self.model_step(batch)

        # update and log metrics
        self.test_loss(loss)
        if virial_loss is not None:
            self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)
            self.log(
                "test/denoise_loss",
                denoise_loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch.batch_size,
            )
            self.log(
                "test/virial_loss",
                virial_loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch.batch_size,
            )
        else:
            self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log_gauge_loss("test", batch, on_step=False)

    def on_test_epoch_end(self) -> None:
        """Lightning hook that is called when a test epoch ends."""
        pass

    def setup(self, stage: str) -> None:
        """Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.

        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        """Choose what optimizers and learning-rate schedulers to use in your optimization.

        Examples:
            https://lightning.ai/docs/pytorch/latest/common/lightning_module.html#configure-optimizers

        :return: A dict containing the configured optimizers and learning-rate schedulers to be used for training.
        """
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}


if __name__ == "__main__":
    _ = DiffusionModule(None, None, None, None)
