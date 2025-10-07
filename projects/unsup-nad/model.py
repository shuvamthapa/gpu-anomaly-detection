import os
import numpy as np
import torch
import torch.nn as nn
from pytorch_lightning import LightningModule
from torchmetrics import Accuracy, Precision, Recall, F1Score
import matplotlib.image


################# BASIC AUTOENCODER ##########################
class AE_byhand(nn.Module):
    def __init__(self, channels, dim_input, kernel_size, Nfc, latent_dim, max_pooling_kernel=2):
        super(AE_byhand, self).__init__()
        self.channels = channels
        self.dim_input = dim_input
        self.kernel_size = kernel_size
        self.Nfc = Nfc
        self.latent_dim = latent_dim
        self.max_pooling_kernel = max_pooling_kernel

        # ENCODER
        self.encoder = nn.Sequential(
            nn.Conv2d(1, channels[0], kernel_size, padding="same"),
            nn.ELU(),
            nn.Conv2d(channels[0], channels[0], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[0]),
            nn.ELU(),
            nn.MaxPool2d(max_pooling_kernel),

            nn.Conv2d(channels[0], channels[1], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[1]),
            nn.ELU(),
            nn.Conv2d(channels[1], channels[1], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[1]),
            nn.ELU(),
            nn.MaxPool2d(max_pooling_kernel),

            nn.Conv2d(channels[1], channels[2], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[2]),
            nn.ELU(),
            nn.Conv2d(channels[2], channels[2], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[2]),
            nn.ELU(),

            nn.Conv2d(channels[2], 1, kernel_size=1),
            nn.Flatten(start_dim=1),
            nn.Linear((dim_input // (max_pooling_kernel ** 2)) * (dim_input // (max_pooling_kernel ** 2)), Nfc),
            nn.ELU(),
            nn.Linear(Nfc, latent_dim),
        )

        # DECODER
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, Nfc),
            nn.ELU(),
            nn.Linear(Nfc, (dim_input // (max_pooling_kernel ** 2)) * (dim_input // (max_pooling_kernel ** 2))),
            nn.ELU(),
            nn.Unflatten(1, (1, dim_input // (max_pooling_kernel ** 2), dim_input // (max_pooling_kernel ** 2))),

            nn.Conv2d(1, channels[2], kernel_size=1),
            nn.BatchNorm2d(channels[2]),
            nn.Conv2d(channels[2], channels[2], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[2]),
            nn.ELU(),
            nn.Conv2d(channels[2], channels[2], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[2]),
            nn.ELU(),
            nn.Upsample(scale_factor=max_pooling_kernel),

            nn.ConvTranspose2d(channels[2], channels[1], kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(channels[1]),
            nn.ELU(),
            nn.Conv2d(channels[1], channels[1], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[1]),
            nn.ELU(),
            nn.Upsample(scale_factor=max_pooling_kernel),

            nn.ConvTranspose2d(channels[1], channels[0], kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(channels[0]),
            nn.ELU(),
            nn.Conv2d(channels[0], channels[0], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[0]),
            nn.ELU(),
            nn.Conv2d(channels[0], 1, kernel_size, padding="same"),
            nn.Sigmoid(),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded


################# VARIATIONAL AUTOENCODER ##########################
class VAE(AE_byhand):
    def __init__(self, channels, dim_input, kernel_size, Nfc, latent_dim, max_pooling_kernel=2):
        super().__init__(channels, dim_input, kernel_size, Nfc, latent_dim, max_pooling_kernel)

        self.encoder = nn.Sequential(
            nn.Conv2d(1, channels[0], kernel_size, padding="same"),
            nn.ELU(),
            nn.Conv2d(channels[0], channels[0], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[0]),
            nn.ELU(),
            nn.MaxPool2d(max_pooling_kernel),

            nn.Conv2d(channels[0], channels[1], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[1]),
            nn.ELU(),
            nn.Conv2d(channels[1], channels[1], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[1]),
            nn.ELU(),
            nn.MaxPool2d(max_pooling_kernel),

            nn.Conv2d(channels[1], channels[2], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[2]),
            nn.ELU(),
            nn.Conv2d(channels[2], channels[2], kernel_size, padding="same"),
            nn.BatchNorm2d(channels[2]),
            nn.ELU(),

            nn.Conv2d(channels[2], 1, kernel_size=1),
            nn.Flatten(start_dim=1),
            nn.Linear((dim_input // (max_pooling_kernel ** 2)) * (dim_input // (max_pooling_kernel ** 2)), Nfc),
            nn.ELU(),
        )

        self.fc_mu = nn.Linear(Nfc, latent_dim)
        self.fc_logvar = nn.Linear(Nfc, latent_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        hidden = self.encoder(x)
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decoder(z)
        return reconstructed, mu, logvar


################# AE LIGHTNING MODULE ##########################
class AEModule(LightningModule):
    def __init__(self, channels, dim_input, kernel_size, Nfc, latent_dim, max_pooling_kernel, lr, threshold, wBCE):
        super().__init__()
        self.model = AE_byhand(channels, dim_input, kernel_size, Nfc, latent_dim, max_pooling_kernel)
        self.accuracy = Accuracy(task="binary")
        self.test_precision = Precision(task="binary")
        self.recall = Recall(task="binary")
        self.F1Score = F1Score(task="binary")
        self.lr = lr
        self.threshold = threshold
        self.wBCE = wBCE
        self.errors_list = []

    def weighted_BCELoss(self, pred, gt, batch_mean=False):
        weight_map = torch.ones_like(gt)
        weight_map[gt != 0] = self.wBCE
        restore_error = -torch.mean(weight_map * (gt * torch.log(pred + 1e-12) +
                                                  (1 - gt) * torch.log(1 - pred + 1e-12)), dim=(1, 2, 3))
        return restore_error if batch_mean else torch.mean(restore_error)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        batch = batch.unsqueeze(1)
        _, decoded = self(batch)
        loss = self.weighted_BCELoss(decoded, batch)
        self.log("Train/loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        batch = batch.unsqueeze(1)
        _, decoded = self(batch)
        loss = self.weighted_BCELoss(decoded, batch)
        self.errors_list.append(self.weighted_BCELoss(decoded, batch, batch_mean=True))
        self.log("Val/loss", loss, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        image, label = batch
        image = image.unsqueeze(1)
        _, decoded = self(image)
        errors = self.weighted_BCELoss(decoded, image, batch_mean=True)
        pred = (errors > self.threshold).long()
        self.accuracy(pred, label)
        self.test_precision(pred, label)
        self.recall(pred, label)
        self.F1Score(pred, label)
        self.log("Test/accuracy", self.accuracy, on_epoch=True, prog_bar=True)
        self.log("Test/precision", self.test_precision, on_epoch=True)
        self.log("Test/recall", self.recall, on_epoch=True)
        self.log("Test/F1Score", self.F1Score, on_epoch=True)

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.lr)
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.1),
                                 "monitor": "Val/loss"}}


################# VAE LIGHTNING MODULE ##########################
class VAEModule(LightningModule):
    def __init__(self, channels, dim_input, kernel_size, Nfc, latent_dim, max_pooling_kernel, lr, threshold, wBCE):
        super().__init__()
        self.model = VAE(channels, dim_input, kernel_size, Nfc, latent_dim, max_pooling_kernel)
        self.accuracy = Accuracy(task="binary")
        self.test_precision = Precision(task="binary")
        self.recall = Recall(task="binary")
        self.F1Score = F1Score(task="binary")
        self.lr = lr
        self.threshold = threshold
        self.wBCE = wBCE
        self.errors_list = []

    def weighted_BCELoss(self, pred, gt, batch_mean=False):
        weight_map = torch.ones_like(gt)
        weight_map[gt != 0] = self.wBCE
        restore_error = -torch.mean(weight_map * (gt * torch.log(pred + 1e-12) +
                                                  (1 - gt) * torch.log(1 - pred + 1e-12)), dim=(1, 2, 3))
        return restore_error if batch_mean else torch.mean(restore_error)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        batch = batch.unsqueeze(1)
        decoded, mu, logvar = self(batch)
        rec_loss = self.weighted_BCELoss(decoded, batch)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        final_loss = rec_loss + 0.00005 * kl_loss
        self.log("Train/loss", final_loss, prog_bar=True)
        return final_loss

    def validation_step(self, batch, batch_idx):
        batch = batch.unsqueeze(1)
        decoded, mu, logvar = self(batch)
        rec_loss = self.weighted_BCELoss(decoded, batch)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        final_loss = rec_loss + 0.00005 * kl_loss
        self.errors_list.append(self.weighted_BCELoss(decoded, batch, batch_mean=True))
        self.log("Val/loss", final_loss, prog_bar=True)
        return final_loss

    def test_step(self, batch, batch_idx):
        image, label = batch
        image = image.unsqueeze(1)
        decoded, mu, logvar = self(image)
        rec_loss = self.weighted_BCELoss(decoded, image, batch_mean=True)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        errors = rec_loss + 0.00005 * kl_loss
        pred = (errors > self.threshold).long()
        self.accuracy(pred, label)
        self.test_precision(pred, label)
        self.recall(pred, label)
        self.F1Score(pred, label)
        self.log("Test/accuracy", self.accuracy, on_epoch=True, prog_bar=True)
        self.log("Test/precision", self.test_precision, on_epoch=True)
        self.log("Test/recall", self.recall, on_epoch=True)
        self.log("Test/F1Score", self.F1Score, on_epoch=True)

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.lr)
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.1),
                                 "monitor": "Val/loss"}}
