

import matplotlib.pyplot as plt
import seaborn as sns
# from torchmetrics.classification import ConfusionMatrix

import torch.nn.functional as F


import pytorch_lightning as pl
import torch
import torchvision
from torch import nn

import segmentation_models_pytorch as smp

from lightly.loss import NTXentLoss
from lightly.models.modules import SimCLRProjectionHead
from lightly.transforms.simclr_transform import SimCLRTransform

from ssl_unet import load_ssl_weights


from lightly.loss import NTXentLoss
from lightly.models.modules.heads import SimCLRProjectionHead

from lightly.models.utils import (
    batch_shuffle,
    batch_unshuffle,
    deactivate_requires_grad,
    update_momentum,
)

from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassConfusionMatrix,
)


class SimCLRModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters()

        # create a ResNet backbone and remove the classification head
        resnet = torchvision.models.resnet18()
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        hidden_dim = resnet.fc.in_features
        self.projection_head = SimCLRProjectionHead(hidden_dim, hidden_dim, 128)

        self.criterion = NTXentLoss()

    def forward(self, x):
        h = self.backbone(x).flatten(start_dim=1)
        z = self.projection_head(h)
        return z

    def training_step(self, batch, batch_idx):
        x0 = batch['x0']
        x1 = batch['x1']
        # (x0, x1), l1, l2 = batch
        z0 = self.forward(x0)
        z1 = self.forward(x1)
        loss = self.criterion(z0, z1)
        self.log("train_loss_ssl", loss)
        # print("SSL loss: ", loss)
        return loss

    def configure_optimizers(self):
        optim = torch.optim.SGD(
            self.parameters(), lr=6e-2, momentum=0.9, weight_decay=5e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, self.trainer.max_epochs)
        return [optim], [scheduler]
    



class Classifier_SimCLRModel(pl.LightningModule):
    def __init__(self, backbone, num_classes):
        super().__init__()
        self.save_hyperparameters()
        # use the pretrained ResNet backbone
        self.backbone = backbone

        # freeze the backbone
        deactivate_requires_grad(backbone)

        # create a linear layer for our downstream classification model
        self.fc = nn.Linear(512, num_classes)

        self.criterion = nn.CrossEntropyLoss()

        self.backbone.eval()


        self.acc1 = MulticlassAccuracy(num_classes=num_classes, top_k=1)
        self.f1_macro = MulticlassF1Score(num_classes=num_classes, average='macro')
        self.cm = MulticlassConfusionMatrix(num_classes=num_classes)

        self.val_acc = MulticlassAccuracy(num_classes=num_classes, top_k=1)




    def forward(self, x):
        y_hat = self.backbone(x).flatten(start_dim=1)
        y_hat = self.fc(y_hat)
        return y_hat

    def training_step(self, batch, batch_idx):
        x = batch['image']
        y = batch['label']
        y_hat = self.forward(x)
        loss = self.criterion(y_hat, y)
        self.log("train_loss_fc", loss)
        return loss

    
    def validation_step(self, batch, batch_idx):
        x = batch['image']
        y = batch['label']
        y_hat = self.forward(x)

        val_loss = self.criterion(y_hat, y)
        self.val_acc.update(y_hat, y)

        self.log("val_loss", val_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_acc",  self.val_acc,  on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)


    def on_validation_epoch_end(self):
        self.val_acc.reset()


    def test_step(self, batch, batch_idx, dataloader_idx=0):
        x = batch['image']
        y = batch['label']
        y_hat = self.forward(x)

        probs = F.softmax(y_hat, dim=1) 
        top1_prob, top1_pred = probs.max(dim=1)


        logits = y_hat

        self.acc1.update(logits, y)
        self.f1_macro.update(logits, y)
        self.cm.update(logits, y)
        num = y.shape[0]
        top1_correct = (top1_pred == y).float().sum()

        top1_acc = top1_correct / num
        self.log(
            "test_top1_acc",
            top1_acc,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            add_dataloader_idx=True,
        )

        self.log(
            "test/acc@1",
            self.acc1,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            add_dataloader_idx=True,
        )

        self.log(
            "test/f1_macro",
            self.f1_macro,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            add_dataloader_idx=True,
        )
        


    def on_test_epoch_end(self, dataloader_idx=0):
        self.acc1.reset()
        self.f1_macro.reset()



    def configure_optimizers(self):
        optim = torch.optim.SGD(self.fc.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, self.trainer.max_epochs)
        return [optim], [scheduler]









class SimCLRModel_Joint(pl.LightningModule):
    def __init__(self, num_classes: int, lambda_cls: float = 1.0):
        super().__init__()
        self.save_hyperparameters()
        resnet = torchvision.models.resnet18()
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        hidden_dim = resnet.fc.in_features
        self.projection_head = SimCLRProjectionHead(hidden_dim, hidden_dim, 128)
        self.criterion = NTXentLoss()
        self.fc = nn.Linear(512, num_classes)
        self.criterion_cl = nn.CrossEntropyLoss()
        self.acc1 = MulticlassAccuracy(num_classes=num_classes, top_k=1)
        self.f1_macro = MulticlassF1Score(num_classes=num_classes, average='macro')
        self.cm = MulticlassConfusionMatrix(num_classes=num_classes)
        self.val_acc = MulticlassAccuracy(num_classes=num_classes, top_k=1)


    def forward(self, x):
        h = self.backbone(x).flatten(start_dim=1)
        z = self.projection_head(h)
        return z, h

    def training_step(self, batch, batch_idx):
        x0 = batch['x0']
        x1 = batch['x1']
        l1 = batch['label']
        batch_size = x0.shape[0]

        z0, h0 = self.forward(x0)
        z1, h1 = self.forward(x1)
        loss = self.criterion(z0, z1)
        self.log("train_loss_ssl", loss)
        # print("SSL loss: ", loss)

        x = batch['image']
        z, h = self.forward(x)
        labeled_mask = (l1 != -1)
        if labeled_mask.any():
            y = l1[labeled_mask].long()
            y_hat = self.fc(h[labeled_mask])
            cls_loss = self.criterion_cl(y_hat, y)
        else:
            cls_loss = torch.tensor(0.0, device=self.device)

        loss_total = loss + self.hparams.lambda_cls * cls_loss
        self.log("train_loss_ssl", loss)
        self.log("train_loss_cl", cls_loss)
        self.log("train_lambda_cls", self.hparams.lambda_cls)


        return loss_total
    
    def forward_CL(self, x):
        h = self.backbone(x).flatten(start_dim=1)
        y_hat = self.fc(h)
        return y_hat
    
    
    def validation_step(self, batch, batch_idx):
        x = batch['image']
        y = batch['label']
        y_hat = self.forward_CL(x)

        val_loss = self.criterion_cl(y_hat, y)

        self.val_acc.update(y_hat, y)

        self.log("val_loss", val_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_acc",  self.val_acc,  on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

    def on_validation_epoch_end(self):
        self.val_acc.reset()



    def test_step(self, batch, batch_idx, dataloader_idx=0):
        x = batch['image']
        y = batch['label']
        y_hat = self.forward_CL(x)

        probs = F.softmax(y_hat, dim=1) 
        top1_prob, top1_pred = probs.max(dim=1)
        logits = y_hat

        self.acc1.update(logits, y)
        self.f1_macro.update(logits, y)
        self.cm.update(logits, y)

        self.log(
            "test/acc",
            self.acc1,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            add_dataloader_idx=True,
        )

        self.log(
            "test/f1_macro",
            self.f1_macro,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            add_dataloader_idx=True,
        )

    def on_test_epoch_end(self, dataloader_idx=0):
        self.acc1.reset()
        self.f1_macro.reset()


    def configure_optimizers(self):
        optim = torch.optim.SGD(
            self.parameters(), lr=3e-2, momentum=0.9, weight_decay=5e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, self.trainer.max_epochs)
        return [optim], [scheduler]










