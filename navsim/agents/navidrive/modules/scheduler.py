import math

from torch.optim.lr_scheduler import _LRScheduler


class WarmupCosLR(_LRScheduler):
    """Stepped once per epoch: epoch e < warmup_epochs runs at lr * (e + 1) / warmup_epochs (warmup_epochs = 1: no
    ramp, epoch 0 at the full lr), then a cosine from lr down to min_lr at epoch `epochs`, min_lr after that."""

    def __init__(
        self, optimizer, min_lr, lr, warmup_epochs, epochs, last_epoch=-1, verbose=False
    ) -> None:
        self.min_lr = min_lr
        self.lr = lr
        self.epochs = epochs
        self.warmup_epochs = warmup_epochs
        # newer PyTorch LRScheduler.__init__ has no `verbose` argument
        try:
            super(WarmupCosLR, self).__init__(
                optimizer,
                last_epoch=last_epoch,
                verbose=verbose,
            )
        except TypeError:
            super(WarmupCosLR, self).__init__(
                optimizer,
                last_epoch=last_epoch,
            )
            self.verbose = verbose

    def state_dict(self):
        """Returns the state of the scheduler as a :class:`dict`.

        It contains an entry for every variable in self.__dict__ which
        is not the optimizer.
        """
        return {
            key: value for key, value in self.__dict__.items() if key != "optimizer"
        }

    def load_state_dict(self, state_dict):
        """Loads the schedulers state.

        Args:
            state_dict (dict): scheduler state. Should be an object returned
                from a call to :meth:`state_dict`.
        """
        self.__dict__.update(state_dict)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            lr = self.lr * (self.last_epoch + 1) / self.warmup_epochs
        elif self.last_epoch >= self.epochs:
            lr = self.min_lr
        else:
            lr = self.min_lr + 0.5 * (self.lr - self.min_lr) * (
                1
                + math.cos(
                    math.pi
                    * (self.last_epoch - self.warmup_epochs)
                    / (self.epochs - self.warmup_epochs)
                )
            )
        # per-group multiplier (NaviDriveAgent.get_optimizers sets lr_scale on every group)
        return [lr * group["lr_scale"] for group in self.optimizer.param_groups]
