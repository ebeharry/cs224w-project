"""Shared training loop: Adam with early stopping on validation F1."""
import torch

MAX_EPOCHS = 100
PATIENCE = 10  # epochs without val-F1 improvement before stopping


def fit(model, train_epoch, val_f1, lr, weight_decay):
    """Train a model with early stopping and load its best weights.

    Each epoch runs one pass over the training data and then scores the model on
    the validation set. Training stops after PATIENCE epochs without a new best
    validation F1, and the weights from the best epoch are restored.

    Args:
        model: The torch module to train. It is put in train mode before every
            epoch; `val_f1` is responsible for switching it to eval mode.
        train_epoch: Callable taking the optimizer that runs one pass over the
            training data.
        val_f1: Callable taking no arguments that returns the bot-class F1 on the
            validation set.
        lr: Adam learning rate.
        weight_decay: Adam weight decay (L2 penalty).

    Returns:
        A tuple (epoch, best_f1): the last epoch that ran and the best validation
        F1 reached.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_f1, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_epoch(optimizer)
        f1 = val_f1()
        if f1 > best_f1:
            best_f1, bad_epochs = f1, 0
            best_state = {n: p.clone() for n, p in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return epoch, best_f1
