# --- cell 1 ---
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    """
    Train a PyTorch model and return training history.
    
    This is the standard PyTorch training pattern you'll use everywhere.
    Now you can use torch.optim to handle the gradient updates!
    
    Args:
        model: nn.Module to train
        X_train: training features, shape (N, ...)
        y_train: training labels, shape (N,)
        X_val: validation features, shape (M, ...)
        y_val: validation labels, shape (M,)
        epochs: number of training epochs
        batch_size: mini-batch size
        lr: learning rate
    
    Returns:
        history: List of dicts, one per epoch, with keys:
            - 'epoch': epoch number (starting from 1)
            - 'train_loss': average training loss for the epoch
            - 'val_loss': validation loss after the epoch
            - 'val_accuracy': validation accuracy after the epoch
    
    Steps:
        1. Create optimizer: optim.Adam(model.parameters(), lr=lr)
        2. Create loss function: nn.CrossEntropyLoss()
        3. For each epoch:
            a. Shuffle training data
            b. Loop over mini-batches:
                - optimizer.zero_grad()
                - Forward pass
                - Compute loss
                - loss.backward()
                - optimizer.step()
            c. Compute validation accuracy
            d. Append metrics to history
        4. Return history
    
    Hints:
        - torch.randperm(n) gives a random permutation for shuffling
        - Use model.train() before training, model.eval() before validation
        - Use torch.no_grad() during validation
        - logits.argmax(dim=1) gives predicted classes
    """
    # TODO: Implement the training loop
    
    # print(f"{model=}")
    history = []
    idx = torch.randperm(X_train.shape[0])
    optimizer = optim.Adam(model.parameters(), lr=lr)
    total_loss, batches = 0.0, 0
    
    for epoch in range(epochs):
        model.train()
        stats = {}
        stats["epoch"] = epoch+1
        for i in range(0, len(idx), batch_size):
            x = X_train[idx[i: i+batch_size]]
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y_train[idx[i: i+batch_size]])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches += 1
        stats['train_loss'] = total_loss / batches
            
        model.eval()
        with torch.no_grad():
            logits = model(X_val)
            loss = F.cross_entropy(logits, y_val)
        stats['val_loss'] = loss.item()
        
        m = torch.argmax(logits, dim=1)
        val_acc = (m == y_val).float().mean().item()
        stats["val_accuracy"] = val_acc
        history.append(stats)
    
    # Your code here
    
    return history

# --- cell 2 ---
