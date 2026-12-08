# --- cell 1 ---
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters
from tinygrad.nn.optim import Adam

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    """
    Train a tinygrad model and return per-epoch metrics.

    Steps:
    1. Create optimizer: Adam(get_parameters(model), lr=lr).
    2. For each epoch:
       a. Shuffle training data (Tensor.randperm or numpy shuffle).
       b. Iterate mini-batches: zero_grad -> forward -> loss -> backward -> step.
       c. Set Tensor.training = False, evaluate on val set.
       d. Append {'epoch', 'train_loss', 'val_loss', 'val_accuracy'} to history.
    3. Return the history list.
    """
    history, stats = [], {}
    # TODO: implement the training loop
    #1. Create optimizer: Adam(get_parameters(model), lr=lr).
    optimizer = Adam(get_parameters(model), lr=lr)
    #print(X_train.shape)
    #2. For each epoch:
    
    for epoch in range(epochs):
        Tensor.training = True
        #a. Shuffle training data (Tensor.randperm or numpy shuffle).
        idx = Tensor.randperm(X_train.shape[0])
        total_loss, nbatches = 0.0, 0
        #b. Iterate mini-batches: zero_grad -> forward -> loss -> backward -> step.
        for i in range(0, len(idx), batch_size):
           x = X_train[idx[i: i+batch_size]]
           optimizer.zero_grad()
           logits = model(x)
           #print(logits)
           loss = logits.cross_entropy(y_train[idx[i: i+batch_size]])
           loss.backward()
           optimizer.step()
           total_loss += loss.item()
           nbatches += 1
        #c. Set Tensor.training = False, evaluate on val set.   
        Tensor.training = False
        logits = model(X_val)
        val_loss = logits.cross_entropy(y_val).item()
        m = logits.argmax(1)
        val_accuracy = (m==y_val).float().mean().item()
        #d. Append {'epoch', 'train_loss', 'val_loss', 'val_accuracy'} to history.
        stats = {
            'epoch': epoch,
            'train_loss':total_loss/nbatches, 
            'val_loss':val_loss, 
            'val_accuracy':val_accuracy,
        }
        history.append(stats)
    #3. Return the history list.
    return history

# --- cell 2 ---
