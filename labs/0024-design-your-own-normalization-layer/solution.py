# --- cell 1 ---
import numpy as np

def normalize(x):
    '''
    Apply normalization to a batch of feature vectors.
    
    Args:
        x: numpy array of shape (batch_size, features)
           Raw activations from a neural network layer
    
    Returns:
        numpy array of same shape (batch_size, features)
        Normalized activations
    
    Requirements:
        - Must not be the identity function
        - Must work on 2D arrays of any size
        - Must be deterministic
        - Must not produce NaN or Inf
        - Normalize across the LAST dimension (features)
    
    Hint: Modern LLMs use RMSNorm, which normalizes by the
    root mean square of the feature values. But you can
    implement any normalization you like!
    '''
    # TODO: Implement your normalization function
    
    eps = 1e-6
    
    rms = ((np.mean((x**2 + eps), axis=-1, keepdims=True)) ** 0.5) / 5.0
    #xmean = x.mean(-1, keepdims=True)
    #xvar = x.var(-1, keepdims=True)
    #return (x - xmean) / (xvar + eps) ** 0.5
    return x/rms

# --- cell 2 ---
