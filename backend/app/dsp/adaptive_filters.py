import numpy as np

def nlms_filter(x: np.ndarray, d: np.ndarray, M: int, mu: float, eps: float = 1e-4):
    """
    Normalized Least Mean Squares (NLMS) adaptive filter.
    
    Parameters:
    x (np.ndarray): Reference input signal (noise-only).
    d (np.ndarray): Primary input signal (speech + noise).
    M (int): Filter order (number of taps).
    mu (float): Step size (adaptation rate). Should be between 0 and 2.
    eps (float): Small regularization term to avoid division by zero.
    
    Returns:
    y (np.ndarray): Filter output (estimated noise in the primary signal).
    e (np.ndarray): Error signal (clean speech estimate: d - y).
    w (np.ndarray): Final filter coefficients.
    """
    N = len(x)
    if len(d) != N:
        raise ValueError("Reference signal 'x' and primary signal 'd' must be of equal length.")
        
    # Initialize coefficients and output arrays
    w = np.zeros(M)
    y = np.zeros(N)
    e = np.zeros(N)
    
    # Pre-allocate input vector buffer for efficiency
    x_buffer = np.zeros(M)
    
    for n in range(N):
        # Update input vector by shifting in the new sample
        x_buffer = np.roll(x_buffer, 1)
        x_buffer[0] = x[n]
        
        # Calculate filter output (estimated noise)
        y[n] = np.dot(w, x_buffer)
        
        # Calculate error (enhanced signal)
        e[n] = d[n] - y[n]
        
        # Calculate energy of the current input vector
        norm_x = np.dot(x_buffer, x_buffer)
        
        # Weight update equation
        w += (mu / (norm_x + eps)) * e[n] * x_buffer
        
    return y, e, w
