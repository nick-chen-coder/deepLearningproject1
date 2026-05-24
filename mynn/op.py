from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.W = initialize_method(size=(in_dim, out_dim))
        self.b = initialize_method(size=(1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        return X @ self.params['W'] + self.params['b']

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        self.grads['W'] = self.input.T @ grad
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)
        return grad @ self.params['W'].T
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 initialize_method=None, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        if initialize_method is None:
            scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
            self.W = np.random.normal(0, scale, size=(out_channels, in_channels, kernel_size, kernel_size))
        else:
            self.W = initialize_method(size=(out_channels, in_channels, kernel_size, kernel_size))

        self.b = np.zeros((1, out_channels, 1, 1))
        self.grads = {'W': None, 'b': None}
        self.input = None
        self.params = {'W': self.W, 'b': self.b}
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda


    def __call__(self, X) -> np.ndarray:
        return self.forward(X)
    
    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [1, out, in, k, k]
        no padding
        """
        self.input = X
        N, C, H, W = X.shape
        k, s, p = self.kernel_size, self.stride, self.padding
        if p > 0:
            X = np.pad(X, ((0,0), (0,0), (p, p), (p, p)), mode='constant')
        H_pad, W_pad = H + 2*p, W + 2*p
        H_out = (H_pad - k) // s + 1
        W_out = (W_pad - k) // s + 1
        shape = (N, C, k, k, H_out, W_out)
        strides = (X.strides[0], X.strides[1],
                   X.strides[2], X.strides[3],
                   X.strides[2] * s, X.strides[3] * s)
        patches = np.lib.stride_tricks.as_strided(X, shape=shape, strides=strides)
        cols = patches.transpose(0, 4, 5, 1, 2, 3).reshape(N * H_out * W_out, C * k * k)
        W_flat = self.params['W'].reshape(self.out_channels, -1)
        out = W_flat @ cols.T + self.params['b'].reshape(-1, 1)
        return out.reshape(self.out_channels, N, H_out, W_out).transpose(1, 0, 2, 3)

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        N, out_c, H_out, W_out = grads.shape
        k, s, p = self.kernel_size, self.stride, self.padding
        X = self.input
        N, C, H, W = X.shape
        if p > 0:
            X_pad = np.pad(X, ((0,0), (0,0), (p, p), (p, p)), mode='constant')
        else:
            X_pad = X
        H_pad, W_pad = H + 2*p, W + 2*p
        shape = (N, C, k, k, H_out, W_out)
        strides = (X_pad.strides[0], X_pad.strides[1],
                   X_pad.strides[2], X_pad.strides[3],
                   X_pad.strides[2] * s, X_pad.strides[3] * s)
        patches = np.lib.stride_tricks.as_strided(X_pad, shape=shape, strides=strides)
        cols = patches.transpose(0, 4, 5, 1, 2, 3).reshape(N * H_out * W_out, C * k * k)
        dout_flat = grads.transpose(1, 0, 2, 3).reshape(out_c, -1)
        self.grads['W'] = (dout_flat @ cols).reshape(self.params['W'].shape)
        self.grads['b'] = np.sum(grads, axis=(0, 2, 3), keepdims=True).reshape(self.params['b'].shape)
        dcols = dout_flat.T @ self.params['W'].reshape(out_c, -1)
        dcols_reshaped = dcols.reshape(N, H_out, W_out, C, k, k).transpose(0, 3, 4, 5, 1, 2)
        X_pad_grad = np.zeros((N, C, H_pad, W_pad))
        patch_view = np.lib.stride_tricks.as_strided(X_pad_grad, shape=shape, strides=strides)
        np.add.at(patch_view, (), dcols_reshaped)
        if p > 0:
            return X_pad_grad[:, :, p:-p, p:-p]
        return X_pad_grad
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}
        
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        # / ---- your codes here ----/
        self.labels = labels
        self.softmax_out = softmax(predicts)
        batch_size = labels.shape[0]
        one_hot = np.zeros_like(predicts)
        one_hot[np.arange(batch_size), labels] = 1
        self.one_hot = one_hot
        loss = -np.sum(one_hot * np.log(self.softmax_out + 1e-8)) / batch_size
        return loss
    
    def backward(self):
        # first compute the grads from the loss to the input
        # / ---- your codes here ----/
        self.grads = (self.softmax_out - self.one_hot) / self.one_hot.shape[0]
        # Then send the grads to model for back propagation
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition

class Dropout(Layer):
    def __init__(self, keep_prob=0.5):
        super().__init__()
        self.keep_prob = keep_prob
        self.mask = None
        self.training = True
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if not self.training or self.keep_prob >= 1.0:
            return X
        self.mask = np.random.binomial(1, self.keep_prob, size=X.shape) / self.keep_prob
        return X * self.mask

    def backward(self, grad):
        if not self.training or self.keep_prob >= 1.0:
            return grad
        return grad * self.mask

    def set_training(self, mode):
        self.training = mode