from .op import *
import pickle

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        for i in range(len(self.size_list) - 1):
            self.layers = []
            for i in range(len(self.size_list) - 1):
                layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
                layer.W = param_list[i + 2]['W']
                layer.b = param_list[i + 2]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = param_list[i + 2]['weight_decay']
                layer.weight_decay_lambda = param_list[i+2]['lambda']
                if self.act_func == 'Logistic':
                    raise NotImplemented
                elif self.act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(self.size_list) - 2:
                    self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
        

class ResBlock(Layer):
    """Residual block with skip connection."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.optimizable = False
        self.conv1 = conv2D(in_channels, out_channels, 3, padding=1, stride=stride)
        self.relu1 = ReLU()
        self.conv2 = conv2D(out_channels, out_channels, 3, padding=1, stride=1)
        self.relu2 = ReLU()
        self.shortcut = None
        if in_channels != out_channels or stride != 1:
            self.shortcut = conv2D(in_channels, out_channels, 1, stride=stride)
        self.internal_layers = [self.conv1, self.relu1, self.conv2]
        if self.shortcut:
            self.internal_layers.append(self.shortcut)

    def forward(self, X):
        identity = X
        out = self.conv1(X)
        out = self.relu1(out)
        out = self.conv2(out)
        if self.shortcut:
            identity = self.shortcut(X)
        out = out + identity
        out = self.relu2(out)
        return out

    def __call__(self, X):
        return self.forward(X)

    def backward(self, grad):
        grad = self.relu2.backward(grad)
        grad_out = self.conv2.backward(grad)
        grad_out = self.relu1.backward(grad_out)
        grad_out = self.conv1.backward(grad_out)
        if self.shortcut:
            grad_shortcut = self.shortcut.backward(grad)
            return grad_out + grad_shortcut
        return grad_out + grad

class Model_CNN(Layer):
    """
    A model with conv2D layers. Implement it using the operators you have written in op.py
    """
    def __init__(self):
        super().__init__()
        self.conv1 = conv2D(1, 16, 3, padding=1, stride=1)
        self.relu1 = ReLU()
        self.block1 = ResBlock(16, 16, stride=1)
        self.block2 = ResBlock(16, 32, stride=2)
        self.block3 = ResBlock(32, 64, stride=2)
        self.linear = Linear(64, 10)
        self.layers = [self.conv1, self.relu1]
        for b in [self.block1, self.block2, self.block3]:
            self.layers.extend(b.internal_layers)
        self.layers.append(self.linear)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        out = self.conv1(X)
        out = self.relu1(out)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        self._pool_shape = out.shape
        out = out.mean(axis=(2, 3))
        out = self.linear(out)
        return out

    def backward(self, loss_grad):
        _, C, H, W = self._pool_shape
        grad = self.linear.backward(loss_grad)
        grad = grad.reshape(-1, C, 1, 1) / (H * W)
        grad = np.broadcast_to(grad, self._pool_shape).copy()
        grad = self.block3.backward(grad)
        grad = self.block2.backward(grad)
        grad = self.block1.backward(grad)
        grad = self.relu1.backward(grad)
        grad = self.conv1.backward(grad)
        return grad

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            saved_params = pickle.load(f)
        idx = 0
        for layer in self.layers:
            if layer.optimizable:
                layer.params['W'] = saved_params[idx]['W']
                layer.params['b'] = saved_params[idx]['b']
                layer.W = saved_params[idx]['W']
                layer.b = saved_params[idx]['b']
                layer.weight_decay = saved_params[idx]['weight_decay']
                layer.weight_decay_lambda = saved_params[idx]['lambda']
                idx += 1

    def save_model(self, save_path):
        param_list = []
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W': layer.params['W'], 'b': layer.params['b'],
                                   'weight_decay': layer.weight_decay,
                                   'lambda': layer.weight_decay_lambda})
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)

class Model_MLP_Drop(Layer):
    """
    MLP model with Dropout support.
    Args:
        size_list: list of layer dimensions, e.g., [784, 600, 10]
        act_func: activation function, only 'ReLU' is implemented here
        lambda_list: weight decay coefficients for each linear layer
        dropout_rate: dropout probability (fraction of neurons dropped) between 0 and 1.
                      Default 0.0 means no dropout.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None, dropout_rate=0.0):
        self.size_list = size_list
        self.act_func = act_func
        self.dropout_rate = dropout_rate

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                # Linear layer
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                self.layers.append(layer)

                # Activation (for all but last layer we add activation, for last layer no activation after linear)
                if i < len(size_list) - 2:
                    if act_func == 'ReLU':
                        self.layers.append(ReLU())
                    elif act_func == 'Logistic':
                        raise NotImplementedError("Logistic not implemented")
                    # Dropout after activation, but not after the final layer
                    if dropout_rate > 0.0:
                        self.layers.append(Dropout(keep_prob=1.0 - dropout_rate))
                else:
                    # Last layer: no activation, no dropout
                    pass

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, \
            'Model has not been initialized. Use load_model or create with size_list and act_func.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def set_training(self, mode=True):
        """Set training mode for all Dropout layers in the model."""
        for layer in self.layers:
            if isinstance(layer, Dropout):
                layer.set_training(mode)

    def load_model(self, param_list):
        """Load model from a file saved by save_model."""
        with open(param_list, 'rb') as f:
            saved = pickle.load(f)
        self.size_list = saved[0]
        self.act_func = saved[1]
        self.dropout_rate = saved[2]   # we also save dropout_rate

        self.layers = []
        for i in range(len(self.size_list) - 1):
            # Linear
            layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
            state = saved[i + 3]        # each layer's state (W,b,weight_decay,lambda)
            layer.W = state['W']
            layer.b = state['b']
            layer.params['W'] = layer.W
            layer.params['b'] = layer.b
            layer.weight_decay = state['weight_decay']
            layer.weight_decay_lambda = state['lambda']
            self.layers.append(layer)

            # Activation and dropout (only for non-last layers)
            if i < len(self.size_list) - 2:
                if self.act_func == 'ReLU':
                    self.layers.append(ReLU())
                if self.dropout_rate > 0.0:
                    self.layers.append(Dropout(keep_prob=1.0 - self.dropout_rate))

    def save_model(self, save_path):
        """Save model parameters and structure (including dropout_rate)."""
        param_list = [self.size_list, self.act_func, self.dropout_rate]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({
                    'W': layer.params['W'],
                    'b': layer.params['b'],
                    'weight_decay': layer.weight_decay,
                    'lambda': layer.weight_decay_lambda
                })
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)