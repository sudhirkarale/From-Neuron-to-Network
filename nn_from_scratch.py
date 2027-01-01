"""From Neuron to Network (Sudhir Karale, 2027): complete reference implementation from Appendix C. Public domain (CC0 1.0)."""
import numpy as np


def spiral_data(samples, classes, seed=0):
    """Spiral dataset: `samples` points per class, 2 features."""
    rng = np.random.default_rng(seed)
    X = np.zeros((samples * classes, 2))
    y = np.zeros(samples * classes, dtype=int)
    for c in range(classes):
        ix = range(samples * c, samples * (c + 1))
        r = np.linspace(0.0, 1, samples)
        t = np.linspace(c * 4, (c + 1) * 4, samples) + rng.normal(0, 0.2, samples)
        X[ix] = np.c_[r * np.sin(t * 2.5), r * np.cos(t * 2.5)]
        y[ix] = c
    return X, y


class Layer_Dense:
    def __init__(self, n_inputs, n_neurons, l1_w=0., l2_w=0., l1_b=0., l2_b=0.):
        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))
        self.l1_w, self.l2_w, self.l1_b, self.l2_b = l1_w, l2_w, l1_b, l2_b

    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases

    def backward(self, dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)          # X^T . dL/dz
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)   # sum of rows
        if self.l1_w > 0:
            self.dweights += self.l1_w * np.sign(self.weights)
        if self.l2_w > 0:
            self.dweights += 2 * self.l2_w * self.weights
        if self.l1_b > 0:
            self.dbiases += self.l1_b * np.sign(self.biases)
        if self.l2_b > 0:
            self.dbiases += 2 * self.l2_b * self.biases
        self.dinputs = np.dot(dvalues, self.weights.T)          # dL/dz . W^T


class Activation_ReLU:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()          # step 1
        self.dinputs[self.inputs <= 0] = 0     # step 2


class Activation_Softmax:
    def forward(self, inputs):
        exp = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        self.output = exp / np.sum(exp, axis=1, keepdims=True)


class Loss_CategoricalCrossentropy:
    def forward(self, y_pred, y_true):
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
        if y_true.ndim == 1:
            correct = y_pred[range(len(y_pred)), y_true]
        else:
            correct = np.sum(y_pred * y_true, axis=1)
        return np.mean(-np.log(correct))

    def backward(self, dvalues, y_true):
        samples, labels = dvalues.shape
        if y_true.ndim == 1:
            y_true = np.eye(labels)[y_true]
        self.dinputs = -y_true / dvalues / samples

    @staticmethod
    def regularization_loss(layer):
        r = 0
        if layer.l1_w > 0: r += layer.l1_w * np.sum(np.abs(layer.weights))
        if layer.l2_w > 0: r += layer.l2_w * np.sum(layer.weights ** 2)
        if layer.l1_b > 0: r += layer.l1_b * np.sum(np.abs(layer.biases))
        if layer.l2_b > 0: r += layer.l2_b * np.sum(layer.biases ** 2)
        return r


class Softmax_CE:
    """Softmax activation + cross-entropy loss with the combined gradient."""
    def __init__(self):
        self.activation = Activation_Softmax()
        self.loss = Loss_CategoricalCrossentropy()

    def forward(self, inputs, y_true):
        self.activation.forward(inputs)
        self.output = self.activation.output
        return self.loss.forward(self.output, y_true)

    def backward(self, dvalues, y_true):
        samples = len(dvalues)
        if y_true.ndim == 2:
            y_true = np.argmax(y_true, axis=1)
        self.dinputs = dvalues.copy()
        self.dinputs[range(samples), y_true] -= 1   # predicted - ground truth
        self.dinputs = self.dinputs / samples       # normalize


class Layer_Dropout:
    def __init__(self, rate):
        self.rate = rate                       # fraction of neurons to drop

    def forward(self, inputs, training=True):
        self.inputs = inputs
        if not training:
            self.output = inputs.copy(); return
        keep = 1 - self.rate
        self.mask = np.random.binomial(1, keep, size=inputs.shape) / keep
        self.output = inputs * self.mask

    def backward(self, dvalues):
        self.dinputs = dvalues * self.mask


class Optimizer_SGD:
    def __init__(self, learning_rate=1.0, decay=0., momentum=0.):
        self.lr0 = self.lr = learning_rate
        self.decay, self.momentum, self.t = decay, momentum, 0

    def pre_update(self):
        if self.decay:
            self.lr = self.lr0 / (1 + self.decay * self.t)

    def update(self, layer):
        if self.momentum:
            if not hasattr(layer, 'w_mom'):
                layer.w_mom = np.zeros_like(layer.weights)
                layer.b_mom = np.zeros_like(layer.biases)
            layer.w_mom = self.momentum * layer.w_mom - self.lr * layer.dweights
            layer.b_mom = self.momentum * layer.b_mom - self.lr * layer.dbiases
            layer.weights += layer.w_mom
            layer.biases += layer.b_mom
        else:
            layer.weights += -self.lr * layer.dweights
            layer.biases += -self.lr * layer.dbiases

    def post_update(self):
        self.t += 1


class Optimizer_Adagrad(Optimizer_SGD):
    def __init__(self, learning_rate=1.0, decay=0., epsilon=1e-7):
        super().__init__(learning_rate, decay); self.eps = epsilon

    def update(self, layer):
        if not hasattr(layer, 'w_cache'):
            layer.w_cache = np.zeros_like(layer.weights)
            layer.b_cache = np.zeros_like(layer.biases)
        layer.w_cache += layer.dweights ** 2
        layer.b_cache += layer.dbiases ** 2
        layer.weights += -self.lr * layer.dweights / (np.sqrt(layer.w_cache) + self.eps)
        layer.biases += -self.lr * layer.dbiases / (np.sqrt(layer.b_cache) + self.eps)


class Optimizer_RMSprop(Optimizer_SGD):
    def __init__(self, learning_rate=0.001, decay=0., epsilon=1e-7, rho=0.9):
        super().__init__(learning_rate, decay); self.eps, self.rho = epsilon, rho

    def update(self, layer):
        if not hasattr(layer, 'w_cache'):
            layer.w_cache = np.zeros_like(layer.weights)
            layer.b_cache = np.zeros_like(layer.biases)
        layer.w_cache = self.rho * layer.w_cache + (1 - self.rho) * layer.dweights ** 2
        layer.b_cache = self.rho * layer.b_cache + (1 - self.rho) * layer.dbiases ** 2
        layer.weights += -self.lr * layer.dweights / (np.sqrt(layer.w_cache) + self.eps)
        layer.biases += -self.lr * layer.dbiases / (np.sqrt(layer.b_cache) + self.eps)


class Optimizer_Adam(Optimizer_SGD):
    def __init__(self, learning_rate=0.001, decay=0., epsilon=1e-7, beta_1=0.9, beta_2=0.999):
        super().__init__(learning_rate, decay)
        self.eps, self.b1, self.b2 = epsilon, beta_1, beta_2

    def update(self, layer):
        if not hasattr(layer, 'w_cache'):
            for n in ('w_mom', 'w_cache'): setattr(layer, n, np.zeros_like(layer.weights))
            for n in ('b_mom', 'b_cache'): setattr(layer, n, np.zeros_like(layer.biases))
        t = self.t + 1
        layer.w_mom = self.b1 * layer.w_mom + (1 - self.b1) * layer.dweights
        layer.b_mom = self.b1 * layer.b_mom + (1 - self.b1) * layer.dbiases
        layer.w_cache = self.b2 * layer.w_cache + (1 - self.b2) * layer.dweights ** 2
        layer.b_cache = self.b2 * layer.b_cache + (1 - self.b2) * layer.dbiases ** 2
        w_m = layer.w_mom / (1 - self.b1 ** t);   b_m = layer.b_mom / (1 - self.b1 ** t)
        w_c = layer.w_cache / (1 - self.b2 ** t); b_c = layer.b_cache / (1 - self.b2 ** t)
        layer.weights += -self.lr * w_m / (np.sqrt(w_c) + self.eps)
        layer.biases += -self.lr * b_m / (np.sqrt(b_c) + self.eps)


def train(optimizer, epochs=10001, neurons=64, seed=0, X=None, y=None, Xt=None, yt=None,
          dropout=0.0, l2=0.0, log_every=100, verbose=False):
    np.random.seed(seed)
    if X is None:
        X, y = spiral_data(100, 3, seed=seed)
    dense1 = Layer_Dense(2, neurons, l2_w=l2, l2_b=l2)
    relu = Activation_ReLU()
    drop = Layer_Dropout(dropout) if dropout else None
    dense2 = Layer_Dense(neurons, 3)
    loss_act = Softmax_CE()
    hist = []
    for epoch in range(epochs):
        dense1.forward(X); relu.forward(dense1.output)
        h = relu.output
        if drop: drop.forward(h); h = drop.output
        dense2.forward(h)
        data_loss = loss_act.forward(dense2.output, y)
        reg = Loss_CategoricalCrossentropy.regularization_loss(dense1)
        acc = np.mean(np.argmax(loss_act.output, axis=1) == y)
        if epoch % log_every == 0:
            rec = dict(epoch=epoch, loss=data_loss + reg, acc=acc, lr=optimizer.lr)
            if Xt is not None:
                dense1.forward(Xt); relu.forward(dense1.output); dense2.forward(relu.output)
                tl = loss_act.forward(dense2.output, yt)
                rec['test_loss'] = tl
                rec['test_acc'] = np.mean(np.argmax(loss_act.output, axis=1) == yt)
                dense1.forward(X); relu.forward(dense1.output); h = relu.output
                if drop: drop.forward(h); h = drop.output
                dense2.forward(h); loss_act.forward(dense2.output, y)
            hist.append(rec)
            if verbose and epoch % (log_every * 10) == 0:
                print(rec)
        loss_act.backward(loss_act.output, y)
        dense2.backward(loss_act.dinputs)
        g = dense2.dinputs
        if drop: drop.backward(g); g = drop.dinputs
        relu.backward(g)
        dense1.backward(relu.dinputs)
        optimizer.pre_update(); optimizer.update(dense1); optimizer.update(dense2); optimizer.post_update()
    return hist, (dense1, relu, dense2, loss_act)


if __name__ == '__main__':
    # gradient check of combined softmax-CE vs separate path
    np.random.seed(1)
    z = np.random.randn(4, 3); yt = np.array([0, 2, 1, 1])
    sce = Softmax_CE(); sce.forward(z, yt); sce.backward(sce.output, yt)
    sm = Activation_Softmax(); sm.forward(z)
    ce = Loss_CategoricalCrossentropy(); ce.backward(sm.output, yt)
    # jacobian path
    d = np.empty_like(z)
    for i, (o, dv) in enumerate(zip(sm.output, ce.dinputs)):
        o = o.reshape(-1, 1); J = np.diagflat(o) - o @ o.T; d[i] = J @ dv
    print('combined == chained:', np.allclose(d, sce.dinputs))
    # numerical gradient check for a dense layer
    eps = 1e-6
    L = lambda zz: sce.forward(zz, yt)
    num = np.zeros_like(z)
    for idx in np.ndindex(z.shape):
        zp = z.copy(); zp[idx] += eps; zm = z.copy(); zm[idx] -= eps
        num[idx] = (L(zp) - L(zm)) / (2 * eps)
    print('numeric grad ok:', np.allclose(num, sce.dinputs, atol=1e-6))
    for name, opt in [('SGD', Optimizer_SGD(1.0, decay=1e-3, momentum=0.9)),
                      ('Adagrad', Optimizer_Adagrad(1.0, decay=1e-4)),
                      ('RMSprop', Optimizer_RMSprop(0.02, decay=1e-5, rho=0.999)),
                      ('Adam', Optimizer_Adam(0.05, decay=5e-7))]:
        h, _ = train(opt, epochs=10001)
        print(name, 'final loss %.3f acc %.3f' % (h[-1]['loss'], h[-1]['acc']))
