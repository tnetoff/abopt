import numpy as np
import tensorflow as tf
import abc

# TODO
# - [x] Handle TF datatypes
# - [ ] Handle bounds?
# - [ ] Implement parameters on log10 scale

# Kernel Base Class
#--------------------------------------------------------
class Kernel():
    __metaclass__ = abc.ABCMeta
    def __init__(self):
        pass

    def __mul__(self, b):
        if not isinstance(b, Kernel):
            return Product(self, Constant(b))
        return Product(self, b)

    @abc.abstractmethod
    def __call__(self, X, Y=None):
        '''Evaluate the kernel'''


# Kernel Operators
#--------------------------------------------------------
class KernelOperator(Kernel):
    '''
    Base class for kernel operations
    '''
    def __init__(self, k1, k2):
        self.k1 = k1
        self.k2 = k2

    @property
    def hyperparameters(self):
        '''
        Return a list of hyperparameters
        '''
        r = []
        for k in self.k1, self.k2:
            for hyperparameter in k.hyperparameters:
                r.append(hyperparameter)
        return r

class Product(KernelOperator):
    '''
    Product kernel

    Parameters
    ----------
    k1, k2 : Kernel objects
    '''
    def __call__(self, X, Y=None):
        return self.k1(X, Y) * self.k2(X, Y)
    

# Kernels
#--------------------------------------------------------
class RBF(Kernel):
    def __init__(self, length_scale=[1.0], length_scale_bounds=(1e-5, 1e5), dtype=tf.float32, trainable=True):
        self.dtype = dtype
        length_scale = np.array(length_scale).reshape(-1)
        self.log_length_scale = tf.Variable(np.log(length_scale), dtype=self.dtype)
        self.length_scale_bounds = length_scale_bounds

        self.hyperparameters = []
        if trainable:
            self.hyperparameters.append(self.log_length_scale)
            
    def __call__(self, X, Y=None):
        ls = tf.exp(self.log_length_scale)
        Xs = tf.reduce_sum(tf.square(X/ls),1)
            
        if Y is None:
            Y = X
            Ys = Xs
        else:
            Ys = tf.reduce_sum(tf.square(Y/ls),1)
    
        square = tf.reshape(Xs, [-1, 1]) + tf.reshape(Ys, [1, -1]) - \
                 2 * tf.matmul(X/ls, Y/ls, transpose_b=True)
        return tf.exp(-square / 2)
    
class Constant(Kernel):
    def __init__(self, const=1.0, const_bounds=(1e-5,1e5), dtype=tf.float32, trainable=True):
        self.dtype = dtype
        self.log_const = tf.Variable(np.log(const), dtype=self.dtype)
        self.const_bounds = const_bounds

        self.hyperparameters = []
        if trainable:
            self.hyperparameters.append(self.log_const)
        
    def __call__(self, X, Y=None):
        if Y is None:
            Y = X
        K = tf.fill((tf.shape(X)[0],tf.shape(Y)[0]), tf.exp(self.log_const))
        return K


# Helper Functions
#--------------------------------------------------------
def tf_atleast_2d(X):
    '''
    Ensures the tensor is at least 2d.

    If it is 1D, it is cast into shape [Nx1]. 
    '''
    if len(tensor.shape) < 2:
        return tf.reshape(tensor, (-1,1))
    else: return tensor


# Testing
#--------------------------------------------------------
def test():
    x = np.array([[0,0],
                  [1,0],
                  [0,1],
                  [1,1]])

    y = np.array([[0,2],
                  [1,2],
                  [1,2]])

    X = tf.placeholder(tf.float32, x.shape)
    Y = tf.placeholder(tf.float32, y.shape)

    rbf = RBF(length_scale=[1,2])
    sess = tf.Session()
    sess.run(tf.global_variables_initializer())

    print(sess.run(rbf(X,X), feed_dict={X:x}))
    print(sess.run(rbf(X,Y), feed_dict={X:x, Y:y}))
    
if __name__ == '__main__':
    test()
