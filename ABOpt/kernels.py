import numpy as np
import tensorflow as tf

def RBF(X,Y=None):
    Xs = tf.reduce_sum(tf.square(X),1)

    if Y is None:
        Y = X
        Ys = Xs
    else:
        Ys = tf.reduce_sum(tf.square(Y),1)
    
    square = tf.reshape(Xs, [-1, 1]) + tf.reshape(Ys, [1, -1]) - \
             2 * tf.matmul(X, Y, transpose_b=True)
    output = tf.exp(-square / 2)
    return output
    
def test():
    x = np.array([0,1,2,3]).reshape(-1,1)
    y = np.array([0,1]).reshape(-1,1)
    
    N,D = x.shape

    X = tf.placeholder(tf.float32, x.shape)
    Y = tf.placeholder(tf.float32, y.shape)
    
    rbf = RBF(X,Y)

    sess = tf.Session()
    print(sess.run(rbf, feed_dict={X:x,
                                   Y:y}))

if __name__ == '__main__':
    test()
