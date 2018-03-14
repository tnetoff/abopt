import numpy as np
import tensorflow as tf

from ABOpt import data_structs, kernels

class ABOptimizer:
    def __init__(self):
        self.data = data_structs.ABData()

    def observe(self,a,b,r):
        self.data[a,b] = r

    def fit(self):
        '''
        Maximize posterior probability
        '''
        # Create placeholders
        #--------------------
        X = tf.placeholder(tf.float64, [self.data.N, self.data.D])
        
        # Create variables
        #-----------------
        f = tf.Variable(tf.random_normal([self.data.N,1], dtype=tf.float64))

        # Define graph
        #-------------
        K = kernels.RBF(X)
        Kinv = tf.matrix_inverse(K)
        log_prior = tf.log(tf.exp(-1./2 * tf.matmul(tf.matmul(f,Kinv,transpose_a=True),f)))
        
        # Run graph
        sess = tf.Session()
        sess.run(tf.global_variables_initializer())
        #print(sess.run(K, feed_dict={X:self.data.X}))
        #print(sess.run(log_prior, feed_dict={X:self.data.X}))
        #print(sess.run(f))

        optimizer = tf.train.GradientDescentOptimizer(0.01)
        train = optimizer.minimize(-1 * log_prior)
        print(sess.run(f))
        for i in range(1000):
            a,b = sess.run((train, log_prior), feed_dict={X:self.data.X})
            print(b)
        print(sess.run(f))
            
        
def test():

    ABOpt = ABOptimizer()

    a = [0,1,2]
    b = [1,2,3]
    r = [1,1,0]

    for i in range(len(a)):
        ABOpt.observe(a[i],b[i],r[i])

    ABOpt.fit()
        
if __name__ == '__main__':
    test()
