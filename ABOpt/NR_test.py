import numpy as np
import tensorflow as tf
from newton_raphson import NewtonRaphsonOptimizer            

def main():
    graph = tf.Graph()
    with graph.as_default():
        tf.set_random_seed(1)
        
        f0 = tf.Variable(tf.random_normal([], dtype=tf.float64))
        f1 = tf.Variable(tf.random_normal([2], dtype=tf.float64))
        f2 = tf.Variable(tf.random_normal([2,1], dtype=tf.float64))
        f3 = tf.Variable(tf.random_normal([1,2], dtype=tf.float64))
        f4 = tf.Variable(tf.random_normal([2,2,4], dtype=tf.float64))

        var_list = [f0, f1, f2, f3, f4]
        
        squares = [tf.reduce_sum(tf.square(f)) for f in var_list]
        loss = 0
        for s in squares:
            loss += s
        
        opt = NewtonRaphsonOptimizer()
        opt_op = opt.minimize(loss, var_list=var_list)

        sess = tf.Session()
        sess.run(tf.global_variables_initializer())
        for i in range(2):
            var = sess.run(var_list)
            for v in var:
                print(v)
            _, l = sess.run([opt_op, loss])
            print(l)
        
if __name__ == '__main__':
    main()
