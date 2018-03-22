import numpy as np
import tensorflow as tf

from ABOpt import data_structs, kernels

class ABOptimizer:
    def __init__(self, bounds, N_choice=2):
        self.bounds = bounds
        self.N_choice = N_choice
        
        self.data = data_structs.ABData()

        self.alpha = (np.arange(N_choice-1) - (N_choice-2)/2) * 2
        self.alpha = np.insert(self.alpha,0,-np.inf)
        self.alpha = np.append(self.alpha,np.inf)

        self.tf_dtype = tf.float64

        self.kernel = kernels.RBF

        self.sigma = 1

        self.sess = tf.Session()
        
    def observe(self,a,b,r):
        self.data[a,b] = r

    def fit(self):
        '''
        Maximize posterior probability
        '''
        # Create placeholders
        #--------------------
        self.X = tf.placeholder(self.tf_dtype, [self.data.N, self.data.D])
        
        # Create variables
        #-----------------
        self.f = tf.Variable(tf.zeros(self.data.N, dtype=self.tf_dtype))
        
        # Define graph
        #-------------
        # Kernel matrix
        self.K = self.kernel(self.X)
        self.Kinv = tf.matrix_inverse(self.K)

        # Log Prior
        #self.log_prior = tf.log(tf.exp(-1./2 * tf.matmul(tf.matmul(self.f,self.Kinv,transpose_a=True),self.f)))
        self.log_prior = tf.log(tf.exp(-1./2 * tf.reduce_sum(tf.multiply(tf.reduce_sum(tf.multiply(self.f,self.Kinv), axis=0), self.f))))
        self.log_liklihood = 0

        # Log Liklihood
        mu, sigma = tf.constant(0.0, dtype=self.tf_dtype), tf.constant(1.0, dtype=self.tf_dtype)
        norm = tf.distributions.Normal(loc=mu, scale=sigma)
        for i in range(self.data.M):
            a, b = self.data.pairs[i]
            r = self.data.ranks[i]

            df_i = self.f[b] - self.f[a]

            self.log_liklihood += tf.log(norm.cdf((self.alpha[r+1] - df_i) / (np.sqrt(2) * self.sigma)) - \
                                    norm.cdf((self.alpha[r]  -  df_i) / (np.sqrt(2) * self.sigma)))

        # Log Posterior
        self.log_posterior = self.log_liklihood + self.log_prior

        # Gradient descent optimizer
        #---------------------------
        # Run graph
        # For now, using simple GD optimizer. Look into more complex optimizers (2nd order?) or define your own
        optimizer = tf.train.GradientDescentOptimizer(0.01)
        train = optimizer.minimize(-1 * self.log_posterior)
        
        self.sess.run(tf.global_variables_initializer())        
        for i in range(1000):
            _, loss = self.sess.run((train, self.log_posterior), feed_dict={self.X:self.data.X})

        self.fMAP = self.sess.run(self.f)

    def predict(self,N=100):
        x_pred = tf.linspace(self.bounds[0], self.bounds[1], N)
        x_pred = tf.reshape(x_pred,(-1,1))
        k_Xx = self.kernel(self.X, x_pred) # Big X - observations
        k_xx = self.kernel(x_pred, x_pred) # Little x - query points

        C = tf.hessians(-1 * self.log_prior, self.f)
        Cinv = C[0] #tf.matrix_inverse(C)[0]
        Sinv = Cinv #tf.matrix_inverse(self.K + Cinv)

        mu = tf.matmul(k_Xx, tf.reduce_sum(tf.multiply(self.Kinv, self.f),axis=1,keepdims=True), transpose_a=True)

        Sigma = k_xx - tf.matmul(k_Xx, tf.matmul(Sinv, k_Xx), transpose_a=True)
        #Sigma = k_xx - tf.reduce_sum(tf.matmul(k_Xx, tf.matmul(self.Kinv, k_Xx), transpose_a=True), axis=1)
        
        self.pred_x = self.sess.run(x_pred)
        self.pred_mu, self.pred_Sigma = self.sess.run((mu, Sigma), feed_dict={self.X:self.data.X})
        
    def plot(self):
        import matplotlib as mpl
        mpl.use('TkAgg')
        import matplotlib.pyplot as plt

        plt.scatter(self.data.X, self.fMAP)
        plt.plot(self.pred_x, self.pred_mu)
        plt.fill_between(self.pred_x.reshape(-1),
                         self.pred_mu.reshape(-1) + np.diag(self.pred_Sigma),
                         self.pred_mu.reshape(-1) - np.diag(self.pred_Sigma),
                         alpha=0.2)
        plt.show()
        
def test():

    bounds = np.array([0.,4.],dtype=np.float64)
    ABOpt = ABOptimizer(bounds)

    a = [0,1,2,3,2]
    b = [1,2,3,4,2.5]
    r = [1,1,0,0,0]

    for i in range(len(a)):
        ABOpt.observe(a[i],b[i],r[i])

    ABOpt.fit()
    ABOpt.predict()
    ABOpt.plot()
    
if __name__ == '__main__':
    test()
