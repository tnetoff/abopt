import numpy as np
import tensorflow as tf

from ABOpt import data_structs, kernels

class ABOptimizer:
    def __init__(self, bounds):
        self.tf_dtype = tf.float64
        self.bounds = bounds
        
        self.data = data_structs.ABData()        

        self.kernel = kernels.RBF(dtype=self.tf_dtype) * class_kernels.Constant(1,dtype=self.tf_dtype)

        self.sigma = 1

        self.sess = tf.Session()
        
    def observe(self,a,b,r):
        '''
        Observe a new pair.

        Parameters
        ----------
        a, b  : array_like
            Observed instances
        r : int : {0, 1}
            Preference, 0 if a>b, 1 if b>a
        '''
        self.data[a,b] = r

    def fit(self, tol=1e-7, maxiter=1e10):
        '''
        Fit the model by MAP estimation

        Parameters
        ----------
        tol : float, optional
            Relative error in MAP estimation for termination
        maxiter : int, optional
            Maximum number of iterations to perform. 
        '''
                    
        # Create placeholders
        #--------------------
        self.X = tf.placeholder(self.tf_dtype, [self.data.N, self.data.D])
        
        # Create variables
        #-----------------
        self.f = tf.Variable(tf.zeros([self.data.N,1], dtype=self.tf_dtype))
        
        # Define graph
        #-------------
        # Kernel matrix
        self.K = self.kernel(self.X)
        self.Kinv = tf.matrix_inverse(self.K)

        # Log Prior
        self.log_prior = tf.log(tf.exp(-1./2 * tf.matmul(self.f, tf.matmul(self.Kinv, self.f), transpose_a=True)))
        
        # Log Liklihood
        self.log_liklihood = 0
        #mu, sigma = tf.constant(0.0, dtype=self.tf_dtype), tf.constant(1.0, dtype=self.tf_dtype)
        #norm = tf.distributions.Normal(loc=mu, scale=sigma)
        for i in range(self.data.M):
            a, b = self.data.pairs[i]
            r    = self.data.ranks[i]

            if r == 1: df_i = self.f[b] - self.f[a]
            else:      df_i = self.f[a] - self.f[b]

            #self.log_liklihood += tf.log(norm.cdf( df_i/(np.sqrt(2)*self.sigma) ))
            self.log_liklihood += tf.log(self._CDF(df_i/(np.sqrt(2)*self.sigma)))

        # Log Posterior
        self.log_posterior = self.log_prior + self.log_liklihood

        # Gradient descent optimizer
        #---------------------------
        # Run graph
        # For now, using simple GD optimizer. Look into more complex optimizers (2nd order?) or define your own
        #optimizer = tf.train.GradientDescentOptimizer(0.0001)
        #optimizer = tf.train.AdadeltaOptimizer(0.01)
        optimizer = tf.train.AdamOptimizer(0.001)
        train = optimizer.minimize(-1 * self.log_posterior, var_list = [self.f])
        
        self.sess.run(tf.global_variables_initializer())
        counter = 0
        converged = False
        prev_loss = np.inf
        while not converged and counter < maxiter:
            _, loss = self.sess.run((train, self.log_posterior), feed_dict={self.X:self.data.X})
            counter += 1
            if abs((prev_loss - loss)/loss) < tol:
                converged = True
            prev_loss = loss
                
        self.fMAP = self.sess.run(self.f)

    def predict(self,N=100):
        '''
        Compute the predicted mean and covariance
        '''
        x_pred = tf.linspace(self.bounds[0], self.bounds[1], N)
        x_pred = tf.reshape(x_pred,(-1,1))
        k_Xx = self.kernel(self.X, x_pred) # Big X - observations
        k_xx = self.kernel(x_pred, x_pred) # Little x - query points
        mu = tf.matmul(k_Xx, tf.matmul(self.Kinv, self.f), transpose_a=True)
        
        # This doesn't seem to work well
        #C = tf.hessians(-1 * self.log_liklihood, self.f)
        #Cinv = tf.matrix_inverse(C)[0]
        #Sinv = tf.matrix_inverse(self.K + Cinv
        #Sigma = k_xx - tf.matmul(k_Xx, tf.matmul(Sinv, k_Xx), transpose_a=True)

        # Andy's method works better, but I don't understand the math completely.
        H = tf.hessians(-1 * self.log_posterior, self.f)
        H = tf.reshape(H, [self.f.shape[0],self.f.shape[0]])
        S = tf.matmul(self.Kinv, tf.matrix_solve_ls(H, self.Kinv)) - self.Kinv
        Sigma = k_xx + tf.matmul(k_Xx, tf.matmul(S, k_Xx), transpose_a=True)
        
        self.pred_x = self.sess.run(x_pred)
        self.pred_mu, self.pred_Sigma = self.sess.run((mu, Sigma), feed_dict={self.X:self.data.X})
        
    def plot(self):
        import matplotlib as mpl
        mpl.use('TkAgg')
        import matplotlib.pyplot as plt

        fig,ax = plt.subplots(2,1,sharex=True)
        ax[0].scatter(self.data.X, self.fMAP)
        ax[0].plot(self.pred_x, self.pred_mu)
        ax[0].fill_between(self.pred_x.reshape(-1),
                         self.pred_mu.reshape(-1) + np.diag(self.pred_Sigma),
                         self.pred_mu.reshape(-1) - np.diag(self.pred_Sigma),
                         alpha=0.2, color='C0')
        ax[1].plot(self.pred_x, np.diag(self.pred_Sigma))
        plt.show()


    # Helper Functions
    #------------------------------------------------------
    def _CDF(self,x):
        return (1 + tf.erf(x/np.sqrt(2)))/2

def test():
    bounds = np.array([0.,4.],dtype=np.float64)
    ABOpt = ABOptimizer(bounds)

    a = [0,1,2,3]
    b = [1,2,3,4]
    r = [1,1,0,0]

    for i in range(len(a)):
        ABOpt.observe(a[i],b[i],r[i])

    ABOpt.fit()
    ABOpt.predict()
    ABOpt.plot()
    
if __name__ == '__main__':
    test()
