import numpy as np
import tensorflow as tf

from ABOpt import data_structs, kernels

class ABOptimizer:
    '''
    AB Optimizer
    
    Parameters
    ----------
    bounds : sequence
        (min, max) pairs for each dimension.
    '''
    
    def __init__(self, bounds):
        self.tf_dtype = tf.float64
        self.bounds = np.array(bounds).reshape(-1,2)   # Bounds is assumed to be dx2
        self.D = self.bounds.shape[0]
        
        self.data = data_structs.ABData()        

        self.kernel = kernels.RBF(dtype=self.tf_dtype) * kernels.Constant(1,dtype=self.tf_dtype)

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

        ##############################################################################
        # IT may be possible to completely define the graph outside of `fit` using
        # [None,] shaped placeholder/variables (like I did with the predictive dist)
        #
        # The difficult lay in defining the liklihood
        # Maybe put all tf variables/placeholders into a dict so we don't clutter self
        ##############################################################################
        
        # Create placeholders
        #--------------------
        self.X = tf.placeholder(self.tf_dtype, [self.data.N, self.D], name='self.X')
        
        # Create variables
        #-----------------
        f = tf.Variable(tf.zeros([self.data.N,1], dtype=self.tf_dtype))
        
        # Define graph
        #-------------
        # Kernel matrix
        K = self.kernel(self.X)
        Kinv = tf.matrix_inverse(K)

        # Log Prior
        log_prior = tf.log(tf.exp(-1./2 * tf.matmul(f, tf.matmul(Kinv, f), transpose_a=True)))
        
        # Log Liklihood
        log_liklihood = 0
        for i in range(self.data.M):
            a, b = self.data.pairs[i]
            r    = self.data.ranks[i]

            if r == 1: df_i = f[b] - f[a]
            else:      df_i = f[a] - f[b]

            log_liklihood += tf.log(self._CDF(df_i/(np.sqrt(2)*self.sigma)))

        # Log Posterior
        self.log_posterior = log_prior + log_liklihood

        # Create predictive placeholders
        #-------------------------------
        self.X_pred = tf.placeholder(self.tf_dtype, shape = [None, self.D], name='X_pred')
        k_Xx = self.kernel(self.X, self.X_pred) # Big X - observations
        k_xx = self.kernel(self.X_pred, self.X_pred) # Little x - query points
        self.mu_pred = tf.reshape(tf.matmul(k_Xx, tf.matmul(Kinv, f), transpose_a=True), [-1])

        H = tf.hessians(-1 * self.log_posterior, f)
        H = tf.reshape(H, [f.shape[0],f.shape[0]])
        S = tf.matmul(Kinv, tf.matrix_solve_ls(H, Kinv)) - Kinv
        self.sigma_pred = k_xx + tf.matmul(k_Xx, tf.matmul(S, k_Xx), transpose_a=True)
        
        # Gradient descent optimizer
        #---------------------------
        # Run graph
        # For now, using simple GD optimizer. Look into more complex optimizers (2nd order?) or define your own
        #optimizer = tf.train.GradientDescentOptimizer(0.0001)
        #optimizer = tf.train.AdadeltaOptimizer(0.01)
        optimizer = tf.train.AdamOptimizer(0.001)
        train = optimizer.minimize(-1 * self.log_posterior, var_list = [f])
        
        self.sess.run(tf.global_variables_initializer())
        counter = 0
        converged = False
        prev_loss = np.inf
        
        '''
        while not converged and counter < maxiter:
            _, loss = self.sess.run((train, self.log_posterior), feed_dict={self.X:self.data.X})
            counter += 1
            if abs((prev_loss - loss)/loss) < tol:
                converged = True
            prev_loss = loss
        '''

        # Newton-Raphson Recursion
        Hinv = tf.matrix_inverse(H)
        grad = tf.gradients(-1 * self.log_posterior, f)
        new_f = f.assign(f - tf.matmul(Hinv, tf.reshape(grad, (-1,1))))

        self.sess.run(tf.global_variables_initializer())

        while not converged and counter < maxiter:
            _, loss = self.sess.run([new_f, -1*self.log_posterior], feed_dict={self.X:self.data.X})
            #print(loss)
            counter += 1
            if abs((prev_loss - loss)/loss) < tol:
                converged = True
            prev_loss = loss
        print(counter)
        self.fMAP = self.sess.run(f)
        
        
    def predict(self, X, return_std=False, return_cov=False):
        '''
        Compute the predicted mean and covariance at X
        
        Parameters
        ----------
        X : array-like
            NxD array of query points
        return_std : bool, default: False
            If True, the standard-deviation of the predictive distribution
            at `X` is returned along with the mean
        return_cov : bool, default: False
            If True, the covariance of the joint predictive distribution
            at `X` is returned along with the mean

        Returns
        -------
        mean : (N,) array 
            Mean of the predictive distribution at `X`
        std : (N,) array
            Standard deviation of the predictive distribution at `X`. Only
            returned when `return_std` is true.
        cov : (N,N) array
            Covariance of the joint predictive distribution at `X`. Only
            returned when `return_std` is true.
        '''

        #################################################################
        # Need to figure out how to only compute the diag for return_std
        #################################################################
        
        X.shape = (-1, self.D) # ensure 2D

        if not (return_std or return_cov):
            mu = self.sess.run(self.mu_pred, feed_dict={self.X : self.data.X,
                                                       self.X_pred : X})
            return mu
        else:
            mu, Sigma = self.sess.run((self.mu_pred, self.sigma_pred), feed_dict={self.X : self.data.X,
                                                                             self.X_pred : X})
            ret = (mu,)
            if return_std:
                ret += (np.diag(Sigma),)
            if return_cov:
                ret += (Sigma,)
            return ret
                
    def plot(self, N=100):
        import matplotlib as mpl
        mpl.use('TkAgg')
        import matplotlib.pyplot as plt

        X = np.linspace(self.bounds[0,0], self.bounds[0,1], N)
        mu, sigma = self.predict(X, return_std=True)

        X.shape = (-1)
        fig,ax = plt.subplots(2,1,sharex=True)
        ax[0].scatter(self.data.X, self.fMAP)
        ax[0].plot(X, mu)
        ax[0].fill_between(X,
                           mu + sigma,
                           mu - sigma,
                           alpha=0.2, color='C0')
        ax[1].plot(X, sigma)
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
    ABOpt.plot()
    
if __name__ == '__main__':
    test()
