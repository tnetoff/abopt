import numpy as np
import tensorflow as tf

from ABOpt import data_structs, kernels
from ABOpt.newton_raphson import NewtonRaphsonOptimizer

class ABOptimizer:
    '''
    AB Optimizer
    
    Parameters
    ----------
    bounds : sequence
        (min, max) pairs for each dimension.
    length_scale : 
    const :
    reg_K : boolean
        If true, adds a small (0.001) regularization constant to K to insure
        invertability at large length scales
    '''
    
    def __init__(self, bounds, length_scale=None, const=1, reg_K=True):
        self.tf_dtype = tf.float64
        self.data     = data_structs.ABData()        
        self.sigma        = 1
        
        self.bounds = np.array(bounds).reshape(-1,2)   # Bounds is assumed to be dx2
        self.D      = self.bounds.shape[0]
                
        self.reg_K = reg_K

        self.tf = {}             # Tensorflow Variables

        if length_scale is None:
            length_scale = np.ones(self.D)
        self.graph = tf.Graph()
        with self.graph.as_default():
            self.kernel = kernels.RBF(length_scale=length_scale, dtype=self.tf_dtype) * kernels.Constant(1,dtype=self.tf_dtype)
            self._define_graph()
        
    def _define_graph(self):
        '''
        Defines the computational graph. The graph is composed of two subgraphs,
        one for fitting and the other for predicting
        '''
        # FIT GRAPH
        #------------------------------------------------------------------------
        # Create Placeholders
        #--------------------
        self.tf['X'] = tf.placeholder(self.tf_dtype, [None, self.D])
        self.tf['a'] = tf.placeholder(tf.int32, [None])
        self.tf['b'] = tf.placeholder(tf.int32, [None])

        # Create Variables
        #-----------------
        self.tf['f'] = tf.Variable(tf.zeros([tf.shape(self.tf['X'])[0], 1], dtype=self.tf_dtype) , validate_shape=False)

        # Define the graph
        #-----------------
        K = self.kernel(self.tf['X'])
        if self.reg_K:
            K += tf.diag(tf.ones_like(K[:,0]) * 0.001)
            
        log_prior = -1./2 * tf.matmul(self.tf['f'], tf.matrix_solve_ls(K, self.tf['f']), transpose_a=True)

        df = tf.gather(self.tf['f'], self.tf['a']) - tf.gather(self.tf['f'], self.tf['b'])
        log_liklihood = tf.reduce_sum(tf.log(self._CDF(df/(np.sqrt(2) * self.sigma))))

        log_posterior = log_prior + log_liklihood
        self.tf['loss'] = -1 * log_posterior

        # Define Newton-Raphson variables
        #--------------------------------
        self.tf['H'] = tf.squeeze(tf.hessians(self.tf['loss'], self.tf['f']))

        opt = NewtonRaphsonOptimizer()
        self.tf['NROpt'] = opt.minimize(self.tf['loss'], var_list=[self.tf['f']])
        
        # PREDICT GRAPH
        #--------------------------------------------------------------------------
        # Define prediction variables
        #------------------------------------------
        self.tf['X_pred'] = tf.placeholder(self.tf_dtype, [None, self.D])
        self.tf['f_MAP']  = tf.placeholder(self.tf_dtype, [None, 1])
        self.tf['H_MAP']  = tf.placeholder(self.tf_dtype, [None, None])
        
        Kinv = tf.matrix_inverse(K)
        k_Xx = self.kernel(self.tf['X'], self.tf['X_pred'])  # Big X - observations
        k_xx = self.kernel(self.tf['X_pred'])                # Little x - query points
        S = tf.matmul(Kinv, tf.matrix_solve_ls(self.tf['H_MAP'], Kinv)) - Kinv

        self.tf['mu_pred'] = tf.reshape(tf.matmul(k_Xx, tf.matmul(Kinv, self.tf['f_MAP']), transpose_a=True), [-1])
        self.tf['sigma_pred'] = k_xx + tf.matmul(k_Xx, tf.matmul(S, k_Xx), transpose_a=True)

        self.tf['init'] = tf.global_variables_initializer()
        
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
        pairs = np.array(self.data.pairs)
        a, b = [], []
        for i in range(pairs.shape[0]):
            if self.data.ranks[i] == 0:
                a.append(pairs[i,0])
                b.append(pairs[i,1])
            else:
                a.append(pairs[i,1])
                b.append(pairs[i,0])
        
        # Newton-Raphson Recursion
        feed_dict = {self.tf['X'] : self.data.X,
                     self.tf['a'] : a,
                     self.tf['b'] : b}

        with tf.Session(graph=self.graph) as sess:
            sess.run(self.tf['init'], feed_dict=feed_dict)
            converged, counter, prev_loss = False, 0, np.inf
            
            while not converged and counter < maxiter:
                _, loss = sess.run([self.tf['NROpt'], self.tf['loss']], feed_dict=feed_dict)
                counter += 1
                if (loss == 0) or abs((prev_loss - loss)/loss) < tol:
                    converged = True
                prev_loss = loss
                print('Iter : {} loss : {}'.format(counter, loss[0,0]))

            self.f_MAP, self.H_MAP = sess.run([self.tf['f'], self.tf['H']], feed_dict=feed_dict)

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

        # Newton-Raphson Recursion
        feed_dict={self.tf['X']      : self.data.X,
                   self.tf['X_pred'] : X,
                   self.tf['f_MAP']  : self.f_MAP,
                   self.tf['H_MAP']  : self.H_MAP}

        with tf.Session(graph=self.graph) as sess:
            if not (return_std or return_cov):
                sess.run(self.tf['init'], feed_dict=feed_dict)
                mu = sess.run(self.tf['mu_pred'], feed_dict=feed_dict)
                return mu
            else:
                sess.run(self.tf['init'], feed_dict=feed_dict)
                mu, Sigma = sess.run((self.tf['mu_pred'], self.tf['sigma_pred']), feed_dict=feed_dict)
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
        ax[0].scatter(self.data.X, self.f_MAP)
        ax[0].plot(X, mu)
        ax[0].fill_between(X,
                           mu + sigma,
                           mu - sigma,
                           alpha=0.2, color='C0')
        ax[1].plot(X, sigma)
        plt.show()

    def log_graph(self, logdir):
        '''
        Log the TF graph to file.

        Parameters
        ----------
        logdir : str
            Output directory
        '''
        tf.summary.FileWriter(logdir, graph=self.graph)

    # Helper Functions
    #------------------------------------------------------
    def _CDF(self,x):
        return (1 + tf.erf(x/np.sqrt(2)))/2

    
def test():
    bounds = np.array([0.,4.],dtype=np.float64)

    ABOpt = ABOptimizer(bounds, length_scale=1)
    
    a = [0,1,2,3]
    b = [1,2,3,4]
    r = [1,1,0,0]
    
    for i in range(len(a)):
        ABOpt.observe(a[i],b[i],r[i])

    ABOpt.fit()
    
    ABOpt.plot()

    ABOpt.log_graph('graph')    

if __name__ == '__main__':
    test()
