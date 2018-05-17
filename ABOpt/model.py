import numpy as np
import tensorflow as tf
from datetime import datetime

from ABOpt import data_structs, kernels
from ABOpt.newton_raphson import NewtonRaphsonOptimizer

#import os; os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'            # Filter out TF log warnings
#import warnings; warnings.simplefilter("ignore", UserWarning)  # Filter out TF UserWarning

class ABOptimizer:
    '''
    AB Optimizer
    
    Parameters
    ----------
    bounds : array_like
        Nx2 list of min/max pairs for each dimension.
    length_scale : float or array_like
        Length scale. If vector, must be length D, where D is the dimension.
    reg_K : boolean
        If true, adds a small (0.001) regularization constant to K to insure
        invertability at large length scales
    fit_hyperparameters : boolean
        If true, attemps to fit hyperparameters by maximizing the likelihood
        of the evidence.
    '''
    
    def __init__(self, bounds, length_scale=None, reg_K=True, fit_hyperparameters=True):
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
            self.kernel = kernels.RBF(length_scale=length_scale, dtype=self.tf_dtype, trainable=fit_hyperparameters)
            self._build_graph()

    def _build_graph(self):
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

        # Define fMAP graph
        #------------------
        K = self.kernel(self.tf['X'])
        if self.reg_K: K += tf.diag(tf.ones_like(K[:,0]) * 0.001)

        log_prior = -0.5 * tf.matmul(self.tf['f'], tf.matrix_solve_ls(K, self.tf['f']), transpose_a=True)
        
        df = tf.gather(self.tf['f'], self.tf['a']) - tf.gather(self.tf['f'], self.tf['b'])
        log_liklihood = tf.reduce_sum(tf.log(self._CDF(df)))

        log_posterior = log_prior + log_liklihood
        self.tf['loss'] = -1 * log_posterior
        
        self.tf['H']     = tf.squeeze(tf.hessians(self.tf['loss'], self.tf['f']))

        # fMAP optimizer
        self.tf['f_opt'] = NewtonRaphsonOptimizer().minimize(self.tf['loss'], var_list=[self.tf['f']])
        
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

        if len(self.kernel.hyperparameters) > 0:
            # HYPERPARAMETER OPTIMIZATION GRAPH
            # Basically, repeat graph with placeholder f_MAP and H_MAP
            #-----------------------------------------------------------------------------
            # Define graph            
            log_prior_MAP = -0.5 * (tf.matmul(self.tf['f_MAP'], tf.matrix_solve_ls(K, self.tf['f_MAP']), transpose_a=True))
            df_MAP = tf.gather(self.tf['f_MAP'], self.tf['a']) - tf.gather(self.tf['f_MAP'], self.tf['b'])
            log_liklihood_MAP = tf.reduce_sum(tf.log(self._CDF(df_MAP)))
            
            I = tf.eye(tf.shape(K)[0], dtype=self.tf_dtype)            
            S_f_MAP = -(log_liklihood_MAP + log_prior_MAP)
            Lambda_f_MAP = tf.squeeze(tf.hessians(-log_liklihood_MAP, self.tf['f_MAP']))

            # Compute the logdet of (I + K*Lambda)
            #   tf.linalg.logdet only supports hermitian positive def matricies, so cannot use
            #   tf.linalg.qr doesn't support gradients of None shapes
            M = I + tf.matmul(K, Lambda_f_MAP)
            
            # QR workaround (Ask Andy why this works if you forget)
            #_, R = tf.linalg.qr(M)
            #logdet = tf.trace(tf.log(R))
            
            # SVD workaround
            s = tf.linalg.svd(M, compute_uv=False)
            logdet = tf.reduce_sum(tf.log(s))
            
            log_evidence = -S_f_MAP - 0.5*logdet #tf.linalg.logdet(I + tf.matmul(K, Lambda_f_MAP))
            
            self.tf['theta_loss'] = -1 * log_evidence

            # Define optimizer
            #theta_opt = NewtonRaphsonOptimizer(1)
            theta_opt = tf.train.AdamOptimizer(0.1)
            self.tf['theta_opt'] = theta_opt.minimize(self.tf['theta_loss'],
                                                      var_list=self.kernel.hyperparameters)

        # Define global variable initializers
        self.tf['init'] = tf.global_variables_initializer()

    def _minimize(self, sess, fetches, feed_dict, args=[], maxiter=1e2, tol=1e-7, verbose=False):
        '''
        Minimize fetches. The first element returned must be the loss.
        '''
        t0 = datetime.now()
        converged, counter, prev_loss = False, 0, np.inf
        while not converged and counter < maxiter:
            loss = sess.run(fetches, feed_dict)[0]
            counter += 1
            if (loss == 0) or abs((prev_loss - loss)/loss) < tol:
                converged = True
            prev_loss = loss
            if verbose:
                print('Iter : {} loss : {}'.format(counter, loss[0,0]))
        dt = (datetime.now() - t0).total_seconds()
        return counter, dt
                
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

    def fit(self, tol=1e-7, maxiter=5e2, verbose=True):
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
            # Init
            sess.run(self.tf['init'], feed_dict=feed_dict)

            # Compute fMAP
            if verbose: print('fitting fMAP...', end=' ', flush=True)
            iters, dt = self._minimize(sess, [self.tf['loss'], self.tf['f_opt']], feed_dict)
            if verbose: print('done. {} iterations ({:.3f}s)'.format(iters, dt))
            
            # Optimize hyperparameters
            if len(self.kernel.hyperparameters) > 0:

                if verbose: print('fitting hyperparams...', end=' ', flush=True)
                t0 = datetime.now()
                converged, counter, prev_loss = False, 0, np.inf    
                while not converged and counter < maxiter:
                    # Add fMAP to feed_dict
                    feed_dict[self.tf['f_MAP']] = sess.run(self.tf['f'], feed_dict=feed_dict)

                    # Take a single theta step
                    _, loss = sess.run([self.tf['theta_opt'], self.tf['theta_loss']],
                                       feed_dict=feed_dict)                                            

                    # Re-compute fMAP
                    self._minimize(sess, [self.tf['loss'], self.tf['f_opt']], feed_dict)

                    # Increment counter, check for convergance
                    counter += 1
                    if (loss == 0) or abs((prev_loss - loss)/loss) < tol:
                        converged = True
                    prev_loss = loss

                #import ipdb; ipdb.set_trace()
                if verbose:
                    print('done. {} iterations ({:.3f}s)'.format(counter, (datetime.now()-t0).total_seconds()))

                    l = tf.exp(self.kernel.hyperparameters[0]).eval()
                    print('  length scale: ['+' '.join(['{:.2e}'.format(x) for x in l])+']')
                    
            # Save f_MAP, H_MAP, and theta_MAP
            self.f_MAP, self.H_MAP, self.theta_MAP = sess.run([self.tf['f'],
                                                               self.tf['H'],
                                                               self.kernel.hyperparameters], feed_dict=feed_dict)
                    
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
            sess.run(self.tf['init'], feed_dict=feed_dict)
            
            # Re-load hyperparameters
            for theta, theta_MAP in zip(self.kernel.hyperparameters, self.theta_MAP):
                theta.load(theta_MAP,sess)

            # Predict and store prediction
            mu, Sigma = sess.run((self.tf['mu_pred'], self.tf['sigma_pred']), feed_dict=feed_dict)
            self.mu_pred = mu
            self.Sigma_pred = Sigma
            
            if not (return_std or return_cov):
                return mu
            else:
                ret = (mu,)
                if return_std:
                    ret += (np.diag(Sigma),)
                if return_cov:
                    ret += (Sigma,)
                return ret

    def plot(self, N=100, block=True, ret_max=False):
        import matplotlib as mpl
#         mpl.use('TkAgg')
        import matplotlib.pyplot as plt
        
        X_ranges = [np.linspace(self.bounds[i,0], self.bounds[i,1], N) for i in range(self.D)]

        if self.D == 1:
            X = X_ranges[0]
            mu, sigma = self.predict(X, return_std=True)
            
            X.shape = (-1)
            fig,ax = plt.subplots(2,1,sharex=True)
            ax[0].scatter(self.data.X, self.f_MAP)
            ax[0].plot(X, mu)
            ax[0].fill_between(X,
                               mu + sigma,
                               mu - sigma,
                               alpha=0.2, color='C0')
            ax[1].plot(X, mu + sigma)
            plt.tight_layout()
            
        if self.D == 2:
            XX, YY = np.meshgrid(*X_ranges)
            X = np.hstack((XX.reshape(-1,1), YY.reshape(-1,1)))
            
            mu, sigma = self.predict(X, return_std=True)

            mu = mu.reshape(N,N)
            sigma = sigma.reshape(N,N)
            
            fig,ax = plt.subplots(2,1, figsize=(4,6))
            im0 = ax[0].pcolormesh(XX, YY, mu)
            plt.colorbar(im0, ax=ax[0])
                        
            im1 = ax[1].pcolormesh(XX, YY, sigma)
            plt.colorbar(im1, ax=ax[1])
            plt.tight_layout()

        plt.show(block=block)

        if ret_max:
            return X[np.argmax(mu)]
            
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
        return (1 + tf.erf(x/(np.sqrt(2)*self.sigma)))/2

    
def test(N=50, M=10, D=2):
    def test_func(x, y, sigma=0.5):
        '''
        Returns 1 if y is prefered to x, 0 else
        '''
        if (np.sum(x**2)+np.random.normal(0,sigma)) > (np.sum(y**2)+np.random.normal(0,sigma)):
            return 1 # > is true
        else:
            return 0 # > is false

    np.random.seed(1)
    bounds = np.array([[-2.,2.]] * D)
    
    X = np.random.rand(N,D) * np.diff(bounds).T + bounds[:,0]
    pairs = [list(np.random.choice(N,2,replace=False)) for i in range(M)]
    length_scale = [1] * D
    
    ABOpt = ABOptimizer(bounds, length_scale=length_scale, fit_hyperparameters=True)

    for pair in pairs:
        a, b = X[pair[0]], X[pair[1]]
        r = test_func(a,b)
        ABOpt.observe(a,b,r)

    ABOpt.fit()
    ABOpt.plot()
    ABOpt.log_graph('graph')    
    
if __name__ == '__main__':
    test(D=2, M=50)
