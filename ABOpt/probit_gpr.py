import numpy as np
import sys
import tensorflow as tf
from datetime import datetime

from ABOpt import data_structs, tf_kernels
from ABOpt.tf_newton_raphson import NewtonRaphsonOptimizer

from operator import itemgetter
from sklearn.utils import check_random_state
from sklearn.base import clone
from sklearn.gaussian_process import kernels as sk_kernels
from scipy.stats import norm
from scipy.optimize import fmin_l_bfgs_b


#import os; os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'            # Filter out TF log warnings
#import warnings; warnings.simplefilter("ignore", UserWarning)  # Filter out TF UserWarning

class ProbitGPR:
    def __init__(self, D, kernel=None, length_scale=None, sigma=1, alpha=1e-5, fit_hyperparameters=True, n_restarts_optimizer=25, backend='TensorFlow'):
        '''
        Probit Gaussian Process Regressor
        
        Parameters
        ----------
        D : int
            Dimensionality of the data
        kernel : kernel object
            The kernel specifying the covariance function of the GP. If None, 
            the kernel “RBF(1.0)” is used as default.
            NOT YET WORKING
        length_scale : float or array_like
            Length scale. If vector, must be length D, where D is the dimension.
        sigma : float
            Comparison noise.
        alpha : float
            Value added to the diagonal of the kernel matrix during fitting. Small values
            help to prevent numerical instabilities
        fit_hyperparameters : boolean
            If true, attemps to fit hyperparameters by maximizing the likelihood
            of the evidence.
        n_restarts_optimizer : int
            Number of restarts for optimizer
        backend : str {'TensorFlow, 'Numeric'}
            Backend
        '''
        if backend.lower() == 'tensorflow':
            self.backend = TFBackend(D, kernel, length_scale, sigma, alpha, fit_hyperparameters, n_restarts_optimizer)
        elif backend.lower() == 'numeric':
            self.backend = NumericBackend(D, kernel, length_scale, sigma, alpha, fit_hyperparameters, n_restarts_optimizer)
        else:
            raise ValueError("Unknown backend: %s." % backend)
            
    def fit(self, data, tol=1e-7, maxiter=5e2, verbose=True, fix_hyperparameters=False):
        '''
        Fit the model by MAP estimation

        Parameters
        ----------
        data : ABOpt data structure OR (a, b, r) tuple
            Data structure containing comparison points and ranks OR
            tuple of lists of comparison points (a,b) and ranks (r)
        tol : float, optional
            Relative error in MAP estimation for termination
        maxiter : int, optional
            Maximum number of iterations to perform. 
        fix_hyperparameters : bool, optional
            If True, does not re-fit hyperparameters
        '''
        self.backend.fit(data, tol, maxiter, verbose, fix_hyperparameters)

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
        return self.backend.predict(X, return_std, return_cov)
        
class BackendMixin:
    def __init__(self, D, kernel, length_scale, sigma, alpha, fit_hyperparameters, n_restarts_optimizer):
        self.D                    = D
        self.kernel               = kernel
        self.length_scale         = length_scale
        self.sigma                    = sigma
        self.alpha                    = alpha
        self.fit_hyperparameters  = fit_hyperparameters
        self.n_restarts_optimizer = n_restarts_optimizer
        self.data                 = data_structs.ABData()
        
    def fit(self, data, tol, maxiter, verbose, fix_hyperparameters):
        if isinstance(data, data_structs.ABData):
            self.data = data
        else:
            self.data = data_structs.ABData()
            self.data[data[0], data[1]] = data[2]
        
    def predict(self, X, return_std, return_cov):
        pass
class TFBackend(BackendMixin):
    def __init__(self, D, kernel, length_scale, sigma, alpha, fit_hyperparameters, n_restarts_optimizer):
        # Call super init
        super().__init__(D, kernel, length_scale, sigma, alpha, fit_hyperparameters, n_restarts_optimizer)
        
        self.tf_dtype = tf.float64
    
        self.tf = {}             # Tensorflow Variables

        if self.length_scale is None:
            length_scale = np.ones(self.D)
        self.graph = tf.Graph()
        with self.graph.as_default():
            self.kernel = tf_kernels.RBF(length_scale=length_scale, dtype=self.tf_dtype, trainable=self.fit_hyperparameters)
            self._build_graph()

        # Store numerical values of the hyperparameters for later inspection
        self._hyperparameters = []
        with tf.Session(graph=self.graph) as sess:
            for theta in self.kernel.hyperparameters:
                sess.run(theta.initializer)
                self._hyperparameters.append(theta.eval()) 
                
    def _build_graph(self):
        '''
        Defines the computational graph. The graph is composed of two subgraphs,
        one for fitting and the other for predicting
        '''
        # FIT GRAPH
        #------------------------------------------------------------------------
        # Create Placeholders
        #--------------------
        self.tf['X'] = tf.placeholder(self.tf_dtype, [None, None])
        self.tf['a'] = tf.placeholder(tf.int32, [None])
        self.tf['b'] = tf.placeholder(tf.int32, [None])

        # Create Variables
        #-----------------
        self.tf['f'] = tf.Variable(tf.zeros([tf.shape(self.tf['X'])[0], 1], dtype=self.tf_dtype) , validate_shape=False)

        # Define fMAP graph
        #------------------
        K = self.kernel(self.tf['X'])
        if self.alpha: K += tf.diag(tf.ones_like(K[:,0]) * self.alpha)

        log_prior = -0.5 * tf.matmul(self.tf['f'], tf.matrix_solve_ls(K, self.tf['f']), transpose_a=True)
        
        df = tf.gather(self.tf['f'], self.tf['a']) - tf.gather(self.tf['f'], self.tf['b'])
        log_liklihood = tf.reduce_sum(tf.log(self._CDF(df/(np.sqrt(2) * self.sigma))))

        log_posterior = log_prior + log_liklihood
        self.tf['loss'] = -1 * log_posterior
        
        self.tf['H']     = tf.squeeze(tf.hessians(self.tf['loss'], self.tf['f']))

        # fMAP optimizer
        self.tf['f_opt'] = NewtonRaphsonOptimizer().minimize(self.tf['loss'], var_list=[self.tf['f']])
        
        # PREDICT GRAPH
        #--------------------------------------------------------------------------
        # Define prediction variables
        #------------------------------------------
        self.tf['X_pred'] = tf.placeholder(self.tf_dtype, [None, None])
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
            log_liklihood_MAP = tf.reduce_sum(tf.log(self._CDF(df_MAP/(np.sqrt(2) * self.sigma))))
            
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
                
    def fit(self, data, tol, maxiter, verbose, fix_hyperparameters):
        super().fit(data, tol, maxiter, verbose, fix_hyperparameters)
        
        pairs = np.array(self.data.pairs)
        a, b = [], []
        for i in range(pairs.shape[0]):
            if self.data.ranks[i] == 0:
                a.append(pairs[i,0])
                b.append(pairs[i,1])
            else:
                a.append(pairs[i,1])
                b.append(pairs[i,0])
                
        # Construct feed dict
        feed_dict = {self.tf['X'] : data.X,
                     self.tf['a'] : a,
                     self.tf['b'] : b}
        
        with tf.Session(graph=self.graph) as sess:
            # Init
            sess.run(self.tf['init'], feed_dict=feed_dict)

            # Load hyperparameters
            for theta, theta_MAP in zip(self.kernel.hyperparameters, self._hyperparameters):
                theta.load(theta_MAP,sess)
                
            # Compute fMAP
            if verbose: print('fitting fMAP...', end=' ', flush=True)
            iters, dt = self._minimize(sess, [self.tf['loss'], self.tf['f_opt']], feed_dict)
            if verbose: print('done. {} iterations ({:.3f}s)'.format(iters, dt))
            
            # Optimize hyperparameters
            if len(self.kernel.hyperparameters) > 0 and not fix_hyperparameters:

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
            self.f_MAP, self.H_MAP, self._hyperparameters = sess.run([self.tf['f'],
                                                                      self.tf['H'],
                                                                      self.kernel.hyperparameters], feed_dict=feed_dict)
            
    def predict(self, X, return_std, return_cov):
        super().predict(X, return_std, return_cov)

        #################################################################
        # Need to figure out how to only compute the diag for return_std
        #################################################################
        X = np.array(X).reshape(-1, self.D) # cast to np.array, ensure 2D

        # Construct feed-dict
        feed_dict={self.tf['X']      : self.data.X,
                   self.tf['X_pred'] : X,
                   self.tf['f_MAP']  : self.f_MAP,
                   self.tf['H_MAP']  : self.H_MAP}
        
        with tf.Session(graph=self.graph) as sess:
            sess.run(self.tf['init'], feed_dict=feed_dict)

            # Add hyperparameters to feed dict
            # This must be done AFTER variable initialization
            #feed_dict.update(dict(zip(self.kernel.hyperparameters, self._hyperparameters)))
            
            # Re-load hyperparameters
            for theta, theta_MAP in zip(self.kernel.hyperparameters, self._hyperparameters):
                theta.load(theta_MAP,sess)
            
            if not (return_std or return_cov):
                mu = sess.run(self.tf['mu_pred'], feed_dict=feed_dict)
                return mu
            else:
                mu, Sigma = sess.run((self.tf['mu_pred'], self.tf['sigma_pred']), feed_dict=feed_dict)
                ret = (mu,)
                if return_std:
                    ret += (np.diag(Sigma),)
                if return_cov:
                    ret += (Sigma,)
                return ret

    def log_graph(self, logdir):
        '''
        Log the TF graph to file.

        Parameters
        ----------
        logdir : str
            Output directory
        '''
        tf.summary.FileWriter(logdir, graph=self.graph)


    @property
    def hyperparameters(self):
        return [np.exp(theta) for theta in self._hyperparameters]
    # Helper Functions
    #------------------------------------------------------
    def _CDF(self,x):
        return (1 + tf.erf(x/np.sqrt(2)))/2

class NumericBackend(BackendMixin):
    def __init__(self, D, kernel, length_scale, sigma, alpha, fit_hyperparameters, n_restarts_optimizer):
        super().__init__(D, kernel, length_scale, sigma, alpha, fit_hyperparameters, n_restarts_optimizer)

        self.optimizer = 'fmin_l_bfgs_b'
        if self.length_scale is None:
            length_scale = np.ones(self.D)

        if kernel is None:
            self.kernel = sk_kernels.RBF(length_scale=length_scale,
                                         length_scale_bounds=(1e-5, 1e5))
        else:
            self.kernel = kernel
            
    def _fit(self, data, tol, maxiter, verbose, fix_hyperparameters):
        # Local Functions
        #===========================================================
        def calc_g(f, K_inv, Z, ind_mat, sigma):
            b = 1/(np.sqrt(2) * sigma) * np.dot(ind_mat, norm.pdf(Z)/norm.cdf(Z))
            g = - np.dot(K_inv, f) + b
            return g

        def calc_H(K_inv, Z, ind_mat, sigma):
            Z_c = (norm.pdf(Z)/norm.cdf(Z)**2 + norm.pdf(Z)**2/norm.cdf(Z)*Z)
            C = 1/(2*sigma**2) * np.dot(ind_mat * Z_c[:,0],ind_mat.T)
            H = K_inv + C
            return H

        def g_theta(K_inv, dK, f_MAP, H):
            # dK is M x N x N, where M is the number of hyperparameters, and N is the number of distinct
            # instantces. This plays well with matmul(), which uses the last 2 dimensions, but not with
            # trace, which by default uses the first two.
            L = -1 * np.matmul(K_inv, np.matmul(dK, K_inv))
            grad = - 0.5 * np.trace(np.matmul(K_inv, dK), axis1=1, axis2=2)\
                   - 0.5 * np.matmul(f_MAP.T, np.matmul(L, f_MAP))\
                   - 0.5 * np.trace(np.linalg.solve(H, L), axis1=1, axis2=2)
            
            return grad

        def log_posterior(f_est, K_inv, Z):
            log_prior = -0.5 * (np.matmul(f_est.T, np.matmul(K_inv, f_est)))
            log_liklihood = np.sum(np.log(norm.cdf(Z)))
            return log_prior + log_liklihood

        
        # Call super fit()
        super().fit(data, tol, maxiter, verbose, fix_hyperparameters)        

        # Clone kernel (so as not to modify base kernel)
        self.kernel_ = clone(self.kernel)
        
        # Pre-processing
        #================
        N, M = data.N, data.M
        
        self.f_est = np.zeros((N,1))

        self.K, dK = self.kernel(self.data.X, eval_gradient=True)
        dK = np.transpose(dK,(2,0,1))
        if self.alpha > 0:
            self.K += np.diag(np.ones(self.K.shape[0])) * self.alpha
        self.K_inv = np.linalg.inv(self.K)

        self.ind_mat = np.zeros((N,M),dtype=int)                        #indicator matrix [NxM]
        for i in range(N):
            self.ind_mat[i,:] = [1 if pair[0] == i else -1 if pair[1] == i else 0 for pair in self.data.ranked_pairs]
                
        if verbose: print('fitting fMAP...', end=' ', flush=True)
        t0 = datetime.now()
        converged, counter, prev_loss = False, 0, np.inf
        while not converged and counter < maxiter:
            Z = np.array([self.f_est[pair[0]] - self.f_est[pair[1]] for pair in self.data.ranked_pairs]) / (np.sqrt(2)*self.sigma)
            self.g = calc_g(self.f_est, self.K_inv, Z, self.ind_mat, self.sigma)
            self.H = calc_H(self.K_inv, Z, self.ind_mat, self.sigma)
            self.f_est = self.f_est + np.linalg.solve(self.H, self.g)
            
            loss = -1 * log_posterior(self.f_est, self.K_inv, Z)
            counter += 1
            if abs((prev_loss - loss) / loss) < tol:
                converged = True
            prev_loss = loss
            if verbose: print('Iter : {} loss : {}'.format(counter, loss[0,0]))
        dt = (datetime.now() - t0).total_seconds()

        grad = g_theta(self.K_inv, dK, self.f_est, self.H).reshape(-1)
        theta = self.kernel.theta - 0.01 * grad
        
        if verbose:
            print('done. {} iterations ({:.3f}s)'.format(counter, (datetime.now()-t0).total_seconds()))            
            #l = tf.exp(self.kernel.hyperparameters[0]).eval()
            #print('  length scale: ['+' '.join(['{:.2e}'.format(x) for x in l])+']')

    def fit(self, data, tol, maxiter, verbose, fix_hyperparameters):
        # Call super fit()
        super().fit(data, tol, maxiter, verbose, fix_hyperparameters)        

        # Clone kernel (so as not to modify base kernel)
        self.kernel_ = clone(self.kernel)

        # SKLearn stuff
        self._rng = check_random_state(None)
        
        # Pre-processing
        #================
        N, M = data.N, data.M

        self.ind_mat = np.zeros((N,M),dtype=int)                        #indicator matrix [NxM]
        for i in range(N):
            self.ind_mat[i,:] = [1 if pair[0] == i else -1 if pair[1] == i else 0 for pair in self.data.ranked_pairs]

        if verbose: print('fitting fMAP...', end=' ', flush=True)
        t0 = datetime.now()

        # Initialize f_est
        self.f_est = np.zeros((N,1))

        # Fit f_est, and potentially hyperparameters
        if not self.fit_hyperparameters:
            # Just run the opt_func once
            self.opt_func()

            # Nothing else to do here. f_est, K_inv, and H are all saved to self in opt_func()
            
        else:
            # Define objectife function for constrained optimization
            def obj_func(theta, eval_gradient=True):
                if eval_gradient:
                    log_post, grad = self.opt_func(theta, eval_gradient=True)
                    return log_post, grad
                else:
                    log_post


            # Solve first optimization problem
            optima = [(self._constrained_optimization(obj_func,
                                                      self.kernel_.theta,
                                                      self.kernel_.bounds))]

            # Re-run optimizer for n_restarts
            if self.n_restarts_optimizer > 0:
                if not np.isfinite(self.kernel_.bounds).all():
                    raise ValueError(
                        "Multiple optimizer restarts (n_restarts_optimizer>0) "
                        "requires that all bounds are finite.")
                bounds = self.kernel_.bounds
                for iteration in range(self.n_restarts_optimizer):
                    self.f_est = np.zeros((N,1))
                    theta_initial = self._rng.uniform(bounds[:, 0], bounds[:, 1])
                    optima.append(self._constrained_optimization(obj_func, theta_initial,
                                                                 bounds))

            # Extract optimal solution
            optima = np.array(optima)
            opt_ind = np.argmin(optima[:,1])

            theta = optima[opt_ind,0]
            self.kernel_ = self.kernel_.clone_with_theta(theta)
            self.f_est, self.K_inv, self.H = optima[opt_ind,[2,3,4]]

            print('Theta: {} log_post: {}'.format(np.exp(optima[opt_ind,0]), optima[opt_ind,1]))
            
        dt = (datetime.now() - t0).total_seconds()
        
        if verbose:
            print('done. ({:.3f}s)'.format((datetime.now()-t0).total_seconds()))            
            #l = tf.exp(self.kernel.hyperparameters[0]).eval()
            #print('  length scale: ['+' '.join(['{:.2e}'.format(x) for x in l])+']')
      
    def predict(self, X, return_std, return_cov):
        super().predict(X, return_std, return_cov)

        # Use fitted kernel_
        K_test = self.kernel_(X.reshape(-1,self.D))
        KK_test = self.kernel_(self.data.X, X.reshape(-1,self.D))

        mu = np.dot(KK_test.T, np.dot(self.K_inv, self.f_est))

        if not (return_std or return_cov):
            return mu.reshape(-1)

        else:
            # This is a more numerically stable version of -inv((K+inv(C))
            # Sigma = K_test - np.dot(KK_test.T, np.dot(np.linalg.inv(self.K+np.linalg.inv(self.C)), KK_test))
            S = np.matmul(self.K_inv, np.linalg.solve(self.H, self.K_inv)) - self.K_inv            
            Sigma = K_test + np.matmul(KK_test.T, np.matmul(S, KK_test))
            #sigPost = np.sqrt(np.diag(KPost))

            sigma = np.diag(Sigma)
            ret = (mu.reshape(-1),)
            if return_std:
                ret += (np.diag(Sigma),)
            if return_cov:
                ret += (Sigma,)
            return ret

    def opt_func(self, theta=None, eval_gradient=False, maxiter=100, tol=1e-5):
        '''
        Passed to optimizer for optimizing theta

        Returns log posterior liklihood and theta gradient
        '''
        def calc_g(f, K_inv, Z, ind_mat, sigma):
            b = 1/(np.sqrt(2) * sigma) * np.dot(ind_mat, norm.pdf(Z)/norm.cdf(Z))
            g = - np.dot(K_inv, f) + b
            return g

        def calc_H(K_inv, Z, ind_mat, sigma):
            Z_c = (norm.pdf(Z)/norm.cdf(Z)**2 + norm.pdf(Z)**2/norm.cdf(Z)*Z)
            C = 1/(2*sigma**2) * np.dot(ind_mat * Z_c[:,0],ind_mat.T)
            H = K_inv + C
            return H

        def g_theta(K_inv, dK, f_MAP, H):
            # dK is M x N x N, where M is the number of hyperparameters, and N is the number of distinct
            # instantces. This plays well with matmul(), which uses the last 2 dimensions, but not with
            # trace, which by default uses the first two.
            L = -1 * np.matmul(K_inv, np.matmul(dK, K_inv))
            grad = - 0.5 * np.trace(np.matmul(K_inv, dK), axis1=1, axis2=2)\
                   - 0.5 * np.matmul(f_MAP.T, np.matmul(L, f_MAP))\
                   - 0.5 * np.trace(np.linalg.solve(H, L), axis1=1, axis2=2)
            
            return grad

        def log_posterior(f_est, K_inv, Z):
            log_prior = -0.5 * (np.matmul(f_est.T, np.matmul(K_inv, f_est)))
            log_liklihood = np.sum(np.log(norm.cdf(Z)))
            return log_prior + log_liklihood
        
        def log_evidence(f_MAP, K, K_inv, Z, H):
            log_liklihood = np.sum(np.log(norm.cdf(Z)))
            log_prior = -0.5 * np.linalg.slogdet(2*np.pi*K)[1]
            log_prior+= -0.5 * np.matmul(f_MAP.T, np.matmul(K_inv, f_MAP))

            log_evi = log_liklihood + log_prior - 0.5 * np.linalg.slogdet(H)[1]
            return log_evi
            
        if theta is None:
            if eval_gradient:
                raise ValueError(
                    "Gradient can only be evaluated for theta!=None")

            #return self.log_marginal_likelihood_value_

        # Clone kernel locally
        if theta is not None:
            kernel = self.kernel_.clone_with_theta(theta)
        else:
            kernel = clone(self.kernel_)
            
        # Compute K, dK, K_inv
        if eval_gradient:
            K, dK = kernel(self.data.X, eval_gradient=True)
            dK = np.transpose(dK,(2,0,1))
        else:
            K = kernel(self.data.X)
        K[np.diag_indices_from(K)] += self.alpha
        self.K_inv = np.linalg.inv(K)

        #print('  {}'.format(theta))
        # Fit f_MAP first
        converged, counter, prev_loss = False, 0, np.inf
        while not converged and counter < maxiter:
            Z = np.array([self.f_est[pair[0]] - self.f_est[pair[1]] for pair in self.data.ranked_pairs]) / (np.sqrt(2)*self.sigma)
            g = calc_g(self.f_est, self.K_inv, Z, self.ind_mat, self.sigma)
            self.H = calc_H(self.K_inv, Z, self.ind_mat, self.sigma)
            self.f_est = self.f_est + np.linalg.solve(self.H, g)

            loss = -1 * log_posterior(self.f_est, self.K_inv, Z)
            counter += 1
            #print('    {}: {}'.format(counter, loss))
            if abs((prev_loss - loss) / loss) < tol:
                converged = True
            prev_loss = loss

        log_post = log_posterior(self.f_est, self.K_inv, Z)
        log_evi = log_evidence(self.f_est, K, self.K_inv, Z, self.H)

        if eval_gradient:
            # Compute gradient on theta
            grad = g_theta(self.K_inv, dK, self.f_est, self.H).reshape(-1)

            return log_post, grad

        return log_post

    def _constrained_optimization(self, obj_func, initial_theta, bounds):
        if self.optimizer == "fmin_l_bfgs_b":
            theta_opt, func_min, convergence_dict = \
                fmin_l_bfgs_b(obj_func, initial_theta, bounds=bounds)
            if convergence_dict["warnflag"] != 0:
                warnings.warn("fmin_l_bfgs_b terminated abnormally with the "
                              " state: %s" % convergence_dict)
        elif callable(self.optimizer):
            theta_opt, func_min = \
                self.optimizer(obj_func, initial_theta, bounds=bounds)
        else:
            raise ValueError("Unknown optimizer %s." % self.optimizer)

        return theta_opt, func_min, self.f_est, self.K_inv, self.H

def test_backend(backend = 'Numeric', N=50, M=20, D=1):
    def test_func(x, y, sigma=0.5):
        '''
        Returns 1 if y is prefered to x, 0 else
        '''
        scale = 0.1
        return (np.sum((x/scale)**2)+np.random.normal(0,sigma)) > (np.sum((y/scale)**2)+np.random.normal(0,sigma))
        
    np.random.seed(1)
    bounds = np.array([[-2.,2.]] * D)
    
    X = np.random.rand(N,D) * np.diff(bounds).T + bounds[:,0]
    pairs = [list(np.random.choice(N,2,replace=False)) for i in range(M)]
    length_scale = [1] * D

    data = data_structs.ABData()

    for pair in pairs:
        a, b = X[pair[0]], X[pair[1]]
        r = test_func(a,b)
        data[a,b] = r

    pGPR = ProbitGPR(D=D, backend=backend, fit_hyperparameters=True)
    pGPR.fit(data)

    return
    
    X = np.linspace(bounds[0,0], bounds[0,1], 1000)
    
    mu, sigma = pGPR.predict(X, return_std=True)
    
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    plt.plot(X,mu)
    plt.fill_between(X, mu-sigma, mu+sigma, color='C0', alpha=0.2)
    plt.show()
    
if __name__ == '__main__':
    backend = 'Numeric'
    if len(sys.argv) > 1: backend = sys.argv[1]
    test_backend(backend = backend)
