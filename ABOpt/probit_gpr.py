import numpy as np
import sys
from datetime import datetime
from operator import itemgetter

from scipy.stats import norm
from scipy.optimize import fmin_l_bfgs_b

from sklearn.utils import check_random_state
from sklearn.base import clone
from sklearn.gaussian_process import kernels as sk_kernels

from abopt import data_structs

class ProbitGPR:
    '''
    Probit Gaussian Process Regressor

    Parameters
    ----------
    D : int
        Dimensionality of the data
    kernel : kernel object
        The kernel specifying the covariance function of the GP. If None,
        the kernel "Matern(1.0)" is used as default. Can be any scikitlearn kernel.
    length_scale : float or array_like
        Length scale. If vector, must be length D, where D is the dimension.
    sigma : float
        Comparison noise.
    alpha : float
        Value added to the diagonal of the kernel matrix during fitting. Small values
        help to prevent numerical instabilities
    fit_hyperparameters : bool
        If true, attemps to fit hyperparameters by maximizing the likelihood
        of the evidence.
    n_restarts_optimizer : int
        Number of restarts for optimizer
    '''

    def __init__(self, D, kernel=None, length_scale=None, sigma=1, alpha=1e-5, fit_hyperparameters=True, n_restarts_optimizer=25):
        self.D                    = D
        self.kernel               = kernel
        self.length_scale         = length_scale
        self.sigma                    = sigma
        self.alpha                    = alpha
        self.fit_hyperparameters  = fit_hyperparameters
        self.n_restarts_optimizer = n_restarts_optimizer
        self.data                 = data_structs.ABData()

        self.optimizer = 'fmin_l_bfgs_b'
        if self.length_scale is None:
            length_scale = np.ones(self.D)

        if kernel is None:
            self.kernel = sk_kernels.Matern(length_scale=length_scale,
                                            length_scale_bounds=(1e-5, 1e5),
                                            nu = 1.5)
        else:
            self.kernel = kernel

        self.kernel_ = clone(self.kernel) # Create clone for fitting hyperparams.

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
        if verbose:
            if not self.fit_hyperparameters or fix_hyperparameters:
                print('fitting fMAP...', end=' ', flush=True)
            else:
                print('fitting fMAP and hyperparameters...', end=' ', flush=True)
            t0 = datetime.now()

        
        # Preprocessing
        #=================================================================
        # Ensure data is a ABData struct
        if isinstance(data, data_structs.ABData):
            self.data = data
        else:
            self.data = data_structs.ABData()
            self.data[data[0], data[1]] = data[2]

        # Clone kernel (so as not to modify base kernel when fitting)
        # If hyperparameters are fixed, no need to clone base kernel
        if not fix_hyperparameters:
            self.kernel_ = clone(self.kernel)

        # SKLearn stuff
        self._rng = check_random_state(None)
        
        N, M = data.N, data.M

        # Create indicator matrix
        self.ind_mat = np.zeros((N,M),dtype=int)                        #indicator matrix [NxM]
        for i in range(N):
            self.ind_mat[i,:] = [1 if pair[0] == i else -1 if pair[1] == i else 0 for pair in self.data.ranked_pairs]

        # Fitting
        #===========================================================================
        # Initialize f_MAP
        self.f_MAP = np.zeros((N,1))

        # Fitting f_MAP ONLY
        if not self.fit_hyperparameters or fix_hyperparameters:
            # Just run the opt_func once
            self._opt_func()
            theta = self.kernel_.theta
            # Nothing else to do here. f_MAP, K_inv, and H are all saved to self in opt_func()
            
        # Fitting f_MAP and hyperparameters
        else:
            # Define objective function for constrained optimization
            def obj_func(theta, eval_gradient=True):
                if eval_gradient:
                    log_post, grad = self._opt_func(theta, eval_gradient=True)
                    return -log_post, -grad
                else:
                    - log_post
                    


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
                    self.f_MAP = np.zeros((N,1))
                    theta_initial = self._rng.uniform(bounds[:, 0], bounds[:, 1])
                    optima.append(self._constrained_optimization(obj_func, theta_initial,
                                                                 bounds))

            # Extract optimal solution
            optima = np.array(optima)
            opt_ind = np.argmin(optima[:,0])
            theta, self.f_MAP, self.K_inv, self.H = optima[opt_ind,[1, 2,3,4]]

            # Set internal kernel's hyperparameters
            self.kernel_ = self.kernel_.clone_with_theta(theta)
            
        # Compute S matrix and save (for faster predictions)
        self.S = np.matmul(self.K_inv, np.linalg.solve(self.H, self.K_inv)) - self.K_inv

        # Finish up
        if verbose:
            dt = (datetime.now() - t0).total_seconds()
            print('done. ({:.3f}s)'.format((datetime.now()-t0).total_seconds()))
            print('  hyperparameters: ['+' '.join(['{:.2e}'.format(x) for x in np.exp(theta)])+']')
      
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
        # Use fitted kernel_
        X = np.array(X).reshape(-1,self.D)
        K_test = self.kernel_(X)
        KK_test = self.kernel_(self.data.X, X)

        mu = np.dot(KK_test.T, np.dot(self.K_inv, self.f_MAP))

        if not (return_std or return_cov):
            return mu.reshape(-1)

        else:
            # This is a more numerically stable version of -inv((K+inv(C))
            #
            # Sigma = K_test - np.dot(KK_test.T, np.dot(np.linalg.inv(self.K+np.linalg.inv(self.C)), KK_test))
            #
            # S is now computed and stored after fitting (to speed up prediction)
            # S = np.matmul(self.K_inv, np.linalg.solve(self.H, self.K_inv)) - self.K_inv            
            
            Sigma = K_test + np.matmul(KK_test.T, np.matmul(self.S, KK_test))

            sigma = np.sqrt(np.diag(Sigma))
            ret = (mu.reshape(-1),)
            if return_std:
                ret += (np.diag(Sigma),)
            if return_cov:
                ret += (Sigma,)
            return ret

    def _opt_func(self, theta=None, eval_gradient=False, maxiter=100, tol=1e-5):
        '''
        Passed to optimizer for optimizing theta

        This function performs two functions:
            1) Solves for fMAP given theta
            2) Returns the gradient of the log_evidence w.r.t. theta

        Parameters
        ----------
        theta : array_like
        eval_gradient : bool

        maxiter : int
            Maximum iterations for f_MAP optimization
        tol : float
            Tolerance for f_MAP optimization

        Returns
        -------
        log_evidence, g_theta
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
                   - 0.5 * np.matmul(f_MAP.T, np.matmul(L, f_MAP)).reshape(-1)\
                   - 0.5 * np.trace(np.linalg.solve(H, L), axis1=1, axis2=2)

            return grad

        def log_posterior(f_MAP, K_inv, Z):
            log_prior = -0.5 * (np.matmul(f_MAP.T, np.matmul(K_inv, f_MAP)))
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
            Z = np.array([self.f_MAP[pair[0]] - self.f_MAP[pair[1]] for pair in self.data.ranked_pairs]) / (np.sqrt(2)*self.sigma)
            g = calc_g(self.f_MAP, self.K_inv, Z, self.ind_mat, self.sigma)
            self.H = calc_H(self.K_inv, Z, self.ind_mat, self.sigma)
            self.f_MAP = self.f_MAP + np.linalg.solve(self.H, g)

            loss = -1 * log_posterior(self.f_MAP, self.K_inv, Z)
            counter += 1
            #print('    {}: {}'.format(counter, loss))
            if abs((prev_loss - loss) / loss) < tol:
                converged = True
            prev_loss = loss

        log_post = log_posterior(self.f_MAP, self.K_inv, Z)
        log_evi = log_evidence(self.f_MAP, K, self.K_inv, Z, self.H)

        if eval_gradient:
            # Compute gradient on theta
            grad = g_theta(self.K_inv, dK, self.f_MAP, self.H).reshape(-1)
            return log_evi, grad
        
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

        return func_min, theta_opt, self.f_MAP, self.K_inv, self.H
