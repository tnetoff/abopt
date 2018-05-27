import numpy as np
import tensorflow as tf
from datetime import datetime

from ABOpt import data_structs, kernels
from ABOpt.probit_gpr import ProbitGPR

#import os; os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'            # Filter out TF log warnings
#import warnings; warnings.simplefilter("ignore", UserWarning)  # Filter out TF UserWarning

class ABOptimizer:
    '''
    AB Optimizer
    
    Parameters
    ----------
    bounds : array_like
        Nx2 list of min/amx pairs for each dimension.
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
        self.data     = data_structs.ABData()
        
        self.bounds = np.array(bounds).reshape(-1,2)   # Bounds is assumed to be dx2
        self.D      = self.bounds.shape[0]

        self.pGPR = ProbitGPR(D=self.D)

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
        self.pGPR.fit(self.data)
                      
    def plot(self, N=100, block=True, ret_max=False):
        import matplotlib as mpl
        mpl.use('TkAgg')
        import matplotlib.pyplot as plt
        
        X_ranges = [np.linspace(self.bounds[i,0], self.bounds[i,1], N) for i in range(self.D)]

        if self.D == 1:
            X = X_ranges[0]
            mu, sigma = self.pGPR.predict(X, return_std=True)
            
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
            
            mu, sigma = self.pGPR.predict(X, return_std=True)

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
        return (1 + tf.erf(x/np.sqrt(2)))/2

    
def test(N=50, M=10, D=2):
    def test_func(x, y, sigma=0.5):
        '''
        Returns 1 if y is prefered to x, 0 else
        '''
        return (np.sum(x**2)+np.random.normal(0,sigma)) > (np.sum(y**2)+np.random.normal(0,sigma))

    np.random.seed(1)
    bounds = np.array([[-2.,2.]] * D)
    
    X = np.random.rand(N,D) * np.diff(bounds).T + bounds[:,0]
    pairs = [list(np.random.choice(N,2,replace=False)) for i in range(M)]
    length_scale = [1] * D
    
    ABOpt = ABOptimizer(bounds, length_scale=length_scale, fit_hyperparameters=False)

    for pair in pairs:
        a, b = X[pair[0]], X[pair[1]]
        r = test_func(a,b)
        ABOpt.observe(a,b,r)

    ABOpt.fit()
    ABOpt.plot()
    
if __name__ == '__main__':
    test(D=2, M=50)
