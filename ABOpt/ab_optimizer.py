import numpy as np
from datetime import datetime

from ABOpt import data_structs
from ABOpt.probit_gpr import ProbitGPR

class ABOptimizer:
    '''
    AB Optimizer
    
    Parameters
    ----------
    bounds : array_like
        Nx2 list of min/amx pairs for each dimension.
    var_names : list, optonal
        List of variable names. Only used for labeling axes during plotting.
    length_scale : float or array_like, optional
        Length scale. If vector, must be length D, where D is the dimension.
    fit_hyperparameters : boolean, optional
        If true, attemps to fit hyperparameters by maximizing the likelihood
        of the evidence.
        
    Examples
    ----------
    >>> import ABOpt
    >>> Opt=ABOpt.ABOptimizer(bounds=[[20, 100], [100,500]], length_scale=[2,20], var_names=['Frequency (Hz)','Pulse Width (muSec)'], fit_hyperparameters=True)
    '''
    def __init__(self, bounds, var_names=None, length_scale=None, fit_hyperparameters=True,logscale=False):
        self.data   = data_structs.ABData()
        self.bounds = np.array(bounds).reshape(-1,2)   # Bounds is assumed to be Dx2
        self.D      = self.bounds.shape[0]
        self.pGPR   = ProbitGPR(D                   = self.D,
                                length_scale        = length_scale,
                                fit_hyperparameters = fit_hyperparameters)

        self.var_names = var_names
        self.logscale=logscale

        if self.var_names is None:
            self.var_names = ['var_{}'.format(i) for i in range(self.D)]
        
        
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
        self.pGPR.fit(self.data, verbose=verbose)

    def get_optimal_next_N(self, X_test, N, cost_function='maxDiff', predict_method='determ', data=None, alpha=1, verbose=True):
        '''
        Recursively computes the optimal next N points for testing

        Parameters
        ----------
        X_test : array_like
            MxD array of candidate points
        N : int
            Number of next points to return
        cost_function : str, {'maxDiff','maxMean','minUnc','minUncMax', 'LCB', 'UCB'}, optional
            Cost function for determine optimal next points
        predict_method : str, {'direct','determ','determOpp'}, optional
            Method for predicting preference outcome between two points
        data : ABData object, optional
            Internal ABData object used during recursion.
        alpha : LCB & UCB Coefficient
            Balances mean and standard deviation in lower conficence bound estimation (LCB), cost=mu-alpha*sigma

        Returns
        -------
        X_next : array
            (N, D) array of next points
        X_compare : array
            (N, D) array of comparison points
        Prefs : array
            (N,) array of predicted preferences
        '''
        def get_x_compare(data, cost_function, alpha):
            '''
            Returns comparison point

            Parameters
            ----------
            data : ABData object
                AB data structure containing past observations
            cost_function : str {'maxMean', 'maxDiff', 'minUnc', 'minUncMax', 'LCB', 'UCB}
                Method used for selecting comparison point
            alpha : LCB/UCB coefficeint
                cost = mu + alpha*sigma
            
            Returns
            -------
            x_compare : np.array
                Comparison point
            '''
            mu, sigma = self.pGPR.predict(data.X, return_std=True)
            
            if cost_function == 'maxMean' or cost_function == 'maxDiff':
                x_compare = data.X[mu.argmax()]  #data.X[fmap.argmax()]

            elif cost_function == 'minUnc':
                x_compare = data.X[sigma.argmin()] #data.X[sigmap.argmin()]

            elif cost_function == 'minUncMax':
                x_compare = data.X[sigma.argmax()] #data.X[sigmap.argmax()]
                
            elif cost_function == 'LCB':
                AcquistionFunction = mu - alpha*sigma
                x_compare = data.X[AcquistionFunction.argmax()]
           
            elif cost_function == 'UCB':
                AcquistionFunction = mu + alpha*sigma
                x_compare = data.X[AcquistionFunction.argmax()] 
                #print('using UCB in x_compare')
            
            return x_compare

        def predict_outcome(x_test, x_compare, predict_method):
            '''
            Predicts outcome between x_test and x_compare.

            Parameters
            ----------
            x_test, x_compare : array_like
                Test and compare points, 1xD arrays
            method : str, {'direct', 'determ', 'determOpp'}
                Method used to predict outcome
            
            Returns
            -------
            pref : int
                Preference indicator (0 for x_test, 1 for x_compare)
            '''
            if predict_method == 'direct':
                pref = 0
            elif predict_method == 'determ' or predict_method == 'determOpp':
                mu_test, mu_compare = self.pGPR.predict(np.vstack((x_test, x_compare)))
                pref = mu_compare > mu_test

                if predict_method == 'determOpp':
                    pref = not pref

                pref = int(1 * pref) # Convert pref to integer 0/1
                
            return pref

        def compute_cost(data, x_test, x_compare, cost_function, alpha):
            '''
            Computes the cost of a given test point after fitting
            
            Parameters
            ----------
            data : ABData object
                Comparison data object
            x_test, x_compare : array_like
                Test and comparison points, 1xD arrays
            cost_function : str
                Cost function
            alpha : float
                Coefficeint for LCB & UCB, cost=mu+alpha*sigma

            Returns
            -------
            cost : float
                Cost associated with x_test
            '''
            # TODO
            # NEED TO MAKE THIS INCLUDE X AND X_TEST!
            if cost_function == 'maxMean':
                mu = self.pGPR.predict(data.X)
                cost = mu.max()

            elif cost_function == 'maxDiff':
                mu_test, mu_compare = self.pGPR.predict(np.vstack((x_test, x_compare)))
                cost = mu_test - mu_compare

            elif cost_function == 'minUnc' or cost_function == 'minUncMax':
                _, sigma = self.pGPR.predict(data.X, return_std=True)
                cost = np.sum(sigma)
                
            elif cost_function == 'LCB':
                mu, sigma = self.pGPR.predict(data.X, return_std=True)
                cost = np.sum(mu)-alpha*np.sum(sigma)

            elif cost_function == 'UCB':
                mu, sigma = self.pGPR.predict(data.X, return_std=True)
                cost = np.sum(mu)+alpha*np.sum(sigma)
#                print('Using UCB cost function')
#                print('alpha= ', alpha)
#                print('mu= ',mu)
#                print('sigma= ', sigma)
            return cost

        #print('Predict is using ', cost_function, 'cost function')
        if N <= 0:
            return np.empty((0, self.D)), np.empty((0, self.D)), np.empty((0), dtype=np.int32)

        # Make X_test 2D
        X_test = np.array(X_test).reshape(-1, self.D)
        
        # if data==None, copy self.data,
        # else, re-fit the pGPR to the new data 
        if data is None:
            data = self.data.copy()
            top_level = True
        else:
            self.pGPR.fit(data, fix_hyperparameters=True, verbose=False)
            top_level = False

        if top_level and verbose:
            print('Getting optimal next N...', end=' ', flush=True)
            t0 = datetime.now()
            
        # Get x_comp
        x_compare = get_x_compare(data, cost_function, alpha)

        # Loop over X_test, determine value of each test point
        prefs = np.zeros(X_test.shape[0], dtype=np.int)
        costs = np.zeros(X_test.shape[0])
        for i in range(X_test.shape[0]):
            print ('test point {:d} in {:d}'.format(i,X_test.shape[0]) )
            # Create a data copy
            test_data = data.copy()

            # Determine winner between X_test[i] and x_compare
            prefs[i] = predict_outcome(X_test[i], x_compare, predict_method)

            # Observe new pref pair
            test_data[X_test[i], x_compare] = prefs[i]

            # TODO
            # May be able to achieve speed boost by providing previous fMAP

            # Re-fit the pGPR with fixed hyperparameters
            self.pGPR.fit(test_data, fix_hyperparameters=True, verbose=False)

            # Compute the cost for X_test[i]
            costs[i] = compute_cost(test_data, X_test[i], x_compare, cost_function, alpha)

        # Determine best next point according to the cost function
        if cost_function in ['maxMean', 'maxDiff', 'UCB']:
            ind = costs.argmax()
        else:
            ind = costs.argmin()
        x_next = X_test[ind]
            
        # Remove x_next from X_test, augment data, recurse
        data[X_test[ind], x_compare] = prefs[ind] # Augment data with predicted comparison
        X_test = np.delete(X_test, ind, 0)        # Remove best point from X_test
        N -= 1                                    # Decrement N
        
        #RECURSE!
        X_next, X_compare, Prefs = self.get_optimal_next_N(X_test         = X_test,
                                                           N              = N,
                                                           cost_function  = cost_function,
                                                           predict_method = predict_method,
                                                           alpha          = alpha,
                                                           data           = data)
        # Stack everything
        X_next    = np.vstack((x_next, X_next)) # Stack best points
        X_compare = np.vstack((x_compare, X_compare))
        Prefs     = np.hstack((prefs[i], Prefs))
        
        # Re-fit the pGPR to the actual data if top level
        if top_level:
            self.pGPR.fit(self.data, fix_hyperparameters=True, verbose=False)
            if verbose:
                dt = (datetime.now() - t0).total_seconds()
                print('done. ({:.3f}s)'.format((datetime.now()-t0).total_seconds()))
            
        return X_next, X_compare, Prefs
        
    def plot(self, N=100, block=False, ret_max=False, X_next=None, ret_im=False, surface2D=False, xNhl=None, alpha=1): # optNx
        '''
        Plot the observed points and fit over the test space
        
        Parameters
        ----------
        N : int
            Number of test points for plotting. Larger N creates a smoother plot
        block : bool, optional
            If True, blocks execution after plotting
        ret_max : bool, optional
            If True, returns the maximum over the test space
        X_next : array_like, optional
            If passed, plots the points in `X_next` over the test space
        surface2D : bool, optional
            If True, plots 3D surface plots
        xNhl : bool, optional
            If True, plots the next points
        alpha : 1, optional
            Scales STD in UCB Acquistion function

        Returns
        -------
        X : array_like
            Maximum parameter value over the test space. Only returned if `ret_max=True`
        mu : float
            Maximum predicted mean over the test space. Only returned if `ret_max=True`
        '''
        
        import matplotlib as mpl
        #mpl.use('TkAgg')
        if surface2D:
            from mpl_toolkits.mplot3d import Axes3D
        import matplotlib.pyplot as plt

        def plot_1D(X_ranges, X_next):
            X = X_ranges[0]

            mu, sigma = self.pGPR.predict(X, return_std=True)
            
            X.shape = (-1)
            fig,ax = plt.subplots(2,1,sharex=True)
            ax[0].scatter(self.data.X, self.pGPR.f_MAP, zorder=2)
            ax[0].plot(X, mu, zorder=1)
            ax[0].fill_between(X,
                               mu + sigma,
                               mu - sigma,
                               alpha=0.2, color='C0',
                               zorder=0)
            ax[1].plot(X, mu + alpha*sigma)

            if X_next is not None:
                mu = self.pGPR.predict(X_next)
                ax[0].scatter(X_next, mu, color='C1', zorder=3)

            for axes in ax:
                axes.set_xlim(*self.bounds[0])
                
            ax[-1].set_xlabel(self.var_names[0])
            ax[0].set_ylabel('Relative Preference')
            ax[1].set_ylabel('Acquisition Function')
            
            plt.tight_layout()

            return X, mu
            
        def plot_2D(X_ranges, X_next, surface2D):
            XX, YY = np.meshgrid(*X_ranges)
            X = np.hstack((XX.reshape(-1,1), YY.reshape(-1,1)))
            
            mu, sigma = self.pGPR.predict(X, return_std=True)

            mu = mu.reshape(N,N)
            sigma = sigma.reshape(N,N)

            if not surface2D:
                fig,ax = plt.subplots(2,1, figsize=(5,7), sharex=True, sharey=True)
                if self.logscale:
                    XX=np.exp(XX)
                    YY=np.exp(YY)
                
                im0 = ax[0].pcolormesh(XX, YY, mu)
                cb0 = plt.colorbar(im0, ax=ax[0])
                im1 = ax[1].pcolormesh(XX, YY, mu+alpha*sigma)
                #im1 = ax[1].pcolormesh(XX, YY, sigma)
                cb1 = plt.colorbar(im1, ax=ax[1])

                X_obs = np.array(self.data.X)
                if self.logscale:
                    X_obs=np.exp(self.data.X)
                counter=1
                for axes in ax:
                    axes.scatter(X_obs[:,0], X_obs[:,1], zorder=10, c='k', marker='+', label='Observed')
                    if X_next is not None:
                        if self.logscale and counter==1:
                            X_next=np.exp(X_next)
                        axes.scatter(X_next[:,0], X_next[:,1], zorder=10, c='r', marker='x', label='Next')
                    if self.logscale:
                        axes.set_xlim(*np.exp(self.bounds[0]))
                        axes.set_ylim(*np.exp(self.bounds[1]))
                    else:
                        axes.set_xlim(*self.bounds[0])
                        axes.set_ylim(*self.bounds[1])
                    counter=counter+1



                ax[0].set_title('Predicted $\mu$ and $UCB$')
                cb0.set_label('$\mu$')
                cb1.set_label('$UCB$')
                #cb1.set_label('$\sigma$')

                ax[0].legend(loc='upper center', bbox_to_anchor=(0.5,0),
                             ncol=2)
                
                ax[-1].set_xlabel(self.var_names[0])
                ax[-1].set_ylabel(self.var_names[1])

                plt.tight_layout()

            else:
                fig = plt.figure(figsize=(8,7))
                ax00 = fig.add_subplot(221)
                ax00.set_title('Predicted $\mu$ over Test Space')
                im0 = ax00.pcolormesh(XX, YY, mu)
                ax00.set_xlabel('Test Space (1st dim)')
                ax00.set_ylabel('Test Space (2nd dim)')
                plt.colorbar(im0, ax=ax00)

                ax01 = fig.add_subplot(222, projection='3d')
                ax01.set_title('Predicted $\mu$ over Test Space')
                ax01.plot_surface(XX, YY, mu, color='C1')
                ax01.set_xlabel('Test Space (1st dim)')
                ax01.set_ylabel('Test Space (2nd dim)')

                ax10 = fig.add_subplot(223)
                ax10.set_title('Predicted $\sigma$ over Test Space')
                im1 = ax10.pcolormesh(XX, YY, sigma)
                ax10.set_xlabel('Test Space (1st dim)')
                ax10.set_ylabel('Test Space (2nd dim)')
                plt.colorbar(im1, ax=ax10)

                ax11 = fig.add_subplot(224, projection='3d')
                ax11.set_title('Predicted $\sigma$ over Test Space')
                ax11.plot_surface(XX, YY, sigma, color='C0')
                ax11.set_xlabel('Test Space (1st dim)')
                ax11.set_ylabel('Test Space (2nd dim)')
            plt.tight_layout()
            
            return X, mu, fig, im0
            
        X_ranges = [np.linspace(self.bounds[i,0], self.bounds[i,1], N) for i in range(self.D)]

        if X_next is not None: 
            X_next = np.array(X_next).reshape(-1,self.D)

        
        if self.D == 1:
            X, mu = plot_1D(X_ranges, X_next)

        if self.D == 2:
            X, mu, fig, im = plot_2D(X_ranges, X_next, surface2D)        

        plt.show(block=block)

        if ret_max:
            return X[np.argmax(mu)], np.max(mu)
        if ret_im:
            return X, mu, fig, im

    def log_graph(self, logdir):
        '''
        Log the TF graph to file.

        Parameters
        ----------
        logdir : str
            Output directory
        '''
        tf.summary.FileWriter(logdir, graph=self.graph)

        
def test(N=50, M=20, D=1):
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

    ABOpt = ABOptimizer(bounds, var_names=None, length_scale=length_scale, fit_hyperparameters=True)

    for pair in pairs:
        a, b = X[pair[0]], X[pair[1]]
        r = test_func(a,b)
        ABOpt.observe(a,b,r)

    ABOpt.fit()
    
    # Test optXn
    XtestSp     = np.linspace(bounds[0,0], bounds[0,1], 8).reshape(-1,D)
    
    N           = 4
    costFun     = 'UCB'
    outcomePred = 'determ'
    printStep   = True
    alpha = 10

    X_next = ABOpt.get_optimal_next_N(XtestSp, N, cost_function=costFun, predict_method=outcomePred, alpha=alpha)
#    print(X_next)
  
    ABOpt.plot(X_next=X_next[0])

if __name__ == '__main__':
    test()
