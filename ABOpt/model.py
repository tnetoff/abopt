import numpy as np
import tensorflow as tf
from datetime import datetime
from scipy.special import erf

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
        #HEAD
        #self.tf_dtype = tf.float64
        #self.dataObv  = data_structs.ABData() 
        #self.sigma    = 1
        
        self.data     = data_structs.ABData()
        
        self.bounds = np.array(bounds).reshape(-1,2)   # Bounds is assumed to be dx2
        self.D      = self.bounds.shape[0]
        
        self.pGPR = ProbitGPR(D=self.D,
                              fit_hyperparameters=fit_hyperparameters)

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

    #def plot(self, N=100, block=True, ret_max=False):                          # dev
    def plot(self, N=100, block=True, ret_max=False, surface2D=False, xNhl=None): # optNx
        import matplotlib as mpl
        mpl.use('TkAgg')
        if surface2D:
            from mpl_toolkits.mplot3d import Axes3D
        import matplotlib.pyplot as plt
        
        X_ranges = [np.linspace(self.bounds[i,0], self.bounds[i,1], N) for i in range(self.D)]

        if self.D == 1:
            X = X_ranges[0]
            mu, sigma = self.pGPR.predict(X, return_std=True)
            
            X.shape = (-1)
            fig,ax = plt.subplots(2,1,sharex=True)
            ax[0].set_title('Predicted $\mu$ and $\sigma$ over Test Space')
            if xNhl is None:
                ax[0].scatter(self.data.X, self.f_MAP, color='C1')
            else:
                ax[0].scatter(self.data.X[:-xNhl], self.f_MAP[:-xNhl], color='C1')
                ax[0].scatter(self.data.X[-xNhl:], self.f_MAP[-xNhl:], s=100., c='C3', marker='*', zorder=10)
            ax[0].plot(X, mu, color='C1', label='$\mu$')
            ax[0].fill_between(X,
                               mu + sigma,
                               mu - sigma,
                               alpha=0.2, color='C0')
            ax[0].legend(loc='best')
            ax[1].plot(X, mu + sigma, color='C0', label='$\mu + \sigma$')
            ax[1].legend(loc='best')
            ax[1].set_xlabel('Test Space')
            plt.tight_layout()
            
        if self.D == 2:
            XX, YY = np.meshgrid(*X_ranges)
            X = np.hstack((XX.reshape(-1,1), YY.reshape(-1,1)))
            
            mu, sigma = self.pGPR.predict(X, return_std=True)

            mu = mu.reshape(N,N)
            sigma = sigma.reshape(N,N)

            if surface2D:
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
            else:
                fig,ax = plt.subplots(2,1, figsize=(4.25,7))
                ax[0].set_title('Predicted $\mu$ over Test Space')
                im0 = ax[0].pcolormesh(XX, YY, mu)
                ax[0].set_xlabel('Test Space (1st dim)')
                ax[0].set_ylabel('Test Space (2nd dim)')
                plt.colorbar(im0, ax=ax[0])

                ax[1].set_title('Predicted $\sigma$ over Test Space')
                im1 = ax[1].pcolormesh(XX, YY, sigma)
                ax[1].set_xlabel('Test Space (1st dim)')
                ax[1].set_ylabel('Test Space (2nd dim)')
                plt.colorbar(im1, ax=ax[1])
            plt.tight_layout()

        plt.show(block=block)

        if ret_max:
            return X[np.argmax(mu)]

    def observeFit(self, xTest, xComp, outPred, tol=1e-7, maxiter=5e2, verbose=True):
        '''

        Parameters
        ----------
        xTest : array_like
            Test point
        xComp : array_like
            Comparison point
        outPred : str
            Method for determining winner of comparison
        tol : float
        maxiter : float
        verbose : bool
        
        Returns
        -------
        pref : int
            Preference between test and comparison points
        '''
        
        # Create observe copy of data struct
        self.dataObv.X = self.data.X.copy()
        self.dataObv.pairs = self.data.pairs.copy()
        self.dataObv.ranks = self.data.ranks.copy()

        # Observe x_test and x_comp comparison, with preference per outcome prediction method
        if outPred == 'direct':
            self.dataObv[xTest,xComp] = 0
            pref = 0
        elif outPred == 'determ':
            muTC = self.predict(np.vstack((xTest,xComp))) # use Observe=False
            f_xTest = muTC[0]
            f_xComp = muTC[1]
            Zi = (f_xTest - f_xComp)/(np.sqrt(2.)*self.sigma)
            p = 0.5 * (1. + erf(Zi/np.sqrt(2.)))
            if p >= 0.5:
                self.dataObv[xTest,xComp] = 0
                pref = 0
            else:
                self.dataObv[xTest,xComp] = 1
                pref = 1
        elif outPred == 'determOpp': # gives opposite prediction of 'determ'
            muTC = self.predict(np.vstack((xTest,xComp))) # use Observe=False
            f_xTest = muTC[0]
            f_xComp = muTC[1]
            Zi = (f_xTest - f_xComp)/(np.sqrt(2.)*self.sigma)
            p = 0.5 * (1. + erf(Zi/np.sqrt(2.)))
            if p >= 0.5:
                self.dataObv[xTest,xComp] = 1
                pref = 1
            else:
                self.dataObv[xTest,xComp] = 0
                pref = 0

        # Create a,b for tf feed_dict 
        pairs = np.array(self.dataObv.pairs)
        aObv, bObv = [], []
        for i in range(pairs.shape[0]):
            if self.dataObv.ranks[i] == 0:
                aObv.append(pairs[i,0])
                bObv.append(pairs[i,1])
            else:
                aObv.append(pairs[i,1])
                bObv.append(pairs[i,0])
        
        # Newton-Raphson Recursion
        feed_dict = {self.tf['X'] : self.dataObv.X,
                     self.tf['a'] : aObv,
                     self.tf['b'] : bObv}
        
        with tf.Session(graph=self.graph) as sess:
            # Init
            sess.run(self.tf['init'], feed_dict=feed_dict)

            # Compute observe fMAP
            if verbose: print('fitting observe fMAP...', end=' ', flush=True)
            iters, dt = self._minimize(sess, [self.tf['loss'], self.tf['f_opt']], feed_dict)
            if verbose: print('done. {} iterations ({:.3f}s)'.format(iters, dt))
                    
            # Save observe f_MAP, observe H_MAP
            self.f_MAPobv, self.H_MAPobv = sess.run([self.tf['f'],self.tf['H']], feed_dict=feed_dict)

        return pref

    def optXn_simple(self, XtestSp, xnN, costFun='maxDiff', outcomePred='determ', plotXn=False, printStep=False):
        '''
        Determine next N optimal points to sample

        Parameters
        ----------
        XtestSp : array_like
            List or array of potential test points
        xnN : int
            Number of new points
        costFun : str {'maxMean', 'maxDiff', 'minUnc', 'minUncMax'}
            Cost function used to determin next N points.
        outcomePred : str {'direct', 'determ', 'determOpp'}
            How the winner of the comparison points is determined
        plotXn : bool
            If true, plots the update surface as it goes
        printStep : 
            If true, prints every single comparison

        Returns
        -------
        
        '''
        def get_x_compare(X, costFun):
            '''
            Returns comparison point

            Parameters
            ----------
            data : ABData object
                AB data structure containing past observations
            costFun : str
                Method used for selecting comparison point

            Returns
            -------
            x_comp : np.array
                Comparison point
            '''
            mu, sigma = self.pGPR.predict(X, return_std=True)
            
            if costFun == 'maxMean' or costFun == 'maxDiff':
                x_comp = X[mu.argmax()]  #data.X[fmap.argmax()]

            elif costFun == 'minUnc':
                x_comp = X[sigma.argmin()] #data.X[sigmap.argmin()]

            elif costFun == 'minUncMax':
                x_comp = X[sigma.argmax()] #data.X[sigmap.argmax()]

            return x_comp
        
        XtestSp = XtestSp.reshape(-1, self.D) # ensure 2D test space
        XtestList = XtestSp.tolist()
        
        X0          = self.pGPR.data.X.copy()
        pairs0      = self.pGPR.data.pairs.copy()
        ranks0      = self.pGPR.data.ranks.copy()
        fmap0       = self.pGPR.f_MAP.copy()
        mu0, sigma0 = self.pGPR.predict(XtestSp, return_std=True)
        
        # Setup alternating outcomePred, if user gives list ['out1','out2',ratio12]
        if type(outcomePred) == list:
            out1 = outcomePred[0]
            out2 = outcomePred[1]
            outRatio = outcomePred[2]
            out1ct = 0
            opAlt = True
        else:
            opAlt = False

        # xN loop
        t0 = datetime.now()
        for xn in range(xnN):

            if plotXn == True:
                print('xN iteration %d:\n'%(xn+1))

            _x_comp = get_x_compare(self.pGPR.data.X, costFun)
            
            # Alternate outcome prediction, if required
            if opAlt == True:
                if out1ct == outRatio:
                    outcomePred = out2
                    out1ct = 0
                else:
                    outcomePred = out1
                    out1ct += 1

            import ipdb; ipdb.set_trace()
            # Test space grid stepping loop
            Xgrid = [x for x in XtestList if x not in self.pGPR.data.X]
            x_steps = []

            tstep = datetime.now()
            for x_step in Xgrid:

                # Observe the Updated fit for comparing x_step to x_comp
                pref = self.observeFit(x_step,x_comp,outcomePred,verbose=False)

                # Calculate cost for observed Updated fit and prediction over X test space
                if costFun == 'maxMean':
                    means = self.predict(XtestSp,observe=True)
                    cost = means.max()
                elif costFun == 'maxDiff':
                    means = self.predict(XtestSp,observe=True)
                    f_xstep = means[XtestList.index(x_step)]
                    f_xcomp = means[XtestList.index(x_comp)]
                    cost = f_xstep - f_xcomp
                elif costFun == 'minUnc' or costFun == 'minUncMax':
                    _,stds = self.predict(XtestSp,return_std=True,observe=True)
                    cost = np.sum(stds)

                # Store step observation results
                x_steps.append([x_step,pref,cost])

                # Print step observation results, if user requests
                if printStep == True:
                    if len(x_steps) == 1:
                        print('Test space grid stepping  [costFunc: %s, outPred: %s]'%(costFun,outcomePred))
                    print('step time: %.2f'%((datetime.now()-tstep).total_seconds()),
                          '- X_step:',np.array(x_step, dtype=np.float32),
                          'X_comp:',np.array(x_comp, dtype=np.float32),
                          '- pref:',np.array([x_step,x_comp][pref], dtype=np.float32),
                          '- cost: %.3f'%(cost))
                    tstep = datetime.now()
            if printStep == True:
                print()

            # Determine step with best observed results
            costs = np.array([st[2] for st in x_steps])

            if costFun == 'maxMean' or costFun == 'maxDiff':
                bestInd = costs.argmax()
            elif costFun == 'minUnc' or costFun == 'minUncMax':
                bestInd = costs.argmin()

            bestXstep = x_steps[bestInd][0]
            bestPref = x_steps[bestInd][1]

            # Update fit to the best step and prediction over X test space
            self.observe(bestXstep,x_comp,bestPref)
            self.fit(verbose=False)

            # Plot and print Updated fit, if user requests or last xN loop
            if xn == (xnN-1) or plotXn == True:
                self.plot(block=False,xNhl=(xn+1))

                print('-- Initial fit and prediction over test space --')
                print('X:',*[np.array(x,dtype=np.float32) for x in X0])
                print('Pairs:',*[p for p in pairs0])
                print('Ranks:',*[r for r in ranks0])
                if costFun == 'maxMean' or costFun == 'maxDiff':
                    mmax = mu0.max()
                    xmmaxi = np.argwhere(mu0 == mmax)[0][0]
                    print('Test space prediction: max mean = %.3f at X ='%(mmax),
                          XtestSp[xmmaxi].astype(np.float32))
                elif costFun == 'minUnc' or costFun == 'minUncMax':
                    stds_sum = np.sum(sigma0)
                    print('Test space prediction: sum of std devs = %.3f'%(stds_sum))

                print('\n-- Updated fit and prediction over test space --')
                print('X:',*[np.array(x,dtype=np.float32) for x in self.data.X])
                print('Pairs:',*[p for p in self.data.pairs])
                print('Ranks:',*[r for r in self.data.ranks])
                if costFun == 'maxMean' or costFun == 'maxDiff':
                    mu = self.predict(XtestSp)
                    mmax = mu.max()
                    xmmaxi = np.argwhere(mu == mmax)[0][0]
                    print('Test space prediction: max mean = %.3f at X ='%(mmax),
                          XtestSp[xmmaxi].astype(np.float32))
                elif costFun == 'minUnc' or costFun == 'minUncMax':
                    mu, sigma = self.predict(XtestSp, return_std=True)
                    stds_sum = np.sum(sigma)
                    print('Test space prediction: sum of std devs = %.3f'%(stds_sum))
                print('\n')


        print('Total run time: %.1f sec'%((datetime.now()-t0).total_seconds()))
          

    def optXn(self, x_test, N, cost_function='maxDiff', predict_method='determ', data=None):
        '''
        Recursively computes N points for future testing.
        '''
        def get_x_compare(data, cost_function):
            '''
            Returns comparison point

            Parameters
            ----------
            data : ABData object
                AB data structure containing past observations
            cost_function : str {'maxMean', 'maxDiff', 'minUnc', 'minUncMax'}
                Method used for selecting comparison point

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

                pref = 1 * pref # Convert pref to 0/1
                
            return pref

        def compute_cost(data, x_test, x_compare, cost_function):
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

            return cost


        if N <= 0:
            return np.empty((0, self.D))

        # Make x_test a 2D list of lists
        x_test = np.array(x_test).reshape(-1, self.D)
        
        # if data==None, copy self.data,
        # else, re-fit the pGPR to the new data 
        if data is None:
            data = self.data.copy()
        else:
            self.pGPR.fit(data, fix_hyperparameters=True)

        # Get x_comp
        x_compare = get_x_compare(data, cost_function)

        # Loop over x_test, determine value of each test point
        prefs = np.zeros(x_test.shape[0], dtype=np.int)
        costs = np.zeros(x_test.shape[0])
        for i in range(x_test.shape[0]):
            # Create a data copy
            test_data = data.copy()

            # Determine winner between x_test[i] and x_compare
            prefs[i] = predict_outcome(x_test[i], x_compare, predict_method)

            # Observe new pref pair
            test_data[x_test[i], x_compare] = prefs[i]

            # TODO
            # May be able to achieve speed boost by providing previous fMAP
            
            # Re-fit the pGPR with fixed hyperparameters
            self.pGPR.fit(test_data, fix_hyperparameters=True, verbose=False)

            # Compute the cost for x_test[i]
            costs[i] = compute_cost(test_data, x_test[i], x_compare, cost_function)
            
        # Determine best next point according to the cost function
        if cost_function in ['maxMean', 'maxDiff']:
            ind = costs.argmax()
        else:
            ind = costs.argmin()
        x_next = x_test[ind]
            
        # Remove x_next from x_test, augment data, recurse
        data[x_test[ind], x_compare] = prefs[ind] # Augment data with predicted comparison
        x_test = np.delete(x_test, ind, 0)      # Remove best point from x_test
        N -= 1                                  # Decrement N
        
        #RECURSE!
        X_next = self.optXn(x_test, N, cost_function=cost_function, predict_method=predict_method, data=data)

        X_next = np.vstack((x_next, X_next)) # Stack best points

        return X_next
        
    def log_graph(self, logdir):
        '''
        Log the TF graph to file.

        Parameters
        ----------
        logdir : str
            Output directory
        '''
        tf.summary.FileWriter(logdir, graph=self.graph)

    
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
    
    ABOpt = ABOptimizer(bounds, length_scale=length_scale, fit_hyperparameters=False)

    for pair in pairs:
        a, b = X[pair[0]], X[pair[1]]
        r = test_func(a,b)
        ABOpt.observe(a,b,r)

    ABOpt.fit()

    # Test optXn
    XtestSp     = np.linspace(bounds[0,0], bounds[0,1], 12).reshape(-1,D)
    
    N           = 4
    costFun     = 'maxDiff'
    outcomePred = 'determ'
    printStep   = True

    X_next = ABOpt.optXn(XtestSp, N, cost_function=costFun, predict_method=outcomePred)
    print(X_next)
    
    XtestSp     = np.vstack((np.array(ABOpt.data.X), XtestSp))
    #ABOpt.optXn_simple(XtestSp, xnN, costFun=costFun, outcomePred=outcomePred, printStep=printStep)
    
    #ABOpt.plot()
    #ABOpt.log_graph('graph')    
    
if __name__ == '__main__':
    test(D=1, M=20)
