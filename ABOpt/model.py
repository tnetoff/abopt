import numpy as np
import tensorflow as tf
from datetime import datetime
from scipy.special import erf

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
        self.dataObv  = data_structs.ABData() 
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
                    
    def predict(self, X, return_std=False, return_cov=False, observe=False):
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
        if observe:
            feed_dict={self.tf['X']      : self.dataObv.X,
                       self.tf['X_pred'] : X,
                       self.tf['f_MAP']  : self.f_MAPobv,
                       self.tf['H_MAP']  : self.H_MAPobv}
        else:
            feed_dict={self.tf['X']      : self.data.X,
                       self.tf['X_pred'] : X,
                       self.tf['f_MAP']  : self.f_MAP,
                       self.tf['H_MAP']  : self.H_MAP}

        with tf.Session(graph=self.graph) as sess:
            sess.run(self.tf['init'], feed_dict=feed_dict)
            
            # Re-load hyperparameters
            for theta, theta_MAP in zip(self.kernel.hyperparameters, self.theta_MAP):
                theta.load(theta_MAP,sess)

            if not (return_std or return_cov):
                mu = sess.run(self.tf['mu_pred'], feed_dict=feed_dict)
                return mu
            else:
                mu, Sigma = sess.run((self.tf['mu_pred'], self.tf['sigma_pred']), feed_dict=feed_dict)
                ret = (mu,)
                if return_std:
                    ret += (np.sqrt(np.diag(Sigma)),)
                if return_cov:
                    ret += (Sigma,)
                return ret

    def plot(self, N=100, block=True, ret_max=False, surface2D=False, xNhl=None):
        import matplotlib as mpl
        mpl.use('TkAgg')
        if surface2D:
            from mpl_toolkits.mplot3d import Axes3D
        import matplotlib.pyplot as plt
        
        X_ranges = [np.linspace(self.bounds[i,0], self.bounds[i,1], N) for i in range(self.D)]

        if self.D == 1:
            X = X_ranges[0]
            mu, sigma = self.predict(X, return_std=True)
            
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
            
            mu, sigma = self.predict(X, return_std=True)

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

        XtestSp = XtestSp.copy().reshape(-1, self.D) # ensure 2D test space
        XtestList = XtestSp.tolist()

        # Initial fit and prediction over X test space
        X0 = self.data.X.copy()
        pairs0 = self.data.pairs.copy()
        ranks0 = self.data.ranks.copy()
        fmap0 = self.f_MAP.copy()
        mu0, sigma0 = self.predict(XtestSp,return_std=True)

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

            # Select x_comp
            X = self.data.X.copy()
            if costFun == 'maxMean' or costFun == 'maxDiff':
                fmap = self.f_MAP.copy()
                x_comp = X[fmap.argmax()]
            elif costFun == 'minUnc':
                _,sigmap = self.predict(np.array(X),return_std=True)
                x_comp = X[sigmap.argmin()]
            elif costFun == 'minUncMax':
                _,sigmap = self.predict(np.array(X),return_std=True)
                x_comp = X[sigmap.argmax()]

            # Alternate outcome prediction, if required
            if opAlt == True:
                if out1ct == outRatio:
                    outcomePred = out2
                    out1ct = 0
                else:
                    outcomePred = out1
                    out1ct += 1

            # Test space grid stepping loop
            Xgrid = [x for x in XtestList if x not in X]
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

    XtestSp     = np.linspace(bounds[0,0], bounds[0,1], 12).reshape(-1,D)
    XtestSp     = np.vstack((np.array(ABOpt.data.X), XtestSp))
    xnN         = 4
    costFun     = 'maxDiff'
    outcomePred = 'determ'
    printStep   = True
    
    ABOpt.optXn_simple(XtestSp, xnN, costFun=costFun, outcomePred=outcomePred, printStep=printStep)
    
    #ABOpt.plot()
    #ABOpt.log_graph('graph')    
    
if __name__ == '__main__':
    test(D=1, M=20)
