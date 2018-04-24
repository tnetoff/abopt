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

        self.sigma = 1
    
        self.tf = {}             # Tensorflow Variables

        self.graph = tf.Graph()
        with self.graph.as_default():
            self.kernel = kernels.RBF(dtype=self.tf_dtype) * kernels.Constant(1,dtype=self.tf_dtype)
            self._define_graph()
        
    def _define_graph(self):
        '''
        Defines the computational graph
        '''
        # Create Placeholders
        #--------------------
        self.tf['X']      = tf.placeholder(self.tf_dtype, [None, self.D])
        self.tf['X_pred'] = tf.placeholder(self.tf_dtype, [None, self.D])
        self.tf['fMAP']   = tf.placeholder(self.tf_dtype, [None, 1])
        self.tf['a']      = tf.placeholder(tf.int32, [None])
        self.tf['b']      = tf.placeholder(tf.int32, [None])

        # Create Variables
        #-----------------
        self.tf['f'] = tf.Variable(tf.zeros([tf.shape(self.tf['X'])[0], 1], dtype=self.tf_dtype) , validate_shape=False)

        # Define the graph
        #-----------------
        Kinv = tf.matrix_inverse(self.kernel(self.tf['X']))

        log_prior = tf.log(tf.exp(-1./2 * tf.matmul(self.tf['f'], tf.matmul(Kinv, self.tf['f']), transpose_a=True)))

        df = tf.gather(self.tf['f'], self.tf['a']) - tf.gather(self.tf['f'], self.tf['b'])
        log_liklihood = tf.reduce_sum(tf.log(self._CDF(df/(np.sqrt(2) * self.sigma))))

        self.tf['log_posterior'] = log_prior + log_liklihood

        # Define Newton-Raphson variables
        #--------------------------------
        H = tf.hessians(-1 * self.tf['log_posterior'], self.tf['f'])
        H = tf.reshape(H, [tf.shape(self.tf['f'])[0],tf.shape(self.tf['f'])[0]])
        Hinv = tf.matrix_inverse(H)
        grad = tf.reshape(tf.gradients(-1 * self.tf['log_posterior'], self.tf['f'])[0], (-1,1))
        self.tf['new_f'] = self.tf['f'].assign(self.tf['f'] - tf.matmul(Hinv, grad))

        # Define prediction variables
        #------------------------------------------
        k_Xx = self.kernel(self.tf['X'], self.tf['X_pred'])  # Big X - observations
        k_xx = self.kernel(self.tf['X_pred'])                # Little x - query points
        S = tf.matmul(Kinv, tf.matrix_solve_ls(H, Kinv)) - Kinv

        self.tf['mu_pred'] = tf.reshape(tf.matmul(k_Xx, tf.matmul(Kinv, self.tf['fMAP']), transpose_a=True), [-1])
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
                _, loss = sess.run([self.tf['new_f'], -1*self.tf['log_posterior']], feed_dict=feed_dict)
                counter += 1
                if (loss == 0) or abs((prev_loss - loss)/loss) < tol:
                    converged = True
                prev_loss = loss
                #print('Iter : {} loss : {}'.format(counter, loss[0,0]))

            self.fMAP = sess.run(self.tf['f'])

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
        feed_dict={self.tf['X']      : self.data.X,
                   self.tf['X_pred'] : X,
                   self.tf['a']      : a,
                   self.tf['b']      : b,
                   self.tf['fMAP']    : self.fMAP}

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


def speed_test():
    init, fit, pred = [], [], []
    for i in range(10):
        a,b,c = test()
        init.append(a)
        fit.append(b)
        pred.append(c)
        
    print(('Init : {:0.2f} +- {:0.3f}\nFit  : {:0.2f} +- {:0.3f}\nPred : {:0.2f} +- {:0.3f}').format(np.mean(init),
                                                                                                     np.std(init),
                                                                                                     np.mean(fit),
                                                                                                     np.std(fit),
                                                                                                     np.mean(pred),
                                                                                                     np.std(pred)))
    
def test():
    from datetime import datetime

    bounds = np.array([0.,4.],dtype=np.float64)

    t0 = datetime.now()
    ABOpt = ABOptimizer(bounds)
    t_init = (datetime.now() - t0).total_seconds()
    
    a = [0,1,2,3]
    b = [1,2,3,4]
    r = [1,1,0,0]
    
    for i in range(len(a)):
        ABOpt.observe(a[i],b[i],r[i])

    t0 = datetime.now()
    ABOpt.fit()
    t_fit = (datetime.now() - t0).total_seconds()
    
    t0 = datetime.now()
    ABOpt.plot()
    t_pred = (datetime.now() - t0).total_seconds()

    #writer = tf.summary.FileWriter("tf.log", graph=tf.get_default_graph())
    return t_init, t_fit, t_pred


if __name__ == '__main__':
    test()
