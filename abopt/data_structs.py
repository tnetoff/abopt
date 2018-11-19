import numpy as np

class ABData:
    '''
    Preference data structure.
    
    >>> data = ABData()
    >>> a, b = 3,5
    >>> r = 1
    >>> data[a,b] = r
    '''
    def __init__(self):
         self.X            = [] # List of unique instances
         self.pairs        = [] # List of pairs
         self.ranks        = [] # List of ranks
         self.ranked_pairs = [] # List of pairs, where first element is preferred
         self._bounds       = [] # Keep list of min/max on each dimension
         
    def __setitem__(self, key, value):
        r = np.array(value, copy=True).reshape(-1)

        # Have to cast a and b as np.arrays to reshape, and then as lists of lists to put in X
        a, b = [np.array(k, copy=True).reshape(len(r),-1).tolist() for k in key]

        for i in range(len(r)):
            self._add_instance(a[i])
            self._add_instance(b[i])

            self.pairs.append([self.X.index(a[i]), self.X.index(b[i])])
            self.ranks.append(r[i])

            if r[i] == 0:
                self.ranked_pairs.append([self.X.index(a[i]), self.X.index(b[i])])
            else:
                self.ranked_pairs.append([self.X.index(b[i]), self.X.index(a[i])])

    def _add_instance(self, x):
        if x not in self.X:
            self.X.append(x)
            
            while len(self.X[-1]) > len(self._bounds):
                self._bounds.append([np.inf, -np.inf])
            for j in range(len(self.X[-1])):
                self._bounds[j][0] = min(self._bounds[j][0], self.X[-1][j])
                self._bounds[j][1] = max(self._bounds[j][1], self.X[-1][j])

                
    def __iter__(self):
        self.iter_ind = -1
        return self

    def __next__(self):
        self.iter_ind += 1
        if self.iter_ind >= self.M:
            raise StopIteration
        return (self.X[self.pairs[self.iter_ind][0]],
                self.X[self.pairs[self.iter_ind][1]],
                self.ranks[self.iter_ind])

    def copy(self):
        '''
        Return a copy of self
        
        Returns
        -------
        copy : ABData object
            Copy data object
        '''
        
        copy = ABData()

        copy.X     = self.X[:]
        copy.pairs = self.pairs[:]
        copy.ranks = self.ranks[:]
        copy.ranked_pairs = self.ranked_pairs[:]

        return copy

    @property
    def N(self):
        return len(self.X)

    @property
    def M(self):
        return len(self.pairs)
    
    @property
    def D(self):
        return len(self.X[0])

    @property
    def bounds(self):
        return np.array(self._bounds)
def test():
    a = [0.5,1,2,3,4,5]
    b = [1,2,3,4,5,6]
    r = [1,1,1,0,0,0]

    datas = [ABData() for i in range(3)]

    for i in range(len(a)):
        datas[0][a[i],b[i]] = r[i]

    datas[1][a,b] = r

    datas[2] = datas[0].copy()
    
    for data in datas:
        for item in data:
            print(item)
        print(data.N, data.M, data.D)

    
if __name__ == '__main__':
    test()
