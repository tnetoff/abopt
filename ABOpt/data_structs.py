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
        self.X = [] # List of unique instances
        self.pairs = [] # List of pairs
        self.ranks = [] # List of ranks
        
    def __setitem__(self, key, value):
        r = np.array(value, copy=True).reshape(-1)

        # Have to cast a and b as np.arrays to reshape, and then as lists of lists to put in X
        a, b = [np.array(k, copy=True).reshape(len(r),-1).tolist() for k in key]
        

        for i in range(len(r)):
            if a[i] not in self.X:
                self.X.append(a[i])
            if b[i] not in self.X:
                self.X.append(b[i])

            self.pairs.append([self.X.index(a[i]), self.X.index(b[i])])
            self.ranks.append(r[i])
            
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
    def ranked_pairs(self):
        ranked_pairs = np.zeros_like(self.pairs)
        ranked_pairs = []
        
        for i in range(self.M):
            if self.ranks[i] == 0:
                ranked_pairs.append(self.pairs[i])
            else:
                ranked_pairs.append(self.pairs[i][::-1])

        return ranked_pairs
                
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
