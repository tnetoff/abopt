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
        a, b = key
        try:    a = list(a)
        except: a = [a]
        try:    b = list(b)
        except: b = [b]
    
        r = value

        # Add new unique items to list of instances
        if a not in self.X:
            self.X.append(a)
        if b not in self.X:
            self.X.append(b)

        self.pairs.append([self.X.index(a), self.X.index(b)])
        self.ranks.append(r)

    def __iter__(self):
        self.iter_ind = -1
        return self

    def __next__(self):
        self.iter_ind += 1
        if self.iter_ind >= self.M-1:
            raise StopIteration
        return (self.X[self.pairs[self.iter_ind][0]],
                self.X[self.pairs[self.iter_ind][1]],
                self.ranks[self.iter_ind])
    
    @property
    def N(self):
        return len(self.X)

    @property
    def M(self):
        return len(self.pairs)
    
    @property
    def D(self):
        return len(self.X[0])
    
def test():
    a = [0.5,1,2,3,4,5]
    b = [1,2,3,4,5,6]
    r = [1,1,1,0,0,0]

    data = ABData()
    for i in range(len(a)):
        data[a[i],b[i]] = r[i]

    for item in data:
        print(item)
    print(data.N, data.M, data.D)
    import ipdb; ipdb.set_trace()
    
if __name__ == '__main__':
    test()
