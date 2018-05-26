import unittest
import numpy as np
from ABOpt.data_structs import ABData

class TestABData(unittest.TestCase):
    def test_1D(self):
        a = [0.5,1,2,3,4,5]
        b = [1,2,3,4,5,6]
        r = [1,1,1,0,0,0]

        X = np.array([[0.5], [1], [2], [3], [4], [5], [6]])
        pairs = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]]
        
        datas = [ABData(), ABData()]

        for i in range(len(r)):
            datas[0][a[i],b[i]] = r[i]
        datas[1][a,b] = r

        for data in datas:
            self.assertEqual(data.D, 1)
            self.assertEqual(data.N, 7)
            self.assertEqual(data.M, 6)
            self.assertEqual(data.ranks, r)
            self.assertEqual(data.pairs, pairs)
            self.assertTrue(np.all(np.array(data.X) == X))

    def test_2D(self):
        a = [[0.5, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]]
        b = [[1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0]]
        r = [1,1,1,0,0,0]

        X = np.array([[0.5, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0]])
        pairs = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]]
        
        datas = [ABData(), ABData()]

        for i in range(len(r)):
            datas[0][a[i],b[i]] = r[i]
        datas[1][a,b] = r

        for data in datas:
            self.assertEqual(data.D, 2)
            self.assertEqual(data.N, 7)
            self.assertEqual(data.M, 6)
            self.assertEqual(data.ranks, r)
            self.assertEqual(data.pairs, pairs)
            self.assertTrue(np.all(np.array(data.X) == X))

    def test_copy(self):
        a = [0.5,1,2,3,4,5]
        b = [1,2,3,4,5,6]
        r = [1,1,1,0,0,0]

        data = ABData()
        data[a,b] = r

        dup = data
        copy = data.copy()

        copy[9,10] = 0

        self.assertFalse(data.N == copy.N)
        self.assertFalse(data.M == copy.M)
            
if __name__ == '__main__':
    unittest.main()
