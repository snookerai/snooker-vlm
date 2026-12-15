import copy
import unittest
from snooker_vlm.fixed8 import pack, unpack


def route(n):
    return {'points': [[i*10,i*20] for i in range(n)], 'point_types':['start','first_contact']+['cushion']*(n-3)+['stop']}


class FixedEightTests(unittest.TestCase):
    def test_roundtrip_preserves_events(self):
        for n in range(3,9):
            with self.subTest(n=n):
                a=route(n); before=copy.deepcopy(a); p=pack(a)
                self.assertEqual(len(p['points']),8)
                self.assertEqual(p['point_types'][n:],['pad']*(8-n))
                self.assertEqual(p['points'][n:],[[0,0]]*(8-n))
                self.assertEqual(unpack(p),before)
                self.assertEqual(a,before)

    def test_no_truncation(self):
        with self.assertRaises(ValueError):pack(route(9))

    def test_pad_requires_numeric_zero_not_boolean(self):
        a=pack(route(3))
        a['points'][4]=[False,False]
        with self.assertRaises(ValueError):unpack(a)

    def test_invalid_rejected(self):
        mutations=[lambda a:a['points'].__setitem__(4,[1,2]),
         lambda a:a['point_types'].__setitem__(4,'turn'),
         lambda a:a['points'].__setitem__(1,[float('nan'),1]),
         lambda a:a['point_types'].__setitem__(0,'pad'),
         lambda a:a['point_types'].__setitem__(2,'turn')]
        for mutate in mutations:
            a=pack(route(3));mutate(a)
            with self.assertRaises(ValueError):unpack(a)
