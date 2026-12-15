"""Eight output slots; pad is a serialization token, never a trajectory event."""
import copy
import math


def _validate(a):
    if not isinstance(a,dict) or set(a)!={'points','point_types'}:
        raise ValueError('Expected points and point_types')
    p,t=a['points'],a['point_types']
    if not isinstance(p,list) or not isinstance(t,list) or not 3<=len(p)<=8 or len(p)!=len(t):
        raise ValueError('Expected 3..8 real events; never truncate')
    if t[:2]!=['start','first_contact'] or t[-1]!='stop' or any(k not in ('cushion','ball_contact','turn') for k in t[2:-1]):
        raise ValueError('Invalid event sequence')
    for xy in p:
        if not isinstance(xy,list) or len(xy)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1000 for v in xy):
            raise ValueError('Invalid coordinate')


def pack(answer):
    _validate(answer)
    a=copy.deepcopy(answer); n=8-len(a['points'])
    a['points'] += [[0,0] for _ in range(n)]
    a['point_types'] += ['pad']*n
    return a


def unpack(answer):
    if not isinstance(answer,dict) or set(answer)!={'points','point_types'}:
        raise ValueError('Expected points and point_types')
    p,t=answer['points'],answer['point_types']
    if not isinstance(p,list) or not isinstance(t,list) or len(p)!=8 or len(t)!=8:
        raise ValueError('Expected exactly eight slots')
    n=t.index('pad') if 'pad' in t else 8
    if any(k!='pad' for k in t[n:]) or any(
        not isinstance(xy,list) or len(xy)!=2
        or any(type(v) not in (int,float) or v!=0 for v in xy)
        for xy in p[n:]
    ):
        raise ValueError('Padding must be a zero-valued suffix')
    a={'points':copy.deepcopy(p[:n]),'point_types':t[:n]}
    _validate(a)
    return a
