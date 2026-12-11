"""Conservative cell-frustum culling for the immutable living-room survey."""
import ctypes as ct
from pathlib import Path
import numpy as np


class SpatialOrder:
    def __init__(self, xyz):
        self.xyz = xyz
        size = .5
        grid, cell = np.unique(np.floor(xyz/size).astype('i'), axis=0, return_inverse=True)
        self.centers = np.ascontiguousarray((grid+.5)*size, dtype='f')
        self.radius = size/2
        self.starts = np.r_[0, np.flatnonzero(np.diff(cell))+1, len(xyz)].astype('i')
        self.cells = cell[self.starts[:-1]].astype('i')
        self.ids = np.empty(len(xyz),'I')
        self.keys = np.empty(len(xyz),'i')
        self.out = np.empty_like(self.ids)
        self.counts = np.empty(int(np.ceil(np.linalg.norm(np.ptp(xyz,axis=0))*200))+4,'i')
        lib = ct.CDLL(str(Path(__file__).with_name('libliving_order.so')))
        self.order = lib.living_order
        array = lambda dtype: np.ctypeslib.ndpointer(dtype, flags='C_CONTIGUOUS')
        f,i,u,b = map(array,('float32','int32','uint32','uint8'))
        self.order.argtypes = [f,i,i,ct.c_int,b,f,f,ct.c_float,ct.c_float,u,i,u,i,ct.c_int]
        self.order.restype = ct.c_int

    def indices(self, origin, rotation, tx, ty):
        r = np.ascontiguousarray(rotation,dtype='f')
        shift = origin.astype('f') @ r
        right,up,back = r.T
        front = -back
        planes = np.array([front,tx*front+right,tx*front-right,ty*front+up,ty*front-up])
        limits = np.array([.1,-.15,-.15,-.15,-.15])
        support = self.radius*np.abs(planes).sum(axis=1)
        visible = np.all((self.centers-origin) @ planes.T + support >= limits-1e-4,axis=1).astype('B')
        count = self.order(self.xyz,self.starts,self.cells,len(self.cells),visible,r,shift,
                           tx,ty,self.ids,self.keys,self.out,self.counts,len(self.counts))
        if count < 0:raise RuntimeError('Depth interval exceeds the survey bounds')
        return self.out[:count]
