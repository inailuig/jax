from example import *



from gpu4pyscf.lib.cupy_helper import load_library

#libgint = load_library('libgint')

libgint = np.ctypeslib.load_library('libgint', './')

import cupy
import ctypes
stream = cupy.cuda.get_current_stream()


norb=nao = int(mol.nao)
int4c = cupy.zeros([nao, nao, nao, nao], order='F')

err = libgint.GINTfill_int2e(
                ctypes.cast(stream.ptr, ctypes.c_void_p),
                bpcache,
                ctypes.cast(int4c.data.ptr, ctypes.c_void_p),
                ctypes.c_int(norb),
                strides.ctypes.data_as(ctypes.c_void_p),
                ao_offsets.ctypes.data_as(ctypes.c_void_p),
                bins_locs_ij.ctypes.data_as(ctypes.c_void_p),
                bins_locs_kl.ctypes.data_as(ctypes.c_void_p),
                bins_floor_ij.ctypes.data_as(ctypes.c_void_p),
                bins_floor_kl.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_int(nbins_locs_ij),
                ctypes.c_int(nbins_locs_kl),
                ctypes.c_int(cp_ij_id),
                ctypes.c_int(cp_kl_id),
                ctypes.c_double(log_cutoff),
                ctypes.c_double(omega))

print(err)
