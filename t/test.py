import numpy as np

import os
from time import sleep

# srun -p debug -A a117 -t 00:59:00 -s --pty bash
# module use /iopsstor/scratch/cscs/cgiulian/nvidia/hpc_sdk/modulefiles
# module load nvhpc-hpcx-cuda12
# source /iopsstor/scratch/cscs/cgiulian/venv/bin/activate
# cd /iopsstor/scratch/cscs/cgiulian/cusolvermp_tests/jax/
# python build/build.py build --wheels=jaxlib,jax-cuda-plugin,jax-cuda-pjrt
# uv pip install dist/*.whl
# python3 t/test.py

device_count = 4

n = 8
# nxn matrix
bs = 4 # size of each small block
BS = 8 # size of each big block

ndevpercol = BS // bs
n_big_blocks = n//BS
n_small_blocks = n//bs
assert n_big_blocks*bs*ndevpercol == n

os.environ['DEBUG_N'] = str(n)
os.environ['DEBUG_NB'] = str(n_big_blocks)
os.environ['DEBUG_LLD'] = str(bs * n_big_blocks)
os.environ['DEBUG_NROWDEV'] = str(ndevpercol)
os.environ['DEBUG_NCOLDEV'] = str(ndevpercol)

# A = np.random.uniform(size=(n,n))
# A = A+ A.T.conj() + np.eye(A.shape[0])*A.shape[0]
A = np.diag(np.arange(n).astype(float)+1)

# A = np.arange(n**2).reshape(n,n).astype(float)
A_orig = A

A = A.reshape(n_big_blocks,ndevpercol, bs, n_big_blocks, ndevpercol, bs)
A = A.transpose(1,4,0, 3,2,5)
A = A.reshape(ndevpercol*ndevpercol*n_big_blocks*n_big_blocks, bs, bs)

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from functools import partial


from jax._src.interpreters import mlir
from jax._src.lax.parallel import _replica_groups, ppermute_p, _get_channel
from jax._src.sharding_impls import SPMDAxisContext
from jax._src.lib.mlir.dialects import hlo
# hack ppermute to pass nd etc

def _ppermute_lowering2(ctx, x, *, axis_name, perm):

  replica_groups = _replica_groups(ctx.module_context.axis_env, axis_name, None)
  n_groups = len(replica_groups)
  assert n_groups == 1
  group_size = len(replica_groups[0])

  full_perm = np.array(perm).astype(np.int64)
  assert full_perm.shape[0] == group_size
  assert full_perm.shape[1] == 2

  axis_context = ctx.module_context.axis_context
  is_manual = (isinstance(axis_context, SPMDAxisContext) and axis_context.manual_axes)
  if is_manual:
    other_args = dict(channel_handle=hlo.ChannelHandle.get(_get_channel(ctx), mlir.DEVICE_TO_DEVICE_TYPE))
  else:
    other_args = {}


  return hlo.CollectivePermuteOp(x, mlir.dense_int_elements(full_perm), **other_args).results

mlir.register_lowering(ppermute_p, _ppermute_lowering2)

import numpy as np

from jax.sharding import Mesh, AxisType, set_mesh, reshard
from jax import P, smap
mesh = Mesh(jax.devices(), 'i', AxisType.Explicit)
set_mesh(mesh)

print(jax.devices(), flush=True)

assert jax.device_count() == device_count

try:
  L = np.linalg.cholesky(A_orig)
  print (L)
except np.linalg.LinAlgError as e:
  print(e)


# A = np.random.normal(size=(jax.device_count(), nn,nn))
A = reshard(A, P('i'))

def prnt(A):
    A = reshard(A, P())
    A = A.reshape(ndevpercol, ndevpercol, n_big_blocks, n_big_blocks, bs, bs).transpose(2,0,4,3,1,5).reshape(n,n)
    print(A, flush=True)
    return A

print('----', flush=True)

prnt(A)
sleep(0.2)

@partial(jax.jit, donate_argnums=0)
@partial(jax.smap, out_axes=0, axis_name='i')
def test(A):
    return jax.lax.ppermute(A, 'i', [(0,0),(1,1),(2,2),(3,3)])

print('----', flush=True)
B = test(A)
print('----', flush=True)
L2 = prnt(B)
print('----', flush=True)
print(np.allclose(L, L2))
