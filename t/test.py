import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from functools import partial

import numpy as np

from jax.sharding import Mesh, AxisType, set_mesh, reshard
from jax import P, smap
mesh = Mesh(jax.devices(), 'i', AxisType.Explicit)
set_mesh(mesh)

print(jax.devices())

nn = 2

A = jnp.diag(1+jnp.arange(nn*jax.device_count()//2, dtype=float)).reshape(jax.device_count()//2, nn, jax.device_count()//2, nn).transpose(0,2,1,3).reshape(-1, nn,nn)
# A = np.random.normal(size=(jax.device_count(), nn,nn))
A = reshard(A, P('i'))

def prnt(A):
    A = reshard(A, P())
    A = A.reshape(jax.device_count()//2, jax.device_count()//2, nn, nn).transpose(0,2,1,3).reshape(nn*jax.device_count()//2, nn*jax.device_count()//2)
    print(A)


prnt(A)

@partial(jax.jit, donate_argnums=0)
@partial(jax.smap, out_axes=0, axis_name='i')
def test(A):
    return jax.lax.ppermute(A, 'i', [(0,3),(1,2),(2,1),(3,0)])

print('----')
B = test(A)
prnt(B)
print('----')
# prnt(A)
# print('----')
# print('----')
# print(B)

