from example import *
from gto2 import *

print('blij', args[3], args[4])

eri = jax.jit(gto_p.bind, static_argnames=('nao'))(*args, nao=int(mol.nao))
jax.block_until_ready(eri)
print(eri[0,0,0,0])
