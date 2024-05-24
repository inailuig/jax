from example import *
from gto2 import *
args = prep_args(mol)
jax.jit(gto_p.bind)(*args)
