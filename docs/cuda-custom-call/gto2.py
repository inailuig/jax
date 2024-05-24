import jax
import jax.numpy as jnp
import numpy as np
from jax.lib import xla_client
from jax._src.lib.mlir import ir
from jaxlib.hlo_helpers import custom_call
from jax.interpreters import mlir

import gto

# XLA needs uppercase, "cuda" isn't recognized
XLA_PLATFORM = "CUDA"

# JAX needs lowercase, "CUDA" isn't recognized
JAX_PLATFORM = "cuda"

# 0 = original ("opaque"), 1 = FFI
XLA_CUSTOM_CALL_API_VERSION = 1

# version 4 accepts MLIR dictionaries in backend_config
STABLEHLO_CUSTOM_CALL_API_VERSION = 4

# register the XLA FFI binding pointer with XLA under the name "gto"
xla_client.register_custom_call_target(
    name="gto",
    fn=gto.registrations["gto"],
    platform=XLA_PLATFORM,
    api_version=XLA_CUSTOM_CALL_API_VERSION
)

gto_p = jax.core.Primitive("gto")
#def gto(a, b):
#    return gto_p.bind(a, b)

def _gto_abstract_eval(diag_fac, ao_loc, bas_pair2shls, bas_pair2locs, ncptype, atm, bas, env, strides, ao_offsets, bins_locs_ij,
                       bins_locs_kl, bins_floor_ij, bins_floor_kl, nbins_ij, nbins_kl, cp_ij_id, cp_kl_id, log_cutoff, omega):
    nao = atm.shape[1]
    return jax.core.ShapedArray((nao,)*4, jnp.float64)

gto_p.def_abstract_eval(_gto_abstract_eval)

def default_layouts(*shapes):
    return [tuple(range(len(shape) - 1, -1, -1)) for shape in shapes]

def _gto_lowering(ctx, diag_fac, ao_loc, bas_pair2shls, bas_pair2locs, ncptype, atm, bas, env, strides, ao_offsets, bins_locs_ij,
                       bins_locs_kl, bins_floor_ij, bins_floor_kl, nbins_ij, nbins_kl, cp_ij_id, cp_kl_id, log_cutoff, omega):

    operands = [diag_fac, ao_loc, bas_pair2shls, bas_pair2locs, ncptype, atm, bas, env, strides, ao_offsets, bins_locs_ij, bins_locs_kl, bins_floor_ij, bins_floor_kl, nbins_ij, nbins_kl, cp_ij_id, cp_kl_id, log_cutoff, omega]

    natm, nao = atm.type.shape
    nbas, _ = bas.type.shape

    result_shape = (nao,)*4
    result_layouts = default_layouts(result_shape)
    result_types = [ir.RankedTensorType.get(result_shape,  ir.F64Type.get())]

    operand_shapes = [x.type.shape for x in operands]
    operand_layouts = default_layouts(*operand_shapes)

    s32 = ir.IntegerType.get_signed(32)
    backend_config=dict(natm=ir.IntegerAttr.get(s32, natm), nbas=ir.IntegerAttr.get(s32, nbas), nao=ir.IntegerAttr.get(s32, nao))


    return custom_call(
            "gto",
            api_version=STABLEHLO_CUSTOM_CALL_API_VERSION,
            result_types=result_types,
            operands=operands,
            backend_config= backend_config,
            operand_layouts= operand_layouts,
            result_layouts= result_layouts,
        ).results


mlir.register_lowering(gto_p, _gto_lowering, platform=JAX_PLATFORM)

