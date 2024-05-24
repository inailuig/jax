#include <xla/ffi/api/c_api.h>
#include <xla/ffi/api/api.h>
#include <xla/ffi/api/ffi.h>

#include <pybind11/pybind11.h>

#include "gint/gint.h"

extern "C"{
void GINTinit_basis_prod(BasisProdCache **pbp, double diag_fac, int *ao_loc,
                         int *bas_pair2shls, int *bas_pairs_locs, int ncptype,
                         int *atm, int natm, int *bas, int nbas, double *env);

int GINTfill_int2e(cudaStream_t stream, BasisProdCache *bpcache, double *eri, int nao,
                   int *strides, int *ao_offsets,
                   int *bins_locs_ij, int *bins_locs_kl,
                   double *bins_floor_ij, double *bins_floor_kl,
                   int nbins_ij, int nbins_kl,
                   int cp_ij_id, int cp_kl_id, double log_cutoff, double omega);

__host__ void GINTdel_basis_prod(BasisProdCache **pbp);
}



// host wrapper function that launches the kernel with hardcoded grid/block size
void LaunchMulKernel(cudaStream_t stream, double* diag_fac_gpu_ptr, int *ao_loc, int *bas_pair2shls, int *bas_pairs_locs, int* ncptype_gpu_ptr, int *atm, int natm, int *bas, int nbas, double *env, int nao, int *strides, int *ao_offsets, int *bins_locs_ij,
                     int *bins_locs_kl, double *bins_floor_ij, double *bins_floor_kl, int* nbins_ij_gpu_ptr, int* nbins_kl_gpu_ptr, int* cp_ij_id_gpu_ptr, int* cp_kl_id_gpu_ptr, double* log_cutoff_gpu_ptr, double* omega_gpu_ptr, double *eri){
  double diag_fac, log_cutoff, omega;
  int ncptype, nbins_ij, nbins_kl, cp_ij_id, cp_kl_id;
  cudaMemcpy(&diag_fac, diag_fac_gpu_ptr, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&log_cutoff, log_cutoff_gpu_ptr, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&omega, omega_gpu_ptr, sizeof(double), cudaMemcpyDeviceToHost);

  cudaMemcpy(&ncptype, ncptype_gpu_ptr, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&nbins_ij, nbins_ij_gpu_ptr, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&nbins_kl, nbins_kl_gpu_ptr, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&cp_ij_id, cp_ij_id_gpu_ptr, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&cp_kl_id, cp_kl_id_gpu_ptr, sizeof(int), cudaMemcpyDeviceToHost);

  BasisProdCache *bpcache;
  GINTinit_basis_prod(&bpcache, diag_fac, ao_loc, bas_pair2shls, bas_pairs_locs, ncptype, atm, natm, bas, nbas, env);
//  GINTfill_int2e(stream, bpcache, eri, nao, strides, ao_offsets, bins_locs_ij, bins_locs_kl, bins_floor_ij, bins_floor_kl, nbins_ij, nbins_kl, cp_ij_id, cp_kl_id, log_cutoff, omega);
  GINTdel_basis_prod(&bpcache);

}

namespace ffi = xla::ffi;

// XLA FFI binding wrapper around our host launcher function
XLA_FFI_Error *Mul(XLA_FFI_CallFrame *call_frame) {
  static const auto *kImpl =
      ffi::Ffi::Bind()
          .Ctx<ffi::PlatformStream<cudaStream_t>>()
          .Arg<ffi::Buffer<ffi::DataType::F64>>() // diag_fac
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // ao_loc
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // bas_pair2shls
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // bas_pairs_locs
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // ncptype
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // atm
          .Attr<int32_t>("natm")
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // bas
          .Attr<int32_t>("nbas")
          .Arg<ffi::Buffer<ffi::DataType::F64>>() // env
          .Attr<int32_t>("nao")
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // strides
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // ao_offsets
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // bins_locs_ij
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // bins_locs_kl
          .Arg<ffi::Buffer<ffi::DataType::F64>>() // bins_floor_ij
          .Arg<ffi::Buffer<ffi::DataType::F64>>() // bins_floor_kl
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // nbins_ij
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // nbins_kl
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // cp_ij_id
          .Arg<ffi::Buffer<ffi::DataType::S32>>() // cp_kl_id
          .Arg<ffi::Buffer<ffi::DataType::F64>>() // log_cutoff
          .Arg<ffi::Buffer<ffi::DataType::F64>>() // omega
          .Ret<ffi::Buffer<ffi::DataType::F64>>() // eri
          .To([](cudaStream_t stream,
                 ffi::Buffer<ffi::DataType::F64> diag_fac,
                 ffi::Buffer<ffi::DataType::S32> ao_loc,
                 ffi::Buffer<ffi::DataType::S32> bas_pair2shls,
                 ffi::Buffer<ffi::DataType::S32> bas_pairs_locs,
                 ffi::Buffer<ffi::DataType::S32> ncptype,
                 ffi::Buffer<ffi::DataType::S32> atm,
                 int32_t natm,
                 ffi::Buffer<ffi::DataType::S32> bas,
                 int32_t nbas,
                 ffi::Buffer<ffi::DataType::F64> env,
                 int32_t nao,
                 ffi::Buffer<ffi::DataType::S32> strides,
                 ffi::Buffer<ffi::DataType::S32> ao_offsets,
                 ffi::Buffer<ffi::DataType::S32> bins_locs_ij,
                 ffi::Buffer<ffi::DataType::S32> bins_locs_kl,
                 ffi::Buffer<ffi::DataType::F64> bins_floor_ij,
                 ffi::Buffer<ffi::DataType::F64> bins_floor_kl,
                 ffi::Buffer<ffi::DataType::S32> nbins_ij,
                 ffi::Buffer<ffi::DataType::S32> nbins_kl,
                 ffi::Buffer<ffi::DataType::S32> cp_ij_id,
                 ffi::Buffer<ffi::DataType::S32> cp_kl_id,
                 ffi::Buffer<ffi::DataType::F64> log_cutoff,
                 ffi::Buffer<ffi::DataType::F64> omega,
                 ffi::Result<ffi::Buffer<ffi::DataType::F64>> eri) -> ffi::Error {
            LaunchMulKernel(stream, diag_fac.data, ao_loc.data, bas_pair2shls.data, bas_pairs_locs.data, ncptype.data, atm.data, natm, bas.data, nbas, env.data, nao, strides.data, ao_offsets.data, bins_locs_ij.data, bins_locs_kl.data, bins_floor_ij.data, bins_floor_kl.data, nbins_ij.data, nbins_kl.data, cp_ij_id.data, cp_kl_id.data, log_cutoff.data, omega.data, eri->data);
            return ffi::Error::Success();
      }).release();
  return kImpl->Call(call_frame);
}

// Python module that exposes a pointer to the XLA FFI wrapper function
// pybind11 has explicit NVCC support, nanobind doesn't and fails at link time
// A simpler (smaller?) implementation might skip adding Python bindings
// altogether and instead build a capsule on the Python side using ctypes. A
// convenience function to do that could be upstreamed to JAX.
PYBIND11_MODULE(gto, m) {
  pybind11::dict dict;
  dict["gto"] = pybind11::capsule((void *)Mul, "xla._CUSTOM_CALL_TARGET");
  m.attr("registrations") = dict;
}
