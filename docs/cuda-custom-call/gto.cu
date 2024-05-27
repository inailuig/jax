#include <xla/ffi/api/c_api.h>
#include <xla/ffi/api/api.h>
#include <xla/ffi/api/ffi.h>

#include <pybind11/pybind11.h>


#include "cint2e.cuh"
#include "gint/gint.h"

#include <iostream>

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
void LaunchMulKernel(cudaStream_t stream, uint64_t* bpcache_ptr_addr, int nao, int *strides_gpu_ptr, int *ao_offsets_gpu_ptr, int *bins_locs_ij_gpu_ptr,
                     int *bins_locs_kl_gpu_ptr, double *bins_floor_ij_gpu_ptr, double *bins_floor_kl_gpu_ptr, int* nbins_ij_gpu_ptr, int* nbins_kl_gpu_ptr, int* cp_ij_id_gpu_ptr, int* cp_kl_id_gpu_ptr, double* log_cutoff_gpu_ptr, double* omega_gpu_ptr, double *eri){
  BasisProdCache *bpcache;
  std::cout << "test" << std::endl;
  cudaMemcpy(&bpcache, bpcache_ptr_addr, sizeof(uint64_t), cudaMemcpyDeviceToHost);
  std::cout << bpcache <<" is the address of the variable." << std::endl;
  std::cout << "bpcache attrs" <<bpcache->nbas << " " << bpcache->ncptype  << std::endl;


  double log_cutoff, omega;
  int nbins_ij, nbins_kl, cp_ij_id, cp_kl_id;
  cudaMemcpy(&log_cutoff, log_cutoff_gpu_ptr, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&omega, omega_gpu_ptr, sizeof(double), cudaMemcpyDeviceToHost);

  cudaMemcpy(&nbins_ij, nbins_ij_gpu_ptr, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&nbins_kl, nbins_kl_gpu_ptr, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&cp_ij_id, cp_ij_id_gpu_ptr, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&cp_kl_id, cp_kl_id_gpu_ptr, sizeof(int), cudaMemcpyDeviceToHost);


  int strides[4];
  int ao_offsets[4];

  cudaMemcpy(strides, strides_gpu_ptr, 4*sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(ao_offsets, ao_offsets_gpu_ptr, 4*sizeof(int), cudaMemcpyDeviceToHost);


  int* bins_locs_ij = new int[nbins_ij+1];
  int* bins_locs_kl = new int[nbins_kl+1];
  double* bins_floor_ij = new double[nbins_ij];
  double* bins_floor_kl = new double[nbins_kl];

  cudaMemcpy(bins_locs_ij, bins_locs_ij_gpu_ptr, (nbins_ij+1)*sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(bins_locs_kl, bins_locs_kl_gpu_ptr, (nbins_kl+1)*sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(bins_floor_ij, bins_floor_ij_gpu_ptr, nbins_ij*sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(bins_floor_kl, bins_floor_kl_gpu_ptr, nbins_kl*sizeof(double), cudaMemcpyDeviceToHost);


  std::cout << "log_cutoff: "<< log_cutoff << std::endl;
  std::cout << "omega: "<< omega << std::endl;

  std::cout << "nbins_ij: "<< nbins_ij << std::endl;
  std::cout << "nbins_kl: "<< nbins_kl << std::endl;
  std::cout << "cp_ij_id: "<< cp_ij_id << std::endl;
  std::cout << "cp_kl_id: "<< cp_kl_id << std::endl;

  std::cout << "nao: " << nao << std::endl;


   std::cout << "bins_locs_ij: " << bins_locs_ij[0] << " "<< bins_locs_ij[1] << std::endl;
   std::cout << "bins_locs_kl: " << bins_locs_kl[0] << " "<< bins_locs_kl[1] << std::endl;

  GINTfill_int2e(stream, bpcache, eri, nao, strides, ao_offsets, bins_locs_ij, bins_locs_kl, bins_floor_ij, bins_floor_kl, nbins_ij, nbins_kl, cp_ij_id, cp_kl_id, log_cutoff, omega);

  delete bins_locs_ij;
  delete bins_locs_kl;
  delete bins_floor_ij;
  delete bins_floor_kl;

}

namespace ffi = xla::ffi;

// XLA FFI binding wrapper around our host launcher function
XLA_FFI_Error *Mul(XLA_FFI_CallFrame *call_frame) {
  static const auto *kImpl =
      ffi::Ffi::Bind()
          .Ctx<ffi::PlatformStream<cudaStream_t>>()
          .Arg<ffi::Buffer<ffi::DataType::U64>>() // bpcache_ptr_addr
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
          .Attr<int32_t>("nao")
          .Ret<ffi::Buffer<ffi::DataType::F64>>() // eri
          .To([](cudaStream_t stream,
                 ffi::Buffer<ffi::DataType::U64> bpcache_ptr_addr,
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
                 int32_t nao,
                 ffi::Result<ffi::Buffer<ffi::DataType::F64>> eri) -> ffi::Error {
            LaunchMulKernel(stream, bpcache_ptr_addr.data, nao, strides.data, ao_offsets.data, bins_locs_ij.data, bins_locs_kl.data, bins_floor_ij.data, bins_floor_kl.data, nbins_ij.data, nbins_kl.data, cp_ij_id.data, cp_kl_id.data, log_cutoff.data, omega.data, eri->data);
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
