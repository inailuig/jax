from pyscf import gto
import numpy as np
from pyscf.scf._vhf import VHFOpt

basis= 'sto-3g'
bond_length = 3.015*2

bond_length_au = bond_length / 0.529177249
multiplicity = 1
#geometry = [("Li", (0.0, 0.0, -bond_length / 2)), ("H", (0.0, 0.0, bond_length / 2))]
geometry_au = [
    ("Li", (0.0, 0.0, -bond_length_au / 2)),
    ("H", (0.0, 0.0, bond_length_au / 2)),
]

mol = gto.M(atom=geometry_au, basis=basis, unit="AU")
print("nao:", mol.nao, "nelectron:", mol.nelectron)


def _make_s_index_offsets(log_q, nbins=10, cutoff=1e-12):
    '''Divides the shell pairs to "nbins" collections down to "cutoff"'''
    scale = nbins / np.log(min(cutoff, .1))
    s_index = np.floor(scale * log_q).astype(np.int32)
    bins = np.bincount(s_index)
    if bins.size < nbins:
        bins = np.append(bins, np.zeros(nbins-bins.size, dtype=np.int32))
    else:
        bins = bins[:nbins]
    assert bins.max() < 65536 * 8
    return np.append(0, np.cumsum(bins)).astype(np.int32)

def _make_s_index(log_q, nbins=10, cutoff=1e-12):
    '''Divides the shell pairs to "nbins" collections down to "cutoff"'''
    scale = nbins / np.log(min(cutoff, .1))
    s_index = np.floor(scale * log_q).astype(np.int32)
    bins_floor = np.arange(nbins) / scale
    return s_index, bins_floor

def _make_bins(s_index, nbins=10):
    bins = np.bincount(s_index)
    if bins.size < nbins:
        bins = np.append(bins, np.zeros(nbins-bins.size, dtype=np.int32))
    else:
        bins = bins[:nbins]
    assert bins.max() < 65536 * 8
    return np.append(0, np.cumsum(bins)).astype(np.int32)

direct_scf_tol = 1e-13


def compute_stuff(mol, cutoff=1e-13):
    intor = 'int2e_sph'
    qcondname = 'CVHFsetnr_direct_scf'

    l_ctrs = mol._bas[:,[gto.ANG_OF, gto.NPRIM_OF]]
    uniq_l_ctr, _, inv_idx, l_ctr_counts = np.unique(l_ctrs, return_index=True, return_inverse=True, return_counts=True, axis=0)

    sorted_idx = np.argsort(inv_idx, kind='stable').astype(np.int32)
    # Sort contraction coefficients before updating self.mol
    ao_loc = mol.ao_loc_nr(cart=True)
    nao = ao_loc[-1]
    # Some addressing problems in GPU kernel code
    assert nao < 32768
    ao_idx = np.array_split(np.arange(nao), ao_loc[1:-1])
    ao_idx = np.hstack([ao_idx[i] for i in sorted_idx])
    # Sort basis inplace
    mol._bas = mol._bas[sorted_idx]

    BINSIZE=128


    vhfopt = VHFOpt(mol, intor=intor, qcondname=qcondname)
    q_cond = vhfopt.get_q_cond()

    lmax = uniq_l_ctr[:,0].max()
    nbas_by_l = [l_ctr_counts[uniq_l_ctr[:,0]==l].sum() for l in range(lmax+1)]
    l_slices = np.append(0, np.cumsum(nbas_by_l))

    log_qs = []
    pair2bra = []
    pair2ket = []
    bins = []
    bins_floor = []
    l_ctr_offsets = np.append(0, np.cumsum(l_ctr_counts))
    for i, (p0, p1) in enumerate(zip(l_ctr_offsets[:-1], l_ctr_offsets[1:])):
        for q0, q1 in zip(l_ctr_offsets[:i], l_ctr_offsets[1:i+1]):
            q_sub = q_cond[p0:p1,q0:q1]
            idx = np.argwhere(q_sub > cutoff)
            q_sub = q_sub[idx[:,0], idx[:,1]]
            log_q = np.log(q_sub)
            log_q[log_q > 0] = 0
            nbins = (len(log_q) + BINSIZE)//BINSIZE
            s_index, bin_floor = _make_s_index(log_q, nbins=nbins, cutoff=cutoff)

            ishs = idx[:,0]
            jshs = idx[:,1]
            idx = np.lexsort((ishs, jshs, s_index), axis=-1)
            ishs = ishs[idx]
            jshs = jshs[idx]
            s_index = s_index[idx]

            ishs += p0
            jshs += q0
            pair2bra.append(ishs)
            pair2ket.append(jshs)
            bins.append(_make_bins(s_index, nbins=nbins))
            bins_floor.append(bin_floor)
            log_qs.append(log_q[idx])

        q_sub = q_cond[p0:p1,p0:p1]
        idx = np.argwhere(q_sub > cutoff)

        # Drop the shell pairs in the upper triangle for diagonal blocks
        mask = idx[:,0] >= idx[:,1]
        idx = idx[mask,:]

        q_sub = q_sub[idx[:,0], idx[:,1]]
        log_q = np.log(q_sub)
        log_q[log_q > 0] = 0
        nbins = (len(log_q) + BINSIZE)//BINSIZE
        s_index, bin_floor = _make_s_index(log_q, nbins=nbins, cutoff=cutoff)
        ishs = idx[:,0]
        jshs = idx[:,1]
        idx = np.lexsort((ishs, jshs, s_index), axis=-1)
        ishs = ishs[idx]
        jshs = jshs[idx]
        s_index = s_index[idx]

        ishs += p0
        jshs += p0
        pair2bra.append(ishs)
        pair2ket.append(jshs)
        bins.append(_make_bins(s_index, nbins=nbins))
        bins_floor.append(bin_floor)
        log_qs.append(log_q[idx])


    bas_pair2shls = np.hstack(pair2bra + pair2ket).astype(np.int32).reshape(2,-1)
    bas_pairs_locs = np.append(0, np.cumsum([x.size for x in pair2bra])).astype(np.int32)
    ncptype = np.array(len(log_qs), dtype=np.int32)

    return bas_pair2shls, bas_pairs_locs, ncptype, log_qs, bins, bins_floor


def prep_args(mol, bpcache_ptr_addr):
    bas_pair2shls, bas_pairs_locs, ncptype, log_qs, bins, bins_floor= compute_stuff(mol)

    diag_fac = scale_shellpair_diag = 1.  # diag_fac
    ao_loc = mol.ao_loc_nr(cart=True)

    atm = mol._atm   # natm x nao
    natm = int(mol.natm) # = atm.shape[0]
    bas = mol._bas
    nbas = int(mol.nbas) # = nbas.shape[0]
    env = mol._env

    nao = int(mol.nao)
    strides = np.array([1, nao, nao*nao, nao*nao*nao], dtype=np.int32)
    ao_offsets = np.array([0, 0, 0, 0], dtype=np.int32)

    cp_ij_id = np.array(1).astype(np.int32)
    log_q_ij = log_qs[cp_ij_id]

    cp_kl_id = np.array(2).astype(np.int32)
    log_q_kl = log_qs[cp_kl_id]

    bins_locs_ij = bins[cp_ij_id].astype(np.int32)
    bins_locs_kl = bins[cp_kl_id].astype(np.int32)
    nbins_locs_ij = np.array(len(bins_locs_ij) - 1, dtype=np.int32)
    nbins_locs_kl = np.array(len(bins_locs_kl) - 1, dtype=np.int32)
    bins_floor_ij = bins_floor[cp_ij_id].astype(np.float64)
    bins_floor_kl = bins_floor[cp_kl_id].astype(np.float64)
    log_cutoff = np.log(direct_scf_tol).astype(np.float64)

    omega = np.array(0.0, dtype=np.float64)

    #return diag_fac, ao_loc, bas_pair2shls, bas_pairs_locs, ncptype, atm, bas, env, strides, ao_offsets, bins_locs_ij, bins_locs_kl, bins_floor_ij, bins_floor_kl, nbins_locs_ij, nbins_locs_kl, cp_ij_id, cp_kl_id, log_cutoff, omega
    kwargs = dict(natm=natm, nao=nao, nbas=nbas)
    args = bpcache_ptr_addr, strides, ao_offsets, bins_locs_ij, bins_locs_kl, bins_floor_ij, bins_floor_kl, nbins_locs_ij, nbins_locs_kl, cp_ij_id, cp_kl_id, log_cutoff, omega
    return args, kwargs




import ctypes
from gpu4pyscf.lib.cupy_helper import load_library
libgvhf = load_library('libgvhf')

class BasisProdCache(ctypes.Structure):
    pass

bpcache = ctypes.POINTER(BasisProdCache)()
scale_shellpair_diag = 1.

bas_pair2shls, bas_pairs_locs, ncptype, *_ = compute_stuff(mol)
ao_loc = mol.ao_loc_nr(cart=True)

libgvhf.GINTinit_basis_prod(
    ctypes.byref(bpcache), ctypes.c_double(scale_shellpair_diag),
    ao_loc.ctypes.data_as(ctypes.c_void_p),
    bas_pair2shls.ctypes.data_as(ctypes.c_void_p),
    bas_pairs_locs.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(ncptype),
    mol._atm.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.natm),
    mol._bas.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mol.nbas),
    mol._env.ctypes.data_as(ctypes.c_void_p))


bpcache_ptr_addr = np.array(ctypes.addressof(bpcache.contents), dtype=np.uint64)
print('PY bpcache_ptr_addr', hex(bpcache_ptr_addr))


args, kwargs = prep_args(mol, bpcache_ptr_addr)


bpcache_ptr_addr, strides, ao_offsets, bins_locs_ij, bins_locs_kl, bins_floor_ij, bins_floor_kl, nbins_locs_ij, nbins_locs_kl, cp_ij_id, cp_kl_id, log_cutoff, omega = args

print('PY log_cutoff ', log_cutoff)
print('PY omega', omega)
print('PY nbins_locs_ij', nbins_locs_ij)
print('PY nbins_locs_kl', nbins_locs_kl)

print('PY cp_ij_id', cp_ij_id)
print('PY cp_kl_id', cp_kl_id)

