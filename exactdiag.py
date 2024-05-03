from openfermion.ops import FermionOperator
from openfermion.utils import hermitian_conjugated
from openfermion.linalg import get_sparse_operator
import scipy
import numpy as np
from opt_einsum import contract as einsum

def get_Hmat(h1spin,h2spin):
    n = h1spin.shape[0]
    assert(h1spin.shape == (n,n))
    assert(h2spin.shape == (n,n,n,n))
    H_operator = FermionOperator()
    # [i|h|j]i^+j
    for i in range(n):
        for j in range(n):
            fermion_operator = FermionOperator(str(i)+'^ '+str(j), h1spin[i,j])
            H_operator += fermion_operator
    # 1/2<ij|kl>i+j+lk = 1/2[ik|jl]i^+j^+lk
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for l in range(n):
                    fermion_operator = FermionOperator(str(i)+'^ '+str(j)+'^ '+str(l)+' '+str(k), 0.5*h2spin[i,k,j,l])
                    H_operator += fermion_operator
    Hmat = get_sparse_operator(H_operator, n_qubits=n).todense()
    return np.array(Hmat)

def get_nelecs(ns,v):
    na_operator = FermionOperator()
    nb_operator = FermionOperator()   
    for i in range(ns):
        na_operator += FermionOperator(str(2*i)+'^ '+str(2*i), 1.0)
        nb_operator += FermionOperator(str(2*i+1)+'^ '+str(2*i+1), 1.0)
    namat = get_sparse_operator(na_operator, n_qubits=2*ns).todense()
    nbmat = get_sparse_operator(nb_operator, n_qubits=2*ns).todense()
    nstate = v.shape[0]
    nelecs = []
    for istate in range(nstate):
        na = einsum('i,ij,j',v[:,istate].conj(),namat,v[:,istate]).real
        nb = einsum('i,ij,j',v[:,istate].conj(),nbmat,v[:,istate]).real
        nelecs.append([na,nb])
    nelecs = np.array(nelecs)
    return nelecs

def get_nanb(ns):
    na_operator = FermionOperator()
    nb_operator = FermionOperator()   
    for i in range(ns):
        na_operator += FermionOperator(str(2*i)+'^ '+str(2*i), 1.0)
        nb_operator += FermionOperator(str(2*i+1)+'^ '+str(2*i+1), 1.0)
    namat = get_sparse_operator(na_operator, n_qubits=2*ns).todense()
    nbmat = get_sparse_operator(nb_operator, n_qubits=2*ns).todense()
    return namat,nbmat

def get_spsm(ns):
    sp_operator = FermionOperator()
    sm_operator = FermionOperator()   
    for i in range(ns):
        sp_operator += FermionOperator(str(2*i)+'^ '+str(2*i+1), 1.0)
        sm_operator += FermionOperator(str(2*i+1)+'^ '+str(2*i), 1.0)
    spmat = get_sparse_operator(sp_operator, n_qubits=2*ns).todense()
    smmat = get_sparse_operator(sm_operator, n_qubits=2*ns).todense()
    return spmat,smmat

def get_s2(ns):
    spmat,smmat = get_spsm(ns)
    namat,nbmat = get_nanb(ns)
    szmat = 0.5*(namat-nbmat)
    s2mat = spmat.dot(smmat) + szmat.dot(szmat) - szmat
    return s2mat

def splitSubspace(e):
    n = len(e)
    sarray = []
    dat = [e[0]]
    for i in range(1,n):
        ei = e[i]
        if abs(ei-dat[-1])<1.e-8:
            dat.append(ei)
        else:
            sarray.append(dat)
            dat = [ei]
    sarray.append(dat)
    return sarray

def tsFromS2(s2):
    return round(np.sqrt(1.0+4.0*s2)-1.0)

def gen_SymmetryAdaptedBasis(ns,debug=False):
    s2mat = get_s2(ns)
    namat,nbmat = get_nanb(ns)
    nmat = namat+nbmat
    e,v = scipy.linalg.eigh(nmat)
    n_subspaces = splitSubspace(e)
    ista = 0
    dims = []
    syms = []
    vbas = []
    for idx,n_eigs in enumerate(n_subspaces):
        if debug: print('\nidx=',idx,' eig=',n_eigs[0],' dim=',len(n_eigs))
        dim = len(n_eigs)
        vs = v[:,ista:ista+dim]
        s2sub = vs.T.dot(s2mat.dot(vs))
        es2,vs2 = scipy.linalg.eigh(s2sub)
        s2_subspaces = splitSubspace(es2)
        # further split
        nasub = vs.T.dot(namat.dot(vs))
        vs2new = []
        jsta = 0
        for jdx,s2_eigs in enumerate(s2_subspaces):
            if debug: print('\n   jdx=',jdx,' eig=',s2_eigs[0],' dim=',len(s2_eigs))
            dim2 = len(s2_eigs)
            vs2b = vs2[:,jsta:jsta+dim2]
            nasub2 = vs2b.T.dot(nasub.dot(vs2b))
            ena,vna = scipy.linalg.eigh(nasub2)
            vs2new.append(vs2b.dot(vna))
            jsta += dim2
            na_subspaces = splitSubspace(ena)
            for kdx,na_eigs in enumerate(na_subspaces):
                dims.append(len(na_eigs))
                syms.append((round(n_eigs[0]),tsFromS2(s2_eigs[0]),round(na_eigs[0])))
        vs2new = np.hstack(vs2new)
        vbas.append(vs.dot(vs2new))
        ista += dim
    dims = np.array(dims)
    syms = np.array(syms)
    vbas = np.hstack(vbas)
    assert(np.sum(dims) == s2mat.shape[0])
    return dims,syms,vbas

def eigh_sym(Hmat,ns):
    dims,syms,vbas = gen_SymmetryAdaptedBasis(ns)
    ista = 0
    elst = []
    vlst = []
    for idx in range(len(dims)):
        dim = dims[idx]
        vs = vbas[:,ista:ista+dim]
        Hnew = vs.T.dot(Hmat.dot(vs))
        esub,vsub = scipy.linalg.eigh(Hnew)
        elst.append(esub)
        vlst.append(vs.dot(vsub))
        ista += dim
    enew = np.hstack(elst)
    vnew = np.hstack(vlst)
    return dims,syms,enew,vnew

