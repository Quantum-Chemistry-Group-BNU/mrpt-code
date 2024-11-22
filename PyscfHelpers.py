#
# A set of helper functions from PySCF
#
# Written by Zhendong Li @ 20200829
#
from scipy.special import binom
from pyscf import ao2mo, fci, mcscf
import numpy
import scipy.linalg

#
# FCI model
# 
def get_dim(norb,na):
    return int(binom(norb,na))

def get_int_h1h2(mol, mf, mo_coeff):
    h1 = mo_coeff.T.dot(mf.get_hcore()).dot(mo_coeff)
    h2 = ao2mo.outcore.general_iofree(mol,(mo_coeff,)*4,compact=0)
    k = mol.nao_nr()
    h2 = h2.reshape(k,k,k,k)
    return h1,h2

def get_int_dpl(mol, mo_coeff):
    # default origin should be zero, shape=(3,nbas,nbas)
    mol.set_common_orig([0,0,0])
    ao_dip = mol.intor_symmetric('int1e_r', comp=3)
    mo_dip = numpy.einsum('rpq,pi,qj->rij',ao_dip,mo_coeff,mo_coeff) 
    return mo_dip

def get_FCI_dim(norb, nelecs):
    na, nb = nelecs
    ndim = get_dim(norb,na)*get_dim(norb,nb)
    return ndim

def get_FCI_opmat(h1, h2, nelecs):
    norb = h1.shape[0]
    ndim = get_FCI_dim(norb, nelecs)
    opmat = fci.direct_spin1.pspace(h1, h2, norb, nelecs, np=ndim+1)[1]
    return opmat

#
# Polarizability related for FCI
#
def get_FCI_polar(h1, h2, vpt, nelecs, wfreq=0.0, gamma=0.0):
    Hmat = get_FCI_opmat(h1, h2, nelecs)
    eFCI,vFCI = scipy.linalg.eigh(Hmat)
    # GS
    e0 = eFCI[0]
    v0 = vFCI[:,0]
    # RHS
    Zmat = get_FCI_opmat(vpt, numpy.zeros_like(h2), nelecs)
    rhs = Zmat.dot(v0)
    iden = numpy.identity(rhs.shape[0])
    # A(z)|Z(z)>=z|Psi0>
    Aw1a = Hmat-(e0+wfreq+1.j*gamma)*iden
    psi1a = scipy.linalg.solve(Aw1a,rhs)
    azz_a = psi1a.conj().dot(Aw1a.conj().dot(psi1a))
    #print(psi1a/numpy.linalg.norm(psi1a))
    # A(-z)|Z(-z)>=z|Psi0>
    Aw1b = Hmat-(e0-wfreq-1.j*gamma)*iden
    psi1b = scipy.linalg.solve(Aw1b,rhs)
    azz_b = psi1b.conj().dot(Aw1b.conj().dot(psi1b))
    azz = azz_a + azz_b
    return (azz_a,azz_b,azz)

def get_FCI_spectra(h1act,h2act,xyz,nelecs):
    # energies
    Hmat = get_FCI_opmat(h1act,h2act,nelecs)
    eFCI,vFCI = scipy.linalg.eigh(Hmat)
    wFCI = eFCI-eFCI[0]
    # transition dipole moment
    Xmat = get_FCI_opmat(xyz[0],numpy.zeros_like(h2act),nelecs)
    Ymat = get_FCI_opmat(xyz[1],numpy.zeros_like(h2act),nelecs)
    Zmat = get_FCI_opmat(xyz[2],numpy.zeros_like(h2act),nelecs)
    xi0 = vFCI.T.dot(Xmat.dot(vFCI[:,0]))
    yi0 = vFCI.T.dot(Ymat.dot(vFCI[:,0]))
    zi0 = vFCI.T.dot(Zmat.dot(vFCI[:,0]))
    r2i0 = (xi0**2 + yi0**2 + zi0**2)
    foscFCI = 2/3*r2i0*wFCI
    return eFCI,wFCI,xi0,yi0,zi0,r2i0,foscFCI

#
# Green's function related
#
def get_FCI_gf(h1, h2, nelecs, kp, wfreq=0.0, gamma=0.0):    
    Hmat = get_FCI_opmat(h1,h2,nelecs)
    e,v = scipy.linalg.eigh(Hmat)
    e0 = e[0]
    v0 = v[:,0]
    # RHS
    norb = h1.shape[0]
    na,nb = nelecs
    v0mat = v0.reshape(get_dim(norb,na),get_dim(norb,nb))
    # IP
    rhs1 = fci.addons.des_a(v0mat, norb, (na, nb), kp).flatten() # alpha
    Hmat1 = get_FCI_opmat(h1,h2,[na-1,nb]) # N-1 subspace
    Aw1 = Hmat1-(e0-wfreq-1.j*gamma)*numpy.identity(rhs1.shape[0])
    psi1 = scipy.linalg.solve(Aw1,rhs1)
    gf1 = psi1.conj().dot(Aw1.conj().dot(psi1))
    # EA
    rhs2 = fci.addons.cre_a(v0mat, norb, (na, nb), kp).flatten() # alpha
    Hmat2 = get_FCI_opmat(h1,h2,[na+1,nb]) # N+1 subspace
    Aw2 = Hmat2-(e0+wfreq+1.j*gamma)*numpy.identity(rhs2.shape[0])
    psi2 = scipy.linalg.solve(Aw2,rhs2)
    #print('psi2=',(kp,wfreq,gamma),psi2/numpy.linalg.norm(psi2))
    gf2 = -psi2.conj().dot(Aw2.conj().dot(psi2))
    return (gf1,gf2,gf1+gf2)

#
# Active space model: 
#
def get_ActiveSpaceModel(mol, mf, mo_coeff, list_frozen, list_active):
    # Get MO integrals in full orbital space
    h1,h2 = get_int_h1h2(mol, mf, mo_coeff)
    clst = list_frozen
    alst = list_active
    # Construct
    h2act = h2[numpy.ix_(alst,alst,alst,alst)]
    # fpq = hpq + sum_i (2[pq|ii]-[pi|iq])
    h1act = h1[numpy.ix_(alst,alst)]\
          + 2*numpy.einsum('pqii->pq',h2[numpy.ix_(alst,alst,clst,clst)])\
          - numpy.einsum('piiq->pq',h2[numpy.ix_(alst,clst,clst,alst)])
    # ecore = 2h[ii] + 2[ii|jj]-[ij|ji]
    ecore = 2*sum(h1[clst,clst])\
          + 2*numpy.einsum('iijj',h2[numpy.ix_(clst,clst,clst,clst)])\
          - numpy.einsum('ijji',h2[numpy.ix_(clst,clst,clst,clst)])
    return ecore,h1act,h2act

#
# Optimized version for computing h1eff and h2act: for some reason does not work properly.
#
# def get_ActiveSpaceModelOpt(mol, mf, mo_coeff, list_frozen, list_active):
#     mo_new = numpy.zeros_like(mo_coeff)
#     ncore = len(list_frozen)
#     nact = len(list_active)
#     mo_new[:,:ncore] = mo_coeff[:,list_frozen]
#     mo_new[:,ncore:ncore+nact] = mo_coeff[:,list_active]
#     # fake object
#     nelecas = mol.nelectron - 2*ncore
#     mc = mcscf.CASCI(mf, nact, nelecas)
#     h1act, ecore = mc.get_h1eff()
#     mo_act = mo_coeff[:,list_active]
#     h2act = ao2mo.outcore.general_iofree(mol,(mo_act,)*4,compact=0).reshape(nact,nact,nact,nact)
#     return ecore,h1act,h2act

def get_eHF(ecore, h1act, h2act, occupied):
    e1HF = 2*sum(h1act[occupied, occupied]) # h[i,i]
    e2HF = 2*numpy.einsum('iijj',h2act[numpy.ix_(occupied,occupied,occupied,occupied)])\
         - numpy.einsum('ijji',h2act[numpy.ix_(occupied,occupied,occupied,occupied)])
    eHF = ecore+e1HF+e2HF
    return eHF

def get_Fock(h1act, h2act, occupied):
    full = range(h1act.shape[0])
    fock = h1act.copy()
    fock += 2*numpy.einsum('pqkk->pq',h2act[numpy.ix_(full,full,occupied,occupied)]) \
            -numpy.einsum('pkkq->pq',h2act[numpy.ix_(full,occupied,occupied,full)])
    return fock