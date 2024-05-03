import numpy as np
from pyscf import ao2mo

def get_int_h1h2(mol, mf, mo_coeff, ianti=0, debug=False):
    if debug: print('get_int_h1h2: ianti=',ianti)
    h1 = mo_coeff.T.dot(mf.get_hcore()).dot(mo_coeff)
    h2 = ao2mo.outcore.general_iofree(mol,(mo_coeff,)*4,compact=0)
    k = mol.nao_nr()
    h2 = h2.reshape(k,k,k,k)
    # spin-orbital
    h1spin = get_SpinOrbitalERI_h1(h1)
    if ianti == 0:
    	h2spin = get_SpinOrbitalERI_h2(h2)
    else:
    	h2spin = get_SpinOrbitalERI_h2anti(h2)
    return h1spin,h2spin

# spatial to spin-orbital integrals in abab ordering
def get_SpinOrbitalERI_h1(h1s):
    nb = h1s.shape[0]
    h1 = np.zeros((2*nb,2*nb))
    h1[::2,::2] = h1s # AA
    h1[1::2,1::2] = h1s # BB
    return h1

# chemist notation [ij|kl]
def get_SpinOrbitalERI_h2(h2s):
    nb = h2s.shape[0]
    h2 = np.zeros((2*nb,2*nb,2*nb,2*nb))
    h2[::2,::2,::2,::2] = h2s # AAAA
    h2[1::2,1::2,1::2,1::2] = h2s # BBBB
    h2[::2,::2,1::2,1::2] = h2s # AABB
    h2[1::2,1::2,::2,::2] = h2s # BBAA
    return h2

# antisymmetrized
def get_SpinOrbitalERI_h2anti(h2s):
    h2 = get_SpinOrbitalERI_h2(h2s)
    # <ij||kl> = <ij|kl> - <ij|lk>
    #          = [ik|jl] - [il|jk]
    eriA = np.einsum('ikjl->ijkl',h2) \
         - np.einsum('iljk->ijkl',h2)
    return eriA

def check_diagonal_matrix(tmp, name, thresh=1.e-10):
    n = tmp.shape[0]
    tmp2 = tmp.copy()
    tmp2[range(n),range(n)] = 0
    diff = np.linalg.norm(tmp2)
    print('diff|A-Ad| with A=',name,':',diff)
    if diff > thresh:
        print('error: canonicalization is needed!')
    return diff

