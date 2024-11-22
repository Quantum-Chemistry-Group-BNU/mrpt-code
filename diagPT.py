import numpy as np
import rdmhelper
import erihelper
import exactdiag
import scipy
from openfermion.ops import FermionOperator
from openfermion.linalg import get_sparse_operator
from opt_einsum import contract as einsum

# Uncontracted NEVPT2 via Finite Different & Direct Sum [OpenFermion]

def setup_integrals(mol,mf,e_hf,mc,e_casscf,ifHartreeFock,ifSpinAverage,debug):
    if debug: print('\nsetup_integrals: ifHartreeFock=',ifHartreeFock,' ifSpinAverage=',ifSpinAverage)
        
    # setup
    norb = mol.nao
    if ifHartreeFock:
        if debug: print('MP partition')
        if mol.nelectron%2 != 0:
            print("WARNING: the current setup works only for Closed-Shell case !!!")
        nc = mol.nelectron//2
        no = 0 
        neleca,nelecb = (0,0)
    else:
        if debug: print('Dyall Hamiltonian')
        nc = mc.ncore
        no = mc.ncas
        neleca,nelecb = mc.nelecas
    nv = norb - nc - no
    if debug:
        print('norb=',norb)
        print('nc,no,nv=',(nc,no,nv))
        print('neleca,nelecb=',(neleca,nelecb))
    
    # dm
    dm1core = np.identity(2*nc)
    # <i^+j>
    dm1full = np.zeros((2*norb,2*norb))
    dm1full[:2*nc,:2*nc] = dm1core
    # <i^+j^+kl>
    dm2full = np.zeros((2*norb,2*norb,2*norb,2*norb))
    dm2full[:2*nc,:2*nc,:2*nc,:2*nc] = einsum('il,jk->ijkl',dm1core,dm1core) - einsum('ik,jl->ijkl',dm1core,dm1core)
    if not ifHartreeFock:
        dm1act = rdmhelper.genRDM1act(no,neleca,nelecb,mc.ci)
        dm2act = rdmhelper.genRDM2act(no,neleca,nelecb,mc.ci)
        # dm1
        dm1full[2*nc:2*nc+2*no,2*nc:2*nc+2*no] = dm1act
        # dm2
        dm2full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = dm2act
        dm2full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum('ik,jl->ijkl',dm1core,dm1act) # 0101
        dm2full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] =  einsum('il,jk->ijkl',dm1core,dm1act) # 0110
        dm2full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] =  einsum('il,jk->ijkl',dm1act,dm1core) # 1001
        dm2full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum('ik,jl->ijkl',dm1act,dm1core) # 1010
        if debug:
            print('na,nb by trace=',np.trace(dm1act[::2,::2]),np.trace(dm1act[1::2,1::2]))
    
    # ERI
    if ifHartreeFock:
        mo_coeff = mf.mo_coeff
    else:
        mo_coeff = mc.mo_coeff
    
    ianti = 1
    h1spin,h2spinA = erihelper.get_int_h1h2(mol, mf, mo_coeff, ianti) # In Physicsts' notation
    e0 = einsum('ij,ij',h1spin,dm1full) \
        + 0.25*einsum('ijkl,ijlk',h2spinA,dm2full) \
        + mol.energy_nuc()
    if debug:
        print('e0=',e0,' e_hf=',e_hf,' e_cas=',e_casscf)
        print('e0==ehf:',np.allclose(e0,e_hf))
        print('e0==ecas:',np.allclose(e0,e_casscf))

    ianti = 0
    h1spin,h2spin = erihelper.get_int_h1h2(mol, mf, mo_coeff, ianti) # In Chemists' notation
    h2spin = einsum('ijkl->ikjl', h2spin) # To Physists' notation: [ij|kl] = <ik|jl>
    
    # <ijkl><i^+j^+lk>
    e0 = einsum('ij,ij',h1spin,dm1full) \
        + 0.5*einsum('ijkl,ijlk',h2spin,dm2full) \
        + mol.energy_nuc()
    if debug:
        print('e0=',e0,' e_hf=',e_hf,' e_cas=',e_casscf)
        print('e0==ehf:',np.allclose(e0,e_hf))
        print('e0==ecas:',np.allclose(e0,e_casscf))

    # Generalized Fock
    fock = h1spin + einsum('pqrs,qs->pr',h2spinA,dm1full) # <pq||rs> <q^+s>
    if debug:
        print('h1spinA:\n',h1spin[::2,::2])
        print('fock:')
        print('F_alpha:\n',fock[::2,::2])
        print('F_beta:\n',fock[1::2,1::2])
    if ifSpinAverage:
        fockav = 0.5*(fock[::2,::2]+fock[1::2,1::2])
        fock[::2,::2] = fockav
        fock[1::2,1::2] = fockav
    if debug:
        print('fock:')
        print('F_alpha:\n',fock[::2,::2])
        print('F_beta:\n',fock[1::2,1::2])
        
    fcc = fock[:2*nc,:2*nc]
    fvv = fock[2*nc+2*no:,2*nc+2*no:]
    if debug:
        erihelper.check_diagonal_matrix(fcc,'fcc')
        erihelper.check_diagonal_matrix(fvv,'fvv')
    # Check fcv
    fcv = fock[:2*nc,2*nc+2*no:]
    fcvnrm2 = np.linalg.norm(fcv)
    if debug:
        print('|fcv|=',fcvnrm2)
        if fcvnrm2 > 1.e-5: print('warning: fcvnrm2 is too large')
        
    if not ifHartreeFock:
        foo = fock[2*nc:2*nc+2*no,2*nc:2*nc+2*no]
        if debug:
            erihelper.check_diagonal_matrix(foo,'foo')

    # MP partition or Dyall Hamiltonian
    h1spin0 = np.zeros_like(h1spin)
    h1spin0[:2*nc,:2*nc] = fcc
    h1spin0[2*nc+2*no:,2*nc+2*no:] = fvv
    
    h2spin0 = np.zeros_like(h2spin)
    h2spin0A = np.zeros_like(h2spinA)
    
    if not ifHartreeFock:
        # heff_xy = h1_xy + h2_xiyi 
        h1spin0[2*nc:2*nc+2*no,2*nc:2*nc+2*no] = h1spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no] \
                    +einsum('xiyi->xy',h2spinA[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc])  
        # two-electron: original
        h2spin0[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = h2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
        # two-electron: antisymmetrized
        h2spin0A[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = h2spinA[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    
    # perturbation
    v1spin = h1spin - h1spin0
    v2spin = h2spin - h2spin0
    v2spinA = h2spinA - h2spin0A

    # # # Open-shell case: spin-averaged
    # dm1full[::2,::2] = (dm1full[::2,::2]+dm1full[1::2,1::2])
    # dm1full[1::2,1::2] = dm1full[::2,::2]
    
    hHFspin0 = h1spin0 + einsum('pqrs,qs->pr',h2spin0A,dm1full)
    vHFspin = v1spin + einsum('pqrs,qs->pr',v2spinA,dm1full)
    diagHF = np.diag(hHFspin0)
    v1eff = vHFspin
    if debug:
        print('v1eff:',v1eff[::2,::2])
        print('||v1eff||=',np.linalg.norm(v1eff))
    
    e0dyall = einsum('pq,pq',h1spin0,dm1full) \
            + 0.25*einsum('pqrs,pqsr',h2spin0A,dm2full)
    e1dyall = einsum('pq,pq',v1spin,dm1full) \
            + 0.25*einsum('pqrs,pqsr',v2spinA,dm2full)
    etot = e0dyall + e1dyall + mol.energy_nuc()
    if debug:
        print('etot,etot-e_hf,etot-e_casscf=',etot,etot-e_hf,etot-e_casscf)
        print('e0dyall,e1dyall,e0dyall+e1dyall,etot=',e0dyall,e1dyall,e0dyall+e1dyall,e0dyall+e1dyall+mol.energy_nuc())

    return h1spin0,h2spin0,h2spin0A,v1spin,v2spin,v2spinA,dm1full,v1eff,e0dyall
    
def get_vbas_nelec(sabasis,nelectron):
    #print('nelectron=',nelectron)
    nsectors = sabasis[0].shape[0]
    indices = []
    for i in range(nsectors):
        if(nelectron == sabasis[1][i,0]):
            indices.append(i)
    ista = indices[0]
    iend = indices[-1]
    bsta = np.sum(sabasis[0][:ista])
    bend = np.sum(sabasis[0][:iend+1])
    vbas = sabasis[2][:,bsta:bend]
    return vbas

def get_ground_state(mol,vbas,H0n,e0dyall,debug):
    if debug: print('get_ground_state')
    nbas = mol.nao
    sbas = 2*nbas
    neff = H0n.shape[0]
    neffex = neff-1        
    namat,nbmat = exactdiag.get_nanb(nbas)
    s2mat = exactdiag.get_s2(nbas)
    nashift = einsum('pi,pq,qj->ij',vbas,namat,vbas)
    e0n,v0n = scipy.linalg.eigh(H0n - 1.e-10*nashift)
    # Select the ground state
    v0 = vbas.dot(v0n)
    naexp = einsum('ik,ij,jk->k',v0.conj(),namat,v0)
    nbexp = einsum('ik,ij,jk->k',v0.conj(),nbmat,v0)
    s2exp = einsum('ik,ij,jk->k',v0.conj(),s2mat,v0)
    neleca = (mol.nelectron+mol.spin)//2
    nelecb = (mol.nelectron-mol.spin)//2
    sval = (neleca-nelecb)/2
    s2target = sval*(sval+1.0)
    idx = 0
    for i in range(neff):
        if debug: print('i=',i,' <Na>=',naexp[i],' <Nb>=',nbexp[i],' <S2>=',s2exp[i])
        if abs(s2exp[i]-s2target)<1.e-8 and abs(naexp[i]-neleca)<1.e-8:
            idx = i
            break
    index = [idx] + [i for i in range(neff) if i != idx]
    # reorder eigensystems
    e0n = e0n[index]
    v0 = v0[:,index]
    e0gs = e0n[0]
    e0ex = e0n[1:]
    v0gs = v0n[:,index[0]]
    v0gs_full = v0[:,0]
    v0ex_full = v0[:,1:]        
    if debug:
        print('sval,s2target=',sval,s2target)
        print('s2exp=',s2exp)
        print('idx=',idx)
        print('index=',index)
        print('e0n=',e0n)
    if abs(e0gs-e0dyall)>1.e-8:
        print('e0gs,e0dyall=',e0gs,e0dyall)
        print('warning: they should be the same for cas reference!')
    return nbas,sbas,neff,neffex,e0gs,e0ex,v0gs,v0gs_full,v0ex_full

def setup_ptinfo0(mol,h1spin0,h2spin0A,v1spin,v2spinA,e0dyall,debug=False):
    if debug: print('\nsetup_ptinfo0')
    # generate symmetry-adapted basis
    sabasis = exactdiag.gen_SymmetryAdaptedBasis(mol.nao)
    H0 = np.array(exactdiag.get_Hmat(h1spin0,h2spin0A))
    V = np.array(exactdiag.get_Hmat(v1spin,v2spinA))
    # e,v = scipy.linalg.eigh(H0)
    # print('earray=',e)
    vbas = get_vbas_nelec(sabasis,mol.nelectron)
    H0n = vbas.T.dot(H0.dot(vbas))
    Vn = vbas.T.dot(V.dot(vbas))
    nbas,sbas,neff,neffex,e0gs,e0ex,v0gs,v0gs_full,v0ex_full = get_ground_state(mol,vbas,H0n,e0dyall,debug)    
    e1gs = v0gs.T.dot(Vn.dot(v0gs))
    return nbas,sbas,sabasis,H0,V,vbas,H0n,Vn,neff,neffex,e0ex,e0gs,e1gs,v0gs,v0gs_full,v0ex_full

def reference_ptn(e0gs,e1gs,v0gs,H0n,Vn,nmax=6,beta=1.0,eps=1.e-10):
    neff = H0n.shape[0]
    Imat = np.identity(neff)
    Pmat = einsum('i,j->ij',v0gs,v0gs)
    Qmat = Imat - Pmat
    Aeff = (H0n - e0gs*Imat) + beta*Pmat + eps*np.diag(Imat)
    psilst = [v0gs]
    enlst = [e0gs,e1gs]
    for n in range(2,nmax+1): # n - order of PT for energy
        # rhs1 = -Qmat.dot(Vn.dot(psi0)) [n=2]
        # rhs2 = -Qmat.dot(Vn.dot(psi1) - e1gs*psi1) [n=3]
        # rhs3 = -Qmat.dot(Vn.dot(psi2) - e1gs*psi2 - e2gs*psi1) [n=4]
        # rhs4 = -Qmat.dot(Vn.dot(psi3) - e1gs*psi3 - e2gs*psi2 - e3gs*psi1) [n=5]
        # rhs5 = -Qmat.dot(Vn.dot(psi4) - e1gs*psi4 - e2gs*psi3 - e3gs*psi2 - e2gs*psi3) [n=6]
        rhs = Vn.dot(psilst[n-2]) # O(V[n-1])
        for m in range(1,n-1):
            rhs -= enlst[n-1-m]*psilst[m] # sum is n-1
        rhs = -Qmat.dot(rhs)
        psinminus1 = scipy.linalg.solve(Aeff,rhs)
        en = v0gs.T.dot(Vn.dot(psinminus1))
        psilst.append(psinminus1)
        enlst.append(en)
    return enlst

def reference_ptnLinearEquation(H0n,Vn,nmax=6,beta=1.0,eps=1.e-10):
    e,v = scipy.linalg.eigh(H0n)
    e0gs = e[0]
    v0gs = v[:,0]
    e1gs = v0gs.T.dot(Vn.dot(v0gs))
    enlst = reference_ptn(e0gs,e1gs,v0gs,H0n,Vn,nmax,beta,eps)
    return enlst

def reference_ptnFiniteDifference(H0n,Vn,nmax=6,eps=0.1,order=11):
    def efun(x):
        return scipy.linalg.eigh(H0n + x*Vn)[0][0]
        
    from scipy.misc import derivative
    f0=derivative(efun, 0, dx=eps, n=0, order=order)
    f1=derivative(efun, 0, dx=eps, n=1, order=order)
    f2=derivative(efun, 0, dx=eps, n=2, order=order)/2
    if nmax == 2: return (f0,f1,f2)
    f3=derivative(efun, 0, dx=eps, n=3, order=order)/6
    if nmax == 3: return (f0,f1,f2,f3)
    f4=derivative(efun, 0, dx=eps, n=4, order=order)/24
    if nmax == 4: return (f0,f1,f2,f3,f4)
    f5=derivative(efun, 0, dx=eps, n=5, order=order)/120
    if nmax == 5: return (f0,f1,f2,f3,f4,f5)
    f6=derivative(efun, 0, dx=eps, n=6, order=order)/720
    return (f0,f1,f2,f3,f4,f5,f6)
    
def get_ptinfo1(mol, ptinfo0, debug=False):
    if debug: print('\nget_ptinfo1')
    # unpack information
    nbas,sbas,sabasis,H0,V,vbas,H0n,Vn,neff,neffex,e0ex,e0gs,e1gs,v0gs,v0gs_full,v0ex_full = ptinfo0

    # Other basis
    vbasO = get_vbas_nelec(sabasis,mol.nelectron-1) # |N-1>
    vbasV = get_vbas_nelec(sabasis,mol.nelectron+1) # |N+1>
    if mol.nelectron < 2:
        vbasO2 = np.empty((vbas.shape[0],0))
    else:
        vbasO2 = get_vbas_nelec(sabasis,mol.nelectron-2) # |N-2>
    vbasV2 = get_vbas_nelec(sabasis,mol.nelectron+2) # |N+2>
        
    neffO = vbasO.shape[1]
    neffV = vbasV.shape[1]
    neffO2 = vbasO2.shape[1]
    neffV2 = vbasV2.shape[1]

    if debug:
        print('neffO,neffV,neffO2,neffV2=',neffO,neffV,neffO2,neffV2)

    HO = vbasO.T.dot(H0.dot(vbasO))
    HV = vbasV.T.dot(H0.dot(vbasV))
    HO2 = vbasO2.T.dot(H0.dot(vbasO2))
    HV2 = vbasV2.T.dot(H0.dot(vbasV2))
    
    eO,vO = scipy.linalg.eigh(HO)
    eV,vV = scipy.linalg.eigh(HV)
    if mol.nelectron < 2:
        eO2 = np.empty(0)
        vO2 = np.empty((0,0))
    else:
        eO2,vO2 = scipy.linalg.eigh(HO2)
    eV2,vV2 = scipy.linalg.eigh(HV2)
    
    eOeff = e0gs - eO
    eVeff = eV - e0gs
    eO2eff = e0gs - eO2 
    eV2eff = eV2 - e0gs
    
    vcoeffO = vbasO.dot(vO) 
    vcoeffV = vbasV.dot(vV)
    vcoeffO2 = vbasO2.dot(vO2) 
    vcoeffV2 = vbasV2.dot(vV2)
    
    # Setup denominator
    eps = 1.e-20
    
    emex = (e0ex-e0gs) + eps
    Dmex = 1.0/emex
    
    eai = (eVeff.reshape(-1,1) - eOeff.reshape(-1))  + eps
    Dai = 1/eai
    
    eabij = (eai.reshape(-1,1) + eai.reshape(-1)).reshape((neffV,neffO,neffV,neffO)).transpose(0,2,1,3)  + eps
    Dabij = 1/eabij
    
    eV2 = (eVeff.reshape(-1,1) + eVeff.reshape(-1)).reshape(-1)
    eV2O2eff = (eV2.reshape(-1,1) - eO2eff.reshape(-1)).reshape(neffV,neffV,neffO2)  + eps
    DV2O2eff = 1/eV2O2eff
    
    eO2 = (eOeff.reshape(-1,1) + eOeff.reshape(-1)).reshape(-1)
    eV2effO2 = (-eO2.reshape(-1,1) + eV2eff.reshape(-1)).reshape(neffO,neffO,neffV2)  + eps
    DV2effO2 = 1/eV2effO2
    
    eOV = (-eOeff.reshape(-1,1) + eVeff.reshape(-1)).reshape(-1)
    eOVm = (eOV.reshape(-1,1) + emex.reshape(-1)).reshape(neffO,neffV,neffex)  + eps
    DOVm = 1/eOVm

    # Setup coupling coefficients
    mat0 = np.zeros((sbas,sbas,neffex)) # <n|p^+q|0>
    for p in range(sbas):
        for q in range(sbas):
            apq = FermionOperator(str(p)+'^ '+str(q), 1.0)
            apqmat = get_sparse_operator(apq, n_qubits=sbas).todense()
            apqmat = einsum('mi,mn,n->i',v0ex_full.conj(),apqmat,v0gs_full)
            mat0[p,q] = apqmat    
    
    matO = np.zeros((sbas,neffO)) # <I|p|0>
    for i in range(sbas):
        ap = FermionOperator(str(i), 1.0)
        apmat = get_sparse_operator(ap, n_qubits=sbas).todense()
        apmat = einsum('mi,mn,n->i',vcoeffO.conj(),apmat,v0gs_full)
        matO[i] = apmat  
    
    matV = np.zeros((sbas,neffV)) # <A|p^+|0>
    for i in range(sbas):
        ap = FermionOperator(str(i)+'^', 1.0)
        apmat = get_sparse_operator(ap, n_qubits=sbas).todense()
        apmat = einsum('mi,mn,n->i',vcoeffV.conj(),apmat,v0gs_full)
        matV[i] = apmat    
    
    matO2 = np.zeros((sbas,sbas,neffO2)) # <I|pq|0>
    for i in range(sbas):
        for j in range(sbas):
            ap = FermionOperator(str(i)+' '+str(j), 1.0)
            apmat = get_sparse_operator(ap, n_qubits=sbas).todense()
            apmat = einsum('mi,mn,n->i',vcoeffO2.conj(),apmat,v0gs_full)
            matO2[i,j] = apmat    
    
    matV2 = np.zeros((sbas,sbas,neffV2)) # <A|p^+q^+|0>
    for i in range(sbas):
        for j in range(sbas):
            ap = FermionOperator(str(i)+'^ '+str(j)+'^ ', 1.0)
            apmat = get_sparse_operator(ap, n_qubits=sbas).todense()
            apmat = einsum('mi,mn,n->i',vcoeffV2.conj(),apmat,v0gs_full)
            matV2[i,j] = apmat    
    
    matO3 = np.zeros((sbas,sbas,sbas,neffO)) # <I|p^+qr|0>
    for i in range(sbas):
        for j in range(sbas):
            for k in range(sbas):    
                ap = FermionOperator(str(i)+'^ '+str(j)+' '+str(k), 1.0)
                apmat = get_sparse_operator(ap, n_qubits=sbas).todense()
                apmat = einsum('mi,mn,n->i',vcoeffO.conj(),apmat,v0gs_full)
                matO3[i,j,k] = apmat    
    
    matV3 = np.zeros((sbas,sbas,sbas,neffV)) # <A|p^+q^+r|0>
    for i in range(sbas):
        for j in range(sbas):
            for k in range(sbas):
                ap = FermionOperator(str(i)+'^ '+str(j)+'^ '+str(k), 1.0)
                apmat = get_sparse_operator(ap, n_qubits=sbas).todense()
                apmat = einsum('mi,mn,n->i',vcoeffV.conj(),apmat,v0gs_full)
                matV3[i,j,k] = apmat

    return mat0,matO,matO2,matO3,matV,matV2,matV3,\
            eOeff,eVeff,eO2eff,eV2eff,emex,eai,eabij,eV2O2eff,eV2effO2,eOVm,\
            Dmex,Dai,Dabij,DV2O2eff,DV2effO2,DOVm
    

def pt2Driver(mol,mf,e_hf,mc,e_casscf,ifHartreeFock,ifSpinAverage,debug=False):
    print('\npt2Driver: ifHartreeFock=',ifHartreeFock,' ifSpinAverage=',ifSpinAverage)
    # Setup information
    h1spin0,h2spin0,h2spin0A,v1spin,v2spin,v2spinA,dm1full,v1eff,e0dyall = setup_integrals(mol,mf,e_hf,mc,e_casscf,ifHartreeFock,ifSpinAverage,debug)
    ptinfo0 = setup_ptinfo0(mol,h1spin0,h2spin0A,v1spin,v2spinA,e0dyall,debug)         
    ptinfo1 = get_ptinfo1(mol, ptinfo0, debug)
    mat0,matO,matO2,matO3,matV,matV2,matV3,eOeff,eVeff,eO2eff,eV2eff,emex,eai,eabij,eV2O2eff,eV2effO2,eOVm,Dmex,Dai,Dabij,DV2O2eff,DV2effO2,DOVm = ptinfo1

    if debug: print('\ncompute <VV> terms')
    # <V1V1>
    # Fig 3.2: v[p,q]v[r,s]<p1^+s2><q1r2+>
    ev1v1a = -einsum('pq,rs,pi,si,qa,ra,ai->',v1eff,v1eff,matO,matO,matV,matV,Dai)
    # Fig 3.3: v[p,q]v[r,s]<p1^+q1r2+s2>c [= <p1^+q1r2+s2> - <p1+q1><r2+s2> - <p1^+s2><q1r2+>]
    ev1v1b = -(einsum('pq,rs,qpm,rsm,m->',v1eff,v1eff,mat0,mat0,Dmex) \
              -einsum('pq,rs,pi,si,qa,ra,ai->',v1eff,v1eff,matO,matO,matV,matV,Dai))
    ev1v1lst = [ev1v1a, ev1v1b]

    # <V1V2>
    # Fig 4.4 1/2v[p,q]v[wx,yz]<q1w2+><p1+x2+z2y2>c
    ev1v2a = -1/2*( einsum('pq,wxyz,qa,wa,pi,xzyi,ai->' ,v1eff,v2spinA,matV,matV,matO,matO3,Dai)
                 -2*einsum('pq,wxyz,qa,wa,pi,yi,xz,ai->',v1eff,v2spinA,matV,matV,matO,matO,dm1full,Dai))
    
    # Fig 4.5 1/2v[p,q]v[wx,yz]<p1+y2><q1w2+x2+z2>c
    ev1v2b = -1/2*( einsum('pq,wxyz,pi,yi,qa,wxza,ai->' ,v1eff,v2spinA,matO,matO,matV,matV3,Dai)
                 -2*einsum('pq,wxyz,pi,yi,qa,wa,xz,ai->',v1eff,v2spinA,matO,matO,matV,matV,dm1full,Dai))
    
    # <V2V1>
    # Fig 4.5H: 1/2v[q,p]v[yz,wx]<y2+p1><z2+x2w2q1+>c
    ev2v1a = -1/2*( einsum('qp,yzwx,yi,pi,wxza,qa,ai->' ,v1eff,v2spinA,matO,matO,matV3,matV,Dai)
                 -2*einsum('qp,yzwx,yi,pi,zx,wa,qa,ai->',v1eff,v2spinA,matO,matO,dm1full,matV,matV,Dai))
    
    # Fig 4.4H 1/2v[q,p]v[yz,wx]<w2q1+><y2+z2+x2p1>c
    ev2v1b = -1/2*( einsum('qp,yzwx,wa,qa,xzyi,pi,ai->' ,v1eff,v2spinA,matV,matV,matO3,matO,Dai)
                 -2*einsum('qp,yzwx,wa,qa,yi,pi,zx,ai->',v1eff,v2spinA,matV,matV,matO,matO,dm1full,Dai))
    
    ev1v2lst = [ev1v2a,ev1v2b,ev2v1a,ev2v1b]

    # <V2V2>
    # Fig 5.3 1/4v[pq,rs]v[wx,yz]<p1+y2><q1+z2><r1w2+><s1x2+> => MP2 energy in the single-reference case
    ev2v2a = -1/4*einsum('pqrs,wxyz,pi,yi,qj,zj,ra,wa,sb,xb,abij->',v2spinA,v2spinA,matO,matO,matO,matO,\
                  matV,matV,matV,matV,Dabij)
    
    # Fig 6.3: -1/8v[pq,rs]v[wx,yz]<r1w2+><s1x2+><p1+q1+y2z2>c
    if mol.nelectron >= 2:
        ev2v2b = 1/8*(einsum('pqrs,wxyz,ra,wa,sb,xb,qpm,yzm,abm->'     ,v2spinA,v2spinA,matV,matV,matV,matV,matO2,matO2,DV2O2eff) \
                   -2*einsum('pqrs,wxyz,ra,wa,sb,xb,pi,zi,qj,yj,abij->',v2spinA,v2spinA,matV,matV,matV,matV,matO,matO,matO,matO,Dabij))
    else:
        ev2v2b = -1/4*einsum('pqrs,wxyz,ra,wa,sb,xb,pi,zi,qj,yj,abij->',v2spinA,v2spinA,matV,matV,matV,matV,matO,matO,matO,matO,Dabij)
        
    # Fig 6.6: v[pq,rs]v[wx,yz]<p1+y2><r1w2+><q1+s1x2+z2>c [<q1+s1x2+z2>c = <q1+s1x2+z2> - <q1+s1><x2+z2> - <q1+z2><s1x2+>]
    # the effect of -<q1+s1><x2+z2> is to remove the singular term with m=0 !!!
    ev2v2c = -(einsum('pqrs,wxyz,pi,yi,ra,wa,sqm,xzm,iam->'     ,v2spinA,v2spinA,matO,matO,matV,matV,mat0,mat0,DOVm) \
              -einsum('pqrs,wxyz,pi,yi,ra,wa,qj,zj,sb,xb,abij->',v2spinA,v2spinA,matO,matO,matV,matV,matO,matO,matV,matV,Dabij))
    
    # Fig 6.8: -1/8v[pq,rs]v[wx,yz]<p1+y2><q1+z2><r1s1w2+x2+>c
    ev2v2d = 1/8*(einsum('pqrs,wxyz,pi,yi,qj,zj,srm,wxm,ijm->'     ,v2spinA,v2spinA,matO,matO,matO,matO,matV2,matV2,DV2effO2) \
               -2*einsum('pqrs,wxyz,pi,yi,qj,zj,ra,xa,sb,wb,abij->',v2spinA,v2spinA,matO,matO,matO,matO,matV,matV,matV,matV,Dabij))
    
    # Fig 7.2: -1/4v[pq,rs]v[wx,yz]<r1w2+><p1+q1+s1x2+y2z2>c
    ev2v2e = 1/4*(einsum('pqrs,wxyz,rn,wn,sqpm,xyzm,nm->'          ,v2spinA,v2spinA,matV,matV,matO3,matO3,Dai) \
               -4*einsum('pqrs,wxyz,ra,wa,pi,zi,sqm,xym,iam->'     ,v2spinA,v2spinA,matV,matV,matO,matO,mat0,mat0,DOVm) \
               +2*einsum('pqrs,wxyz,ra,wa,ps,qm,xyzm,am->'         ,v2spinA,v2spinA,matV,matV,dm1full,matO,matO3,Dai) \
               -2*einsum('pqrs,wxyz,ra,wa,xy,sqpm,zm,am->'         ,v2spinA,v2spinA,matV,matV,dm1full,matO3,matO,Dai) \
               +4*einsum('pqrs,wxyz,ra,wa,pi,zi,qj,yj,sb,xb,abij->',v2spinA,v2spinA,matV,matV,matO,matO,matO,matO,matV,matV,Dabij) \
               -4*einsum('pqrs,wxyz,ra,wa,ps,xy,qi,zi,ai->'        ,v2spinA,v2spinA,matV,matV,dm1full,dm1full,matO,matO,Dai))
    if mol.nelectron >= 2:
        ev2v2e -= 1/4*einsum('pqrs,wxyz,ra,wa,sb,xb,qpm,yzm,abm->'     ,v2spinA,v2spinA,matV,matV,matV,matV,matO2,matO2,DV2O2eff)
    
    # Fig 7.3: -1/4v[pq,rs]v[wx,yz]<p1+y2><q1+r1s1w2+x2+z2>c
    ev2v2f = 1/4*(einsum('pqrs,wxyz,pi,yi,srqa,wxza,ai->'          ,v2spinA,v2spinA,matO,matO,matV3,matV3,Dai) \
               -2*einsum('pqrs,wxyz,pi,yi,qr,sa,wxza,ai->'         ,v2spinA,v2spinA,matO,matO,dm1full,matV,matV3,Dai) \
                 -einsum('pqrs,wxyz,pi,yi,qj,zj,srm,wxm,ijm->'     ,v2spinA,v2spinA,matO,matO,matO,matO,matV2,matV2,DV2effO2) \
               -4*einsum('pqrs,wxyz,pi,yi,ra,xa,sqm,wzm,iam->'     ,v2spinA,v2spinA,matO,matO,matV,matV,mat0,mat0,DOVm) \
               +2*einsum('pqrs,wxyz,pi,yi,wz,srqa,xa,ai->'         ,v2spinA,v2spinA,matO,matO,dm1full,matV3,matV,Dai) \
               +4*einsum('pqrs,wxyz,pi,yi,ra,xa,qj,zj,sb,wb,abij->',v2spinA,v2spinA,matO,matO,matV,matV,matO,matO,matV,matV,Dabij) \
               -4*einsum('pqrs,wxyz,pi,yi,wz,qr,sa,xa,ai->'        ,v2spinA,v2spinA,matO,matO,dm1full,dm1full,matV,matV,Dai))
    
    ev2v2lst = [ev2v2a, ev2v2b, ev2v2c, ev2v2d, ev2v2e, ev2v2f]

    ev1v1 = np.sum(ev1v1lst)
    ev1v2 = np.sum(ev1v2lst)
    ev2v2 = np.sum(ev2v2lst)
    ept2 = ev1v1 + ev1v2 + ev2v2
    return ept2,[ev1v1,ev1v2,ev2v2],ev1v1lst,ev1v2lst,ev2v2lst
