import numpy as np
import diagPT
from opt_einsum import contract as einsum

def cc_tau(t1,t2,fac):
    t1t1 = einsum('ia,jb->ijab', t1, t1)
    t1t1 = t1t1 - t1t1.transpose(1,0,2,3)
    tau1 = t2 + fac*t1t1
    return tau1

def cc_Fpq(cc, t1, t2):
    tau1 = cc_tau(t1,t2,0.5)
    # Foo
    Foo  = cc.eris.foo.copy()
    Foo += 0.5 * einsum('ia,ja->ij', cc.eris.fov, t1)
    Foo += einsum('ka,ikja->ij', t1, cc.eris.ooov)
    Foo += 0.5 * einsum('jkab,ikab->ij', tau1, cc.eris.oovv)
    # Fov
    Fov  = cc.eris.fov.copy()
    Fov += einsum('jb,ijab->ia', t1, cc.eris.oovv)
    # Fvv
    Fvv  = cc.eris.fvv.copy()
    Fvv -= 0.5 * einsum('ib,ia->ab', cc.eris.fov, t1)
    Fvv += einsum('ic,iacb->ab', t1, cc.eris.ovvv)
    Fvv -= 0.5 * einsum('ijac,ijbc->ab', tau1, cc.eris.oovv)
    return Foo, Fov, Fvv

def cc_Woooo(cc, t1, t2, tau2):
    Wijkl  = einsum('la,ijka->ijkl', t1, cc.eris.ooov)
    Wijkl  = Wijkl - Wijkl.transpose(0,1,3,2)
    Wijkl += cc.eris.oooo.copy()
    Wijkl += 0.25 * einsum('klab,ijab->ijkl', tau2, cc.eris.oovv)
    return Wijkl

def cc_Wvvvv(cc, t1, t2, tau2):
    Wabcd  = einsum('ib,iacd->abcd', t1, cc.eris.ovvv)
    Wabcd  = Wabcd - Wabcd.transpose(1,0,2,3)
    Wabcd += cc.eris.vvvv.copy()
    Wabcd += 0.25 * einsum('ijab,ijcd->abcd', tau2, cc.eris.oovv)
    return Wabcd

def cc_Wovvo(cc, t1, t2, tau2):
    Wiabj  = -cc.eris.ovov.transpose(0,1,3,2)
    Wiabj += einsum('jc,iabc->iabj', t1, cc.eris.ovvv)
    Wiabj += einsum('ka,ikjb->iabj', t1, cc.eris.ooov)
    tmp = 0.5*t2 + einsum('jc,ka->jkca',t1,t1)
    Wiabj -= einsum('jkca,ikbc->iabj', tmp, cc.eris.oovv)
    return Wiabj

def cc_energy(cc, t1, t2):
    tau2 = cc_tau(t1,t2,1.0)
    ecc = einsum('ia,ia', cc.eris.fov, t1) \
        + 0.25 * einsum('ijab,ijab', cc.eris.oovv, tau2)
#     print('ea=',einsum('ia,ia', cc.eris.fov, t1))
#     print('eb=',0.25*einsum('ijab,ijab',cc.eris.oovv,t2))
#     print('ec=',0.25*einsum('ijab,ijab',cc.eris.oovv,tau2-t2))
    return ecc

def ccsd_update_t1(cc, t1, t2, Foo, Fov, Fvv):
    foo = Foo - np.diag(cc.eris.foo[range(cc.nocc),range(cc.nocc)])
    fvv = Fvv - np.diag(cc.eris.fvv[range(cc.nvir),range(cc.nvir)])
    fov = Fov
    t1new = cc.eris.fov.copy() 
    # t1
    t1new = cc.eris.fov.copy() \
          + einsum('ib,ab->ia', t1, fvv) \
          - einsum('ja,ji->ia', t1, foo) \
          - einsum('jb,jaib->ia', t1, cc.eris.ovov)
    # t2
    t1new += einsum('jb,ijab->ia', fov, t2)
    t1new -= 0.5 * einsum('ijbc,jabc->ia', t2, cc.eris.ovvv)
    t1new += 0.5 * einsum('jkab,kjib->ia', t2, cc.eris.ooov)    
    t1new /= cc.d1()
    return t1new

def ccsd_update_t2(cc, t1, t2, Foo, Fov, Fvv):
    foo = Foo - np.diag(cc.eris.foo[range(cc.nocc),range(cc.nocc)])
    fvv = Fvv - np.diag(cc.eris.fvv[range(cc.nvir),range(cc.nvir)])
    fov = Fov
    t2new = cc.eris.oovv.copy()
    # Pab
    ft_ab = fvv - 0.5 * einsum('ia,ib->ab', t1, fov)
    tmp1  = einsum('bc,ijac->ijab', ft_ab, t2)
    tmp1 -= einsum('ka,ijkb->ijab', t1, cc.eris.ooov)
    tmp1  = tmp1 - tmp1.transpose(0,1,3,2)
    t2new+= tmp1
    # Pij
    ft_ij = foo + 0.5 * einsum('ja,ia->ij', t1, fov)
    tmp1  = -einsum('kj,ikab->ijab', ft_ij, t2)
    tmp1 -= einsum('ic,jcab->ijab', t1, cc.eris.ovvv)
    tmp1  = tmp1 - tmp1.transpose(1,0,2,3)
    t2new+= tmp1
    # W
    tau2 = cc_tau(t1,t2,1.0)
    w = cc_Woooo(cc,t1,t2,tau2)
    t2new+= 0.5 * einsum('klab,klij->ijab', tau2, w)
    w = cc_Wvvvv(cc,t1,t2,tau2)
    t2new+= 0.5 * einsum('ijcd,abcd->ijab', tau2, w)
    w  = cc_Wovvo(cc,t1,t2,tau2)
    w  = einsum('ikac,kbcj->ijab', t2, w)
    w += einsum('ic,ka,kbjc->ijab', t1, t1, cc.eris.ovov)
    w = w - w.transpose(1,0,2,3)
    w = w - w.transpose(0,1,3,2)
    t2new += w
    # scale
    t2new /= cc.d2()
    return t2new

def getT1T2(cc,vec):
    no = cc.nocc
    nv = cc.nvir
    t0 = vec[0]
    t1 = vec[1:1+no*nv].reshape(no,nv).copy()
    ioff = 1+no*nv
    t2 = np.zeros((no,no,nv,nv))
    # i>j
    for i in range(cc.nocc):
        for j in range(i):
            for a in range(cc.nvir):
                for b in range(a):
                    t2[i,j,a,b] = vec[ioff]
                    t2[j,i,b,a] = vec[ioff]
                    t2[j,i,a,b] = -vec[ioff]
                    t2[i,j,b,a] = -vec[ioff]
                    ioff += 1
    return t0,t1,t2

def putT1T2(cc,t1,t2):
    no = cc.nocc
    nv = cc.nvir
    ndim = 1+no*nv+no*(no-1)*nv*(nv-1)/4
    hvec = np.zeros(ndim)
    hvec[1:1+no*nv] = t1.reshape(no*nv).copy()
    ioff = cc.nocc*cc.nvir+1
    for i in range(cc.nocc):
        for j in range(i):
            for a in range(cc.nvir):
    	        for b in range(a):
                    hvec[ioff] = t2[i,j,a,b]
                    ioff += 1
    return hvec

class CC(object):
    def __init__(self, no, nv, int1e, int2e, evec):
        self.mixing = 0.0
        self.ehf = 0.
	    # (K,N)
        self.nmo = no+nv
        self.nocc= no
        self.nvir= nv
        # maxcycle
        self.max_cycle = 100
        # E
        self.conv_tol = 1.e-10
        # T2
        self.conv_tol_rmst2 = 1e-5
        # RESULTS
        self.eccsd = None
        self.ept2 = None
        self.t1 = None
        self.t2 = None
        # INTEGRALS
        self.eris = lambda:None
        self.fock = int1e
        self.fock[range(self.nmo),range(self.nmo)] = evec
        self.eris.fdiag = evec
        # <pq||rs>
        nocc = self.nocc
        self.eris.foo = self.fock[:nocc,:nocc].copy()
        self.eris.fov = self.fock[:nocc,nocc:].copy()
        self.eris.fvv = self.fock[nocc:,nocc:].copy()
        self.eris.oooo = int2e[:nocc,:nocc,:nocc,:nocc].copy()
        self.eris.ooov = int2e[:nocc,:nocc,:nocc,nocc:].copy()
        self.eris.oovv = int2e[:nocc,:nocc,nocc:,nocc:].copy()
        self.eris.ovov = int2e[:nocc,nocc:,:nocc,nocc:].copy()
        self.eris.ovvv = int2e[:nocc,nocc:,nocc:,nocc:].copy()
        self.eris.vvvv = int2e[nocc:,nocc:,nocc:,nocc:].copy()

    def d1(self):
        nocc = self.nocc
        nvir = self.nvir
        mo_e = self.eris.fdiag
        eia  = mo_e[:nocc,None] - mo_e[None,nocc:]
        de   = eia.reshape((nocc,nvir))
        return de

    def d2(self):
        nocc = self.nocc
        nvir = self.nvir
        mo_e = self.eris.fdiag
        eia  = mo_e[:nocc,None] - mo_e[None,nocc:]
        de = eia.reshape(-1,1) + eia.reshape(-1)
        de = de.reshape((nocc,nvir,nocc,nvir)).transpose(0,2,1,3)
        return de

    def ccsd(self):

        nocc = self.nocc
        nvir = self.nvir
        self.t1 = np.zeros((nocc,nvir))
        self.t2 = np.zeros((nocc,nocc,nvir,nvir))
        eold = 0.0
        print('nocc,nvir=',nocc,nvir)

        for istep in range(self.max_cycle):
            Foo, Fov, Fvv = cc_Fpq(self, self.t1, self.t2)
            t1new = ccsd_update_t1(self, self.t1, self.t2, Foo, Fov, Fvv)
            t2new = ccsd_update_t2(self, self.t1, self.t2, Foo, Fov, Fvv)
            eccsd = cc_energy(self, t1new, t2new)
            # save
            self.eccsd = eccsd
            if istep == 0: self.ept2 = eccsd
            print('istep = %d, Ecorr(CCSD) = %.15g, dE = %.9g'\
                  %(istep, eccsd, eccsd - eold))            
            if abs(eccsd-eold) < self.conv_tol:
                break
            # update
            eold = eccsd
            self.t1 = self.mixing*self.t1 + (1.0-self.mixing)*t1new
            self.t2 = self.mixing*self.t2 + (1.0-self.mixing)*t2new
        return self.ept2, self.eccsd, self.t1, self.t2

def get_eriStateSpace(matO,matV,eOeff,eVeff,v1eff,v2spinA):
    # Key:
    # matO = np.zeros((sbas,neffO)) # <I|p|0>
    # matV = np.zeros((sbas,neffV)) # <A|p^+|0>
    matX = np.hstack([matO,matV.conj()]) # matX = (<I|p|0>,<0|p|A>), matX.conj() = (<0|p^+|I>,<A|p^+|0>)
    evec = np.hstack([eOeff,eVeff])   
    tmp = np.einsum('ijkl,ip->pjkl',v2spinA,matX.conj())
    tmp = np.einsum('pjkl,jq->pqkl',tmp,matX.conj())
    tmp = np.einsum('pqkl,kr->pqrl',tmp,matX)
    eri = np.einsum('pqrl,ls->pqrs',tmp,matX)
    fock = np.einsum('ij,ip,jq->pq',v1eff,matX.conj(),matX) # What about effective interaction?
    return fock,eri,evec

def ccDriver(mol,mf,e_hf,mc,e_casscf,ifHartreeFock,ifSpinAverage,debug=False):
    print('ccDriver: ifHartreeFock=',ifHartreeFock,' ifSpinAverage=',ifSpinAverage)
    # Setup information
    h1spin0,h2spin0,h2spin0A,v1spin,v2spin,v2spinA,dm1full,v1eff,e0dyall = diagPT.setup_integrals(mol,mf,e_hf,mc,e_casscf,ifHartreeFock,ifSpinAverage,debug)
    ptinfo0 = diagPT.setup_ptinfo0(mol,h1spin0,h2spin0A,v1spin,v2spinA,debug)  
    nbas,sbas,sabasis,H0,V,vbas,H0n,Vn,neff,neffex,e0ex,e0gs,e1gs,v0gs,v0gs_full,v0ex_full = ptinfo0
    ptinfo1 = diagPT.get_ptinfo1(mol, ptinfo0)
    mat0,matO,matO2,matO3,matV,matV2,matV3,eOeff,eVeff,eO2eff,eV2eff,emex,eai,eabij,eV2O2eff,eV2effO2,eOVm,Dmex,Dai,Dabij,DV2O2eff,DV2effO2,DOVm = ptinfo1
    # CC
    fock,eri,evec = get_eriStateSpace(matO,matV,eOeff,eVeff,v1eff,v2spinA)
    neffO = eOeff.shape[0]
    neffV = eVeff.shape[0]
    # Only single
    mcc = CC(neffO, neffV, fock, np.zeros_like(eri), evec)
    mcc.max_cycle = 100
    ept2A,eccA,t1ccA,t2ccA = mcc.ccsd()
    # Only double
    mcc = CC(neffO, neffV, np.zeros_like(fock), eri, evec)
    mcc.max_cycle = 100
    ept2B,eccB,t1ccB,t2ccB = mcc.ccsd()
    # single + double
    mcc = CC(neffO, neffV, fock, eri, evec)
    mcc.max_cycle = 100
    ept2C,eccC,t1ccC,t2ccC = mcc.ccsd()
    return ept2A,eccA,ept2B,eccB,ept2C,eccC
