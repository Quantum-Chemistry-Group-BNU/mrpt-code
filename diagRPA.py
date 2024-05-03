import scipy
import numpy as np
import diagPT
from opt_einsum import contract as einsum

def rpaDriver(mol,mf,e_hf,mc,e_casscf,ifHartreeFock,ifSpinAverage,ifdRPA=False,debug=False):
    print('\nrpaDriver: ifHartreeFock=',ifHartreeFock,' ifSpinAverage=',ifSpinAverage,' dRPA=',ifdRPA)
    # Setup information
    h1spin0,h2spin0,h2spin0A,v1spin,v2spin,v2spinA,dm1full,v1eff,e0dyall = diagPT.setup_integrals(mol,mf,e_hf,mc,e_casscf,ifHartreeFock,ifSpinAverage,debug)
    ptinfo0 = diagPT.setup_ptinfo0(mol,h1spin0,h2spin0A,v1spin,v2spinA,e0dyall,debug)  
    nbas,sbas,sabasis,H0,V,vbas,H0n,Vn,neff,neffex,e0ex,e0gs,e1gs,v0gs,v0gs_full,v0ex_full = ptinfo0
    ptinfo1 = diagPT.get_ptinfo1(mol, ptinfo0)
    mat0,matO,matO2,matO3,matV,matV2,matV3,eOeff,eVeff,eO2eff,eV2eff,emex,eai,eabij,eV2O2eff,eV2effO2,eOVm,Dmex,Dai,Dabij,DV2O2eff,DV2effO2,DOVm = ptinfo1
    if debug:
        print('neffex=',neffex)
        print('e0gs=',e0gs)
        print('emex=',emex)
        
    # Setup RPA matrix
    cmat = np.zeros((sbas,sbas,neffex*2))
    cmat[:,:,:neffex] = mat0
    cmat[:,:,neffex:] = mat0.transpose(1,0,2)
    V2d = einsum('ijkl,ikN,ljM->NM',v2spin,cmat,cmat)
    V2x = einsum('ijkl,ikN,ljM->NM',v2spinA,cmat,cmat)
    if ifdRPA:
        Vbar = V2d
    else:
        Vbar = V2x
    # H = [[A,B],[B,A]]
    HeffRPA = np.diag(np.hstack((emex,emex))) + Vbar
    Amat = HeffRPA[:neffex,:neffex]
    Bmat = HeffRPA[:neffex,neffex:]
    Cmat = HeffRPA[neffex:,:neffex]
    Dmat = HeffRPA[neffex:,neffex:]
    if debug:
        print('Check ABCD:')
        print(np.linalg.norm(Amat - Amat.T.conj()))
        print(np.linalg.norm(Bmat - Bmat.T))
        print(np.linalg.norm(Bmat - Cmat.conj()))
        print(np.linalg.norm(Dmat - Amat.conj()))
    SRPA = np.diag(np.hstack((np.ones_like(emex),-np.ones_like(emex))))
    eRPA,vRPA = scipy.linalg.eig(HeffRPA,SRPA) 

    imagmax = np.max(np.abs(eRPA.imag)) # check triplet instablity
    if imagmax > 1.e-8:
        print('error: imagmax is too large! imagmax=',imagmax)
        #return [0]
    pindex = np.argwhere(eRPA > 1.e-10).reshape(-1)
    print('neffex=',neffex,' no.(w>0)=',len(eRPA[pindex]))
    # if neffex != len(pindex):
    #     print('warning: wRPA=',eRPA)
    #     print('        diagA=',Amat.diagonal()) 
    eRPAc = 1/2*(np.sum(eRPA[pindex]) - np.trace(Amat))
    eps = 1.e-20
    wm0n0 = (emex.reshape(-1,1) + emex.reshape(-1)) + eps
    if ifdRPA: 
        eRPAc2 = -1/2*np.sum(Bmat**2/wm0n0)
        eRPAcn = eRPAc - eRPAc2
        eRPAsum = eRPAc
    else:
        V2vvoo = einsum('pqrs,pa,qb,ri,sj->abij',v2spinA,matV,matV,matO,matO)
        eRPAc2a = -1/2*np.sum(Bmat**2/wm0n0) 
        eRPAc2b = +1/4*einsum('abij,abij->',V2vvoo**2,Dabij)
        eRPAc2 = eRPAc2a + eRPAc2b
        eRPAcn = eRPAc + 1/2*np.sum(Bmat**2/wm0n0)
        eRPAsum = eRPAc + eRPAc2b
    return eRPAsum,eRPAc2,eRPAcn,emex,Amat,Bmat,eRPA,vRPA,V2d,V2x

def SOSEX(rpainfo):
    eRPAsum,eRPAc2,eRPAcn,emex,Amat,Bmat,eRPA,vRPA,V2d,V2x = rpainfo
    # find the positive eigenvalues
    pindex = np.argwhere(eRPA > 1.e-10).reshape(-1)
    dim = Amat.shape[0]
    assert(len(pindex) == dim)
    xy = vRPA[:,index]
    x = xy[:dim]
    y = xy[dim:]
    t = y.dot(scipy.linalg.inv(x))
    edRPAc = np.trace(Bmat.dot(t))/2
    eSOSEX = np.trace(V2x[:dim,dim:].dot(t))/2
    return edRPAc,eSOSEX

def drpaDriver(mol,mf,e_hf,mc,e_casscf,ifHartreeFock,ifSpinAverage,debug=False):
    print('\ndrpaDriver: ifHartreeFock=',ifHartreeFock,' ifSpinAverage=',ifSpinAverage)
    # Setup information
    h1spin0,h2spin0,h2spin0A,v1spin,v2spin,v2spinA,dm1full,v1eff,e0dyall = diagPT.setup_integrals(mol,mf,e_hf,mc,e_casscf,ifHartreeFock,ifSpinAverage,debug)
    ptinfo0 = diagPT.setup_ptinfo0(mol,h1spin0,h2spin0A,v1spin,v2spinA,e0dyall,debug)  
    nbas,sbas,sabasis,H0,V,vbas,H0n,Vn,neff,neffex,e0ex,e0gs,e1gs,v0gs,v0gs_full,v0ex_full = ptinfo0
    ptinfo1 = diagPT.get_ptinfo1(mol, ptinfo0)
    mat0,matO,matO2,matO3,matV,matV2,matV3,eOeff,eVeff,eO2eff,eV2eff,emex,eai,eabij,eV2O2eff,eV2effO2,eOVm,Dmex,Dai,Dabij,DV2O2eff,DV2effO2,DOVm = ptinfo1
    if debug:
        print('neffex=',neffex)
        print('e0gs=',e0gs)
        print('emex=',emex)

    #------------------------------------------------------
    # Select the excitation manifold with the same (Na,Nb)
    #------------------------------------------------------
    nbas = mol.nao
    sbas = 2*nbas
    neff = H0n.shape[0]
    neffex = neff-1        
    neleca = (mol.nelectron+mol.spin)//2
    nelecb = (mol.nelectron-mol.spin)//2
    sval = (neleca-nelecb)/2
    s2target = sval*(sval+1.0)
    namat,nbmat = exactdiag.get_nanb(nbas)
    s2mat = exactdiag.get_s2(nbas)
    naexp = einsum('ik,ij,jk->k',v0ex_full.conj(),namat,v0ex_full)
    nbexp = einsum('ik,ij,jk->k',v0ex_full.conj(),nbmat,v0ex_full)
    s2exp = einsum('ik,ij,jk->k',v0ex_full.conj(),s2mat,v0ex_full)
    idx = 0
    index = []
    for i in range(neffex):
        if debug: print('i=',i,' <Na>=',naexp[i],' <Nb>=',nbexp[i],' <S2>=',s2exp[i])
        if abs(naexp[i]-neleca)<1.e-4:
            index.append(i)
    # Selection
    neffex = len(index)
    mat0 = mat0[:,:,index]
    emex = emex[index]
    if debug:
        print('index=',index)
        print('emex=',emex)
    #------------------------------------------------------
    
    # Setup RPA matrix
    cmat = np.zeros((sbas,sbas,neffex*2))
    cmat[:,:,:neffex] = mat0
    cmat[:,:,neffex:] = mat0.transpose(1,0,2)
    V2d = einsum('ijkl,ikN,ljM->NM',v2spin,cmat,cmat)
    V2x = einsum('ijkl,ikN,ljM->NM',v2spinA,cmat,cmat)
    Vbar = V2d
    # H = [[A,B],[B,A]]
    HeffRPA = np.diag(np.hstack((emex,emex))) + Vbar
    Amat = HeffRPA[:neffex,:neffex]
    Bmat = HeffRPA[:neffex,neffex:]
    Cmat = HeffRPA[neffex:,:neffex]
    Dmat = HeffRPA[neffex:,neffex:]
    if debug:
        print('Check ABCD:')
        print(np.linalg.norm(Amat - Amat.T.conj()))
        print(np.linalg.norm(Bmat - Bmat.T))
        print(np.linalg.norm(Bmat - Cmat.conj()))
        print(np.linalg.norm(Dmat - Amat.conj()))
    SRPA = np.diag(np.hstack((np.ones_like(emex),-np.ones_like(emex))))
    eRPA,vRPA = scipy.linalg.eig(HeffRPA,SRPA) 

    imagmax = np.max(np.abs(eRPA.imag)) # check triplet instablity
    if imagmax > 1.e-8:
        print('error: imagmax is too large! imagmax=',imagmax)
        #print('Amat=\n',Amat)
        #print('Bmat=\n',Bmat)
        #return [0]
    pindex = np.argwhere(eRPA > 1.e-10).reshape(-1)
    print('neffex=',neffex,' no.(w>0)=',len(eRPA[pindex]))
    if neffex != len(pindex):
        print('warning: wRPA=',eRPA)
        print('        diagA=',Amat.diagonal()) 
    eRPAc = 1/2*(np.sum(eRPA[pindex]) - np.trace(Amat))
    eps = 1.e-20
    wm0n0 = (emex.reshape(-1,1) + emex.reshape(-1)) + eps

    eRPAc2 = -1/2*np.sum(Bmat**2/wm0n0)
    eRPAcn = eRPAc - eRPAc2
    eRPAsum = eRPAc
    return eRPAsum,eRPAc2,eRPAcn,emex,Amat,Bmat,eRPA,vRPA,V2d,V2x

def pprpaDriver(mol,mf,e_hf,mc,e_casscf,ifHartreeFock,ifSpinAverage,debug=False):
    print('\npprpaDriver: ifHartreeFock=',ifHartreeFock,' ifSpinAverage=',ifSpinAverage)
    # Setup information
    h1spin0,h2spin0,h2spin0A,v1spin,v2spin,v2spinA,dm1full,v1eff,e0dyall = diagPT.setup_integrals(mol,mf,e_hf,mc,e_casscf,ifHartreeFock,ifSpinAverage,debug)
    ptinfo0 = diagPT.setup_ptinfo0(mol,h1spin0,h2spin0A,v1spin,v2spinA,e0dyall,debug)  
    nbas,sbas,sabasis,H0,V,vbas,H0n,Vn,neff,neffex,e0ex,e0gs,e1gs,v0gs,v0gs_full,v0ex_full = ptinfo0
    ptinfo1 = diagPT.get_ptinfo1(mol, ptinfo0)
    mat0,matO,matO2,matO3,matV,matV2,matV3,eOeff,eVeff,eO2eff,eV2eff,emex,eai,eabij,eV2O2eff,eV2effO2,eOVm,Dmex,Dai,Dabij,DV2O2eff,DV2effO2,DOVm = ptinfo1
    if debug:
        print('neffex=',neffex)
        print('e0gs=',e0gs)
        print('emex=',emex)

    dim1 = len(eV2eff) #matV2.shape[-1]
    dim2 = len(eO2eff) #matO2.shape[-1]
    eV2 = eV2eff + e0gs
    eO2 = e0gs - eO2eff
    # print('eV2=',eV2)
    # print('eO2=',eO2)
    # print('eV2eff=',eV2eff) # En[N+2]-E0[N]
    # print('eO2eff=',eO2eff) # E0[N]-En[N-2]
    twomu = (eV2eff[0]+eO2eff[0])/2 # 2*mu
    eV2eff2 = eV2eff - twomu # En[N+2]-E0[N]-2*mu
    eO2eff2 = -(eO2eff - twomu) # -(E0[N]-En[N-2]-2*mu)=En[n-2]-E0[N]+2*mu
    if debug:
        print('eV2eff2=',eV2eff2) 
        print('eO2eff2=',eO2eff2) 
    
    # Setup RPA matrix
    cmat = np.zeros((sbas,sbas,dim1+dim2))
    cmat[:,:,:dim1] = matV2 # <A|p^+q^+|0>
    cmat[:,:,dim1:] = matO2.transpose(1,0,2) # <I|qp|0>=<0|pq|I>^*
    Vbar = 1/4*einsum('ijkl,ijN,klM->NM',v2spinA,cmat,cmat) # <ij||kl>
    HeffRPA = np.diag(np.hstack((eV2eff2,eO2eff2))) + Vbar
    Amat = HeffRPA[:dim1,:dim1]
    Bmat = HeffRPA[:dim1,dim1:]
    Cmat = HeffRPA[dim1:,dim1:]
    SRPA = np.diag(np.hstack((np.ones(dim1),-np.ones(dim2))))
    eRPA,vRPA = scipy.linalg.eig(HeffRPA,SRPA) 
    if debug:
        print('ePPRPA=',eRPA)    
    imagmax = np.max(np.abs(eRPA.imag)) # check triplet instablity
    if imagmax > 1.e-8:
        print('error: imagmax is too large! imagmax=',imagmax)
        #return [0]
    pindex = np.argwhere(eRPA > 1.e-20).reshape(-1)
    mindex = np.argwhere(eRPA < 0.0).reshape(-1)
    print('dim1,dim2=',dim1,dim2,' no.(w>0)=',len(pindex),' no.(w<0)=',len(mindex))
    eRPAc1 = np.sum(eRPA[pindex]) - np.trace(Amat)
    eRPAc2 = -np.sum(eRPA[mindex]) - np.trace(Cmat)
    print('eRPAc1,eRPAc2=',eRPAc1,eRPAc2)

    # PT2
    Bmat = Vbar[:dim1,dim1:]
    bvec = Bmat.reshape(-1)
    A = np.kron(np.diag(eV2eff2),np.identity(dim2)) \
        + np.kron(np.identity(dim1),np.diag(eO2eff2)) 
    T2 = np.linalg.solve(A,-bvec)
    ePT2c = T2.dot(bvec)
    print('ePT2c=',ePT2c)
    return eRPAc1,ePT2c

#########################
# Single Reference Case #
#########################
def rpaDriverSR(mol,mf,e_hf,ifdRPA,debug=False):
    print('\nrpaDriverSR: ifdRPA=',ifdRPA)
    mc = mf
    e_casscf = 0.0
    h1spin0,h2spin0,h2spin0A,v1spin,v2spin,v2spinA,dm1full,v1eff,e0dyall = diagPT.setup_integrals(mol,mf,e_hf,mc,e_casscf,True,False,debug)
    norb = mol.nao
    nc = mol.nelectron//2
    no = 0
    nv = norb - nc - no
    if debug:
        print('nc,nv=',nc,nv)
    nc = 2*nc
    nv = 2*nv
    nph = nv*nc
    npp = nv*(nv-1)//2
    nhh = nc*(nc-1)//2
    h1spin = h1spin0 + v1spin
    h2spin = h2spin0 + v2spin
    h2spinA = h2spin0A + v2spinA
    fock = h1spin + einsum('pqrs,qs->pr',h2spinA,dm1full)
    fcc = fock[:nc,:nc]
    fvv = fock[nc:,nc:]
    # ph-RPA
    Hph = np.zeros((nph*2,nph*2))
    Sph = np.zeros_like(Hph)
    Sph[:nph,:nph] = np.identity(nph)
    Sph[nph:,nph:] = -np.identity(nph)
    Delta = einsum('ab,ij->aibj',fvv,np.identity(nc)) - einsum('ab,ij->aibj',np.identity(nv),fcc)
    Delta = Delta.reshape(nph,nph)
    if not ifdRPA:
        Va = einsum('ajib->aibj',h2spinA[nc:,:nc,:nc,nc:]).reshape(nph,nph)
        Vb = einsum('abij->aibj',h2spinA[nc:,nc:,:nc,:nc]).reshape(nph,nph)
    else:
        Va = einsum('ajib->aibj',h2spin[nc:,:nc,:nc,nc:]).reshape(nph,nph)
        Vb = einsum('abij->aibj',h2spin[nc:,nc:,:nc,:nc]).reshape(nph,nph)
    Amat = Delta + Va
    Bmat = Vb
    Hph[:nph,:nph] = Amat
    Hph[nph:,nph:] = Amat
    Hph[:nph,nph:] = Bmat
    Hph[nph:,:nph] = Bmat    
    eRPA,vRPA = scipy.linalg.eig(Hph,Sph)
    imagmax = np.max(np.abs(eRPA.imag)) # check triplet instablity
    if imagmax > 1.e-8:
        print('error: imagmax of ph-RPA is too large! imagmax=',imagmax)
    pindex = np.argwhere(eRPA > 1.e-10).reshape(-1)
    eRPAph = 1/2*(np.sum(eRPA[pindex]) - np.trace(Amat))
    print('eRPAph=',eRPAph)

    if not ifdRPA:
        # PT2
        Bmat = Vb
        bvec = Bmat.reshape(-1)
        eai = (np.diag(fvv).reshape(-1,1) - np.diag(fcc)).reshape(-1)
        A = np.kron(np.diag(eai),np.identity(nph)) \
            + np.kron(np.identity(nph),np.diag(eai)) 
        T2 = np.linalg.solve(A,-bvec)
        ePT2c = T2.dot(bvec)/4
        print('ePT2c=',ePT2c)
        eRPAph = eRPAph-ePT2c # corrected
        print('eRPAph=',eRPAph)
    return eRPAph

import scipy
from opt_einsum import contract as einsum

def pprpaDriverSR(mol,mf,e_hf,debug=False):
    print('\npprpaDriverSR')
    mc = mf
    e_casscf = 0.0
    h1spin0,h2spin0,h2spin0A,v1spin,v2spin,v2spinA,dm1full,v1eff,e0dyall = diagPT.setup_integrals(mol,mf,e_hf,mc,e_casscf,True,False,debug)
    norb = mol.nao
    nc = mol.nelectron//2
    no = 0
    nv = norb - nc - no
    if debug:
        print('nc,nv=',nc,nv)
    nc = 2*nc
    nv = 2*nv
    nph = nv*nc
    npp = nv*(nv-1)//2
    nhh = nc*(nc-1)//2
    h1spin = h1spin0 + v1spin
    h2spin = h2spin0 + v2spin
    h2spinA = h2spin0A + v2spinA
    fock = h1spin + einsum('pqrs,qs->pr',h2spinA,dm1full)
    if debug:
        print('h1spinA:\n',h1spin[::2,::2])
        print('fockA:\n',fock[::2,::2])
        print('fockB:\n',fock[1::2,1::2])
    fcc = fock[:nc,:nc]
    fvv = fock[nc:,nc:]
    # pp-RPA
    Hpphh = np.zeros((npp+nhh,npp+nhh))
    Spphh = np.zeros_like(Hpphh)
    Spphh[:npp,:npp] = np.identity(npp)
    Spphh[npp:,npp:] = -np.identity(nhh)
    mu = (fcc[nc-1,nc-1] + fvv[0,0])/2
    Amat = np.zeros((npp,npp))
    Bmat = np.zeros((npp,nhh))
    Cmat = np.zeros((nhh,nhh))
    DeltaA = np.zeros((npp,npp))
    DeltaC = np.zeros((nhh,nhh))
    idx = 0
    for a in range(nv):
        for b in range(a):
            DeltaA[idx,idx] = fvv[a,a]+fvv[b,b]-2*mu
            jdx = 0
            for c in range(nv):
                for d in range(c):
                    Amat[idx,jdx] += h2spinA[nc+a,nc+b,nc+c,nc+d]
                    jdx += 1
            jdx = 0
            for i in range(nc):
                for j in range(i):
                    Bmat[idx,jdx] = h2spinA[nc+a,nc+b,i,j]
                    jdx += 1
            idx += 1
    idx = 0
    for i in range(nc):
        for j in range(i):
            DeltaC[idx,idx] = -fcc[i,i]-fcc[j,j]+2*mu
            jdx = 0
            for k in range(nc):
                for l in range(k):
                    Cmat[idx,jdx] += h2spinA[i,j,k,l]
                    jdx += 1
            idx += 1
    Amat += DeltaA
    Cmat += DeltaC    
    Hpphh[:npp,:npp] = Amat
    Hpphh[:npp,npp:] = Bmat
    Hpphh[npp:,:npp] = Bmat.T.conj()
    Hpphh[npp:,npp:] = Cmat
    eRPA,vRPA = scipy.linalg.eig(Hpphh,Spphh)    
    imagmax = np.max(np.abs(eRPA.imag)) # check triplet instablity
    if imagmax > 1.e-8:
        print('error: imagmax of pp-RPA is too large! imagmax=',imagmax)
    pindex = np.argwhere(eRPA > 1.e-10).reshape(-1)
    mindex = np.argwhere(eRPA < 0.0).reshape(-1)    
    eRPApp = np.sum(eRPA[pindex]) - np.trace(Amat)
    eRPAhh = -np.sum(eRPA[mindex]) - np.trace(Cmat)
    print('eRPApp=',eRPApp,' eRPAhh=',eRPAhh)    
    # PT2
    bvec = Bmat.T.reshape(-1)
    A = np.kron(np.identity(nhh),DeltaA) \
        + np.kron(DeltaC,np.identity(npp)) 
    T2 = np.linalg.solve(A,-bvec)
    ePT2c = T2.dot(bvec)
    print('ePT2c=',ePT2c)
    return eRPApp