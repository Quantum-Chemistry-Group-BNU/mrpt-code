from pyscf import fci
import numpy as np
#from numpy import einsum as einsum
from opt_einsum import contract as einsum

# <i^+j>
def genRDM1act(no,neleca,nelecb,ci0):
    dm1act = np.zeros((2*no,2*no))
    for i in range(2*no):
        for j in range(2*no):
            nea,neb = neleca,nelecb
            # apply j
            kj = j//2
            sj = j%2
            if sj == 0:
                tmp = fci.addons.des_a(ci0, no, (nea,neb), kj)
                nea -= 1
            else:
                tmp = fci.addons.des_b(ci0, no, (nea,neb), kj)
                neb -= 1
            if nea<0 or neb<0: continue
            # apply i^+
            ki = i//2
            si = i%2
            if si == 0:
                tmp = fci.addons.cre_a(tmp, no, (nea,neb), ki)
                nea += 1
            else:
                tmp = fci.addons.cre_b(tmp, no, (nea,neb), ki)
                neb += 1
            if nea<0 or neb<0: continue
            # <i^+j>
            if nea == neleca and neb == nelecb:
                dm1act[i,j] = np.dot(tmp.flatten(), ci0.flatten())
    return dm1act


# <i^+j^+kl>
def genRDM2act(no,neleca,nelecb,ci0):
    dm2act = np.zeros((2*no,2*no,2*no,2*no))
    for i in range(2*no):
        for j in range(2*no):
            for k in range(2*no):
                for l in range(2*no):
                    nea,neb = neleca,nelecb
                    # apply l
                    kl = l//2
                    sl = l%2
                    if sl == 0:
                        tmp = fci.addons.des_a(ci0, no, (nea,neb), kl)
                        nea -= 1
                    else:
                        tmp = fci.addons.des_b(ci0, no, (nea,neb), kl)
                        neb -= 1
                    if nea<0 or neb<0: continue
                    # apply k
                    kk = k//2
                    sk = k%2
                    if sk == 0:
                        tmp = fci.addons.des_a(tmp, no, (nea,neb), kk)
                        nea -= 1
                    else:
                        tmp = fci.addons.des_b(tmp, no, (nea,neb), kk)
                        neb -= 1
                    if nea<0 or neb<0: continue
                    # apply j^+
                    kj = j//2
                    sj = j%2
                    if sj == 0:
                        tmp = fci.addons.cre_a(tmp, no, (nea,neb), kj)
                        nea += 1
                    else:
                        tmp = fci.addons.cre_b(tmp, no, (nea,neb), kj)
                        neb += 1
                    if nea<0 or neb<0: continue
                    # apply i^+
                    ki = i//2
                    si = i%2
                    if si == 0:
                        tmp = fci.addons.cre_a(tmp, no, (nea,neb), ki)
                        nea += 1
                    else:
                        tmp = fci.addons.cre_b(tmp, no, (nea,neb), ki)
                        neb += 1
                    if nea<0 or neb<0: continue
                    if nea == neleca and neb == nelecb:
                        dm2act[i,j,k,l] = np.dot(tmp.flatten(), ci0.flatten())
    return dm2act


# <i^+j^+k^+lmn>
def genRDM3act(no,neleca,nelecb,ci0):
    dm3act = np.zeros((2*no,2*no,2*no,2*no,2*no,2*no))
    # <i^+j^+k^+lmn> (i>j>k,l>m>n)
    for i in range(2*no):
        for j in range(i):
            for k in range(j):
                for l in range(2*no):
                    for m in range(l):
                        for n in range(m):
                            nea,neb = neleca,nelecb
                            # apply n
                            kn = n//2
                            sn = n%2
                            if sn == 0:
                                tmp = fci.addons.des_a(ci0, no, (nea,neb), kn)
                                nea -= 1
                            else:
                                tmp = fci.addons.des_b(ci0, no, (nea,neb), kn)
                                neb -= 1
                            if nea<0 or neb<0: continue
                            # apply m
                            km = m//2
                            sm = m%2
                            if sm == 0:
                                tmp = fci.addons.des_a(tmp, no, (nea,neb), km)
                                nea -= 1
                            else:
                                tmp = fci.addons.des_b(tmp, no, (nea,neb), km)
                                neb -= 1
                            if nea<0 or neb<0: continue
                            # apply l
                            kl = l//2
                            sl = l%2
                            if sl == 0:
                                tmp = fci.addons.des_a(tmp, no, (nea,neb), kl)
                                nea -= 1
                            else:
                                tmp = fci.addons.des_b(tmp, no, (nea,neb), kl)
                                neb -= 1
                            if nea<0 or neb<0: continue
                            # apply k^+
                            kk = k//2
                            sk = k%2
                            if sk == 0:
                                tmp = fci.addons.cre_a(tmp, no, (nea,neb), kk)
                                nea += 1
                            else:
                                tmp = fci.addons.cre_b(tmp, no, (nea,neb), kk)
                                neb += 1
                            if nea<0 or neb<0: continue
                            # apply j^+
                            kj = j//2
                            sj = j%2
                            if sj == 0:
                                tmp = fci.addons.cre_a(tmp, no, (nea,neb), kj)
                                nea += 1
                            else:
                                tmp = fci.addons.cre_b(tmp, no, (nea,neb), kj)
                                neb += 1
                            if nea<0 or neb<0: continue
                            # apply i^+
                            ki = i//2
                            si = i%2
                            if si == 0:
                                tmp = fci.addons.cre_a(tmp, no, (nea,neb), ki)
                                nea += 1
                            else:
                                tmp = fci.addons.cre_b(tmp, no, (nea,neb), ki)
                                neb += 1
                            if nea<0 or neb<0: continue
                            if nea == neleca and neb == nelecb:
                                dm3act[i,j,k,l,m,n] = np.dot(tmp.flatten(), ci0.flatten())
    # <i^+j^+k^+lmn> (i>j>k,l>m>n)
    dm3act = dm3act + dm3act.transpose(2,0,1,3,4,5) + dm3act.transpose(1,2,0,3,4,5) \
            - dm3act.transpose(1,0,2,3,4,5) - dm3act.transpose(0,2,1,3,4,5) - dm3act.transpose(2,1,0,3,4,5) 
    dm3act = dm3act + dm3act.transpose(0,1,2,5,3,4) + dm3act.transpose(0,1,2,4,5,3) \
            - dm3act.transpose(0,1,2,4,3,5) - dm3act.transpose(0,1,2,3,5,4) - dm3act.transpose(0,1,2,5,4,3)
    return dm3act

# <i^+j^+k^+l^+mnpq>
def genRDM4act(no,neleca,nelecb,ci0):
    dm4act = np.zeros((2*no,2*no,2*no,2*no,2*no,2*no,2*no,2*no))
    for i in range(2*no):
        for j in range(2*no):
            for k in range(2*no):
                for l in range(2*no):
                    for m in range(2*no):
                        for n in range(2*no):
                            for p in range(2*no):
                                for q in range(2*no):
                                    nea,neb = neleca,nelecb
                                    # apply q
                                    kq = q//2
                                    sq = q%2
                                    if sq == 0:
                                        tmp = fci.addons.des_a(ci0, no, (nea,neb), kq)
                                        nea -= 1
                                    else:
                                        tmp = fci.addons.des_b(ci0, no, (nea,neb), kq)
                                        neb -= 1
                                    if nea<0 or neb<0: continue
                                    # apply p
                                    kp = p//2
                                    sp = p%2
                                    if sp == 0:
                                        tmp = fci.addons.des_a(tmp, no, (nea,neb), kp)
                                        nea -= 1
                                    else:
                                        tmp = fci.addons.des_b(tmp, no, (nea,neb), kp)
                                        neb -= 1
                                    if nea<0 or neb<0: continue
                                    # apply n
                                    kn = n//2
                                    sn = n%2
                                    if sn == 0:
                                        tmp = fci.addons.des_a(tmp, no, (nea,neb), kn)
                                        nea -= 1
                                    else:
                                        tmp = fci.addons.des_b(tmp, no, (nea,neb), kn)
                                        neb -= 1
                                    if nea<0 or neb<0: continue
                                    # apply m
                                    km = m//2
                                    sm = m%2
                                    if sk == 0:
                                        tmp = fci.addons.des_a(tmp, no, (nea,neb), km)
                                        nea -= 1
                                    else:
                                        tmp = fci.addons.des_b(tmp, no, (nea,neb), km)
                                        neb -= 1
                                    if nea<0 or neb<0: continue
                                    # apply l^+
                                    kl = l//2
                                    sl = l%2
                                    if sl == 0:
                                        tmp = fci.addons.cre_a(tmp, no, (nea,neb), kl)
                                        nea += 1
                                    else:
                                        tmp = fci.addons.cre_b(tmp, no, (nea,neb), kl)
                                        neb += 1
                                    if nea<0 or neb<0: continue
                                    # apply k^+
                                    kk = k//2
                                    sk = k%2
                                    if sk == 0:
                                        tmp = fci.addons.cre_a(tmp, no, (nea,neb), kk)
                                        nea += 1
                                    else:
                                        tmp = fci.addons.cre_b(tmp, no, (nea,neb), kk)
                                        neb += 1
                                    if nea<0 or neb<0: continue
                                    # apply j^+
                                    kj = j//2
                                    sj = j%2
                                    if sj == 0:
                                        tmp = fci.addons.cre_a(tmp, no, (nea,neb), kj)
                                        nea += 1
                                    else:
                                        tmp = fci.addons.cre_b(tmp, no, (nea,neb), kj)
                                        neb += 1
                                    if nea<0 or neb<0: continue
                                    # apply i^+
                                    ki = i//2
                                    si = i%2
                                    if si == 0:
                                        tmp = fci.addons.cre_a(tmp, no, (nea,neb), ki)
                                        nea += 1
                                    else:
                                        tmp = fci.addons.cre_b(tmp, no, (nea,neb), ki)
                                        neb += 1
                                    if nea<0 or neb<0: continue
                                    if nea == neleca and neb == nelecb:
                                        dm4act[i,j,k,l,m,n,p,q] = np.dot(tmp.flatten(), ci0.flatten())
    return dm4act


def getRDM12full(nc,no,norb,ifHartreeFock,neleca,nelecb,ci):

    dm1core = np.identity(2*nc)
    dm2core = einsum('il,jk->ijkl',dm1core,dm1core) \
            -einsum('ik,jl->ijkl',dm1core,dm1core)
    
    # <i^+j>
    dm1full = np.zeros((2*norb,2*norb))
    dm1full[:2*nc,:2*nc] = dm1core
    # <i^+j^+kl>
    dm2full = np.zeros((2*norb,2*norb,2*norb,2*norb))
    dm2full[:2*nc,:2*nc,:2*nc,:2*nc] = dm2core
    
    if not ifHartreeFock:
        #
        # Add active space part
        #
        dm1act = genRDM1act(no,neleca,nelecb,ci)
        dm2act = genRDM2act(no,neleca,nelecb,ci)
        # dm1
        dm1full[2*nc:2*nc+2*no,2*nc:2*nc+2*no] = dm1act
        # dm2
        dm2full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = dm2act # 1111
        dm2full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum('ik,jl->ijkl',dm1core,dm1act) # 0101
        dm2full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] =  einsum('il,jk->ijkl',dm1core,dm1act) # 0110
        dm2full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] =  einsum('jk,il->ijkl',dm1core,dm1act) # 1001
        dm2full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum('jl,ik->ijkl',dm1core,dm1act) # 1010

    ph_cu = dm1full
    hp_cu = np.identity(2*norb) - dm1full
    return dm1act,dm2act,dm1full,dm2full,ph_cu,hp_cu


def getRDM123full(nc,no,norb,ifHartreeFock,neleca,nelecb,ci):

    dm1core = np.identity(2*nc)
    dm2core = einsum('il,jk->ijkl',dm1core,dm1core) \
            -einsum('ik,jl->ijkl',dm1core,dm1core)
    dm3core = einsum("in,jm,kl->ijklmn",dm1core,dm1core,dm1core) \
            -einsum("in,jl,km->ijklmn",dm1core,dm1core,dm1core) \
            -einsum("im,jn,kl->ijklmn",dm1core,dm1core,dm1core) \
            +einsum("il,jn,km->ijklmn",dm1core,dm1core,dm1core) \
            +einsum("im,jl,kn->ijklmn",dm1core,dm1core,dm1core) \
            -einsum("il,jm,kn->ijklmn",dm1core,dm1core,dm1core)
    
    # <i^+j>
    dm1full = np.zeros((2*norb,2*norb))
    dm1full[:2*nc,:2*nc] = dm1core
    # <i^+j^+kl>
    dm2full = np.zeros((2*norb,2*norb,2*norb,2*norb))
    dm2full[:2*nc,:2*nc,:2*nc,:2*nc] = dm2core
    # <i^+j^+k^+lmn>
    dm3full = np.zeros((2*norb,2*norb,2*norb,2*norb,2*norb,2*norb))
    dm3full[:2*nc,:2*nc,:2*nc,:2*nc,:2*nc,:2*nc] = dm3core
    
    if not ifHartreeFock:
        #
        # Add active space part
        #
        dm1act = genRDM1act(no,neleca,nelecb,ci)
        dm2act = genRDM2act(no,neleca,nelecb,ci)
        dm3act = genRDM3act(no,neleca,nelecb,ci)
        # dm1
        dm1full[2*nc:2*nc+2*no,2*nc:2*nc+2*no] = dm1act
        # dm2
        dm2full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = dm2act # 1111
        dm2full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum('ik,jl->ijkl',dm1core,dm1act) # 0101
        dm2full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] =  einsum('il,jk->ijkl',dm1core,dm1act) # 0110
        dm2full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] =  einsum('jk,il->ijkl',dm1core,dm1act) # 1001
        dm2full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum('jl,ik->ijkl',dm1core,dm1act) # 1010
        # dm3
        dm3full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = dm3act # 111111
        # 9 terms
        dm3full[:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] = einsum("ijlm,kn->ijklmn",dm2core,dm1act) # 001001
        dm3full[:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum("ijln,km->ijklmn",dm2core,dm1act) # 001010
        dm3full[:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc] = einsum("ijmn,kl->ijklmn",dm2core,dm1act) # 001100
        dm3full[:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no] = -einsum("iklm,jn->ijklmn",dm2core,dm1act) # 010001
        dm3full[:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc] = einsum("ikln,jm->ijklmn",dm2core,dm1act) # 010010
        dm3full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc] = -einsum("ikmn,jl->ijklmn",dm2core,dm1act) # 010100
        dm3full[2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no] = einsum("jklm,in->ijklmn",dm2core,dm1act) # 100001
        dm3full[2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum("jkln,im->ijklmn",dm2core,dm1act) # 100010
        dm3full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc] = einsum("jkmn,il->ijklmn",dm2core,dm1act) # 100100
        # 9 terms
        dm3full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("il,jkmn->ijklmn",dm1core,dm2act) # 011011
        dm3full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum("im,jkln->ijklmn",dm1core,dm2act) # 011101
        dm3full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = einsum("in,jklm->ijklmn",dm1core,dm2act) # 011110
        dm3full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = -einsum("jl,ikmn->ijklmn",dm1core,dm2act) # 101011
        dm3full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = einsum("jm,ikln->ijklmn",dm1core,dm2act) # 101101
        dm3full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = -einsum("jn,iklm->ijklmn",dm1core,dm2act) # 101110
        dm3full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("kl,ijmn->ijklmn",dm1core,dm2act) # 110011
        dm3full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum("km,ijln->ijklmn",dm1core,dm2act) # 110101
        dm3full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = einsum("kn,ijlm->ijklmn",dm1core,dm2act) # 110110
   
    return dm1full,dm2full,dm3full


def getRDM1234full(nc,no,norb,ifHartreeFock,neleca,nelecb,ci):

    dm1core = np.identity(2*nc)
    dm2core = einsum('il,jk->ijkl',dm1core,dm1core) \
            -einsum('ik,jl->ijkl',dm1core,dm1core)
    dm3core = einsum("in,jm,kl->ijklmn",dm1core,dm1core,dm1core) \
            -einsum("in,jl,km->ijklmn",dm1core,dm1core,dm1core) \
            -einsum("im,jn,kl->ijklmn",dm1core,dm1core,dm1core) \
            +einsum("il,jn,km->ijklmn",dm1core,dm1core,dm1core) \
            +einsum("im,jl,kn->ijklmn",dm1core,dm1core,dm1core) \
            -einsum("il,jm,kn->ijklmn",dm1core,dm1core,dm1core) 
    dm4core = einsum("iq,jp,kn,lm->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("iq,jp,km,ln->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("iq,jn,kp,lm->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            +einsum("iq,jm,kp,ln->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            +einsum("iq,jn,km,lp->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("iq,jm,kn,lp->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("ip,jq,kn,lm->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            +einsum("ip,jq,km,ln->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            +einsum("in,jq,kp,lm->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("im,jq,kp,ln->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("in,jq,km,lp->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            +einsum("im,jq,kn,lp->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            +einsum("ip,jn,kq,lm->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("ip,jm,kq,ln->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("in,jp,kq,lm->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            +einsum("im,jp,kq,ln->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            +einsum("in,jm,kq,lp->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("im,jn,kq,lp->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("ip,jn,km,lq->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            +einsum("ip,jm,kn,lq->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            +einsum("in,jp,km,lq->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("im,jp,kn,lq->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            -einsum("in,jm,kp,lq->ijklmnpq",dm1core,dm1core,dm1core,dm1core) \
            +einsum("im,jn,kp,lq->ijklmnpq",dm1core,dm1core,dm1core,dm1core)

    # <i^+j>
    dm1full = np.zeros((2*norb,2*norb))
    dm1full[:2*nc,:2*nc] = dm1core
    # <i^+j^+kl>
    dm2full = np.zeros((2*norb,2*norb,2*norb,2*norb))
    dm2full[:2*nc,:2*nc,:2*nc,:2*nc] = dm2core
    # <i^+j^+k^+lmn>
    dm3full = np.zeros((2*norb,2*norb,2*norb,2*norb,2*norb,2*norb))
    dm3full[:2*nc,:2*nc,:2*nc,:2*nc,:2*nc,:2*nc] = dm3core
    # <i^+j^+k^+l^+mnpq>
    dm4full = np.zeros((2*norb,2*norb,2*norb,2*norb,2*norb,2*norb,2*norb,2*norb))
    dm4full[:2*nc,:2*nc,:2*nc,:2*nc,:2*nc,:2*nc,:2*nc,:2*nc] = dm4core

    if not ifHartreeFock:
        #
        # Add active space part
        #
        dm1act = genRDM1act(no,neleca,nelecb,ci)
        dm2act = genRDM2act(no,neleca,nelecb,ci)
        dm3act = genRDM3act(no,neleca,nelecb,ci)
        dm4act = genRDM4act(no,neleca,nelecb,ci)
        # dm1
        dm1full[2*nc:2*nc+2*no,2*nc:2*nc+2*no] = dm1act
        # dm2
        dm2full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = dm2act # 1111
        dm2full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum('ik,jl->ijkl',dm1core,dm1act) # 0101
        dm2full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] =  einsum('il,jk->ijkl',dm1core,dm1act) # 0110
        dm2full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] =  einsum('jk,il->ijkl',dm1core,dm1act) # 1001
        dm2full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum('jl,ik->ijkl',dm1core,dm1act) # 1010
        # dm3
        dm3full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = dm3act # 111111
        # 9 terms
        dm3full[:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] = einsum("ijlm,kn->ijklmn",dm2core,dm1act) # 001001
        dm3full[:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum("ijln,km->ijklmn",dm2core,dm1act) # 001010
        dm3full[:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc] = einsum("ijmn,kl->ijklmn",dm2core,dm1act) # 001100
        dm3full[:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no] = -einsum("iklm,jn->ijklmn",dm2core,dm1act) # 010001
        dm3full[:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc] = einsum("ikln,jm->ijklmn",dm2core,dm1act) # 010010
        dm3full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc] = -einsum("ikmn,jl->ijklmn",dm2core,dm1act) # 010100
        dm3full[2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no] = einsum("jklm,in->ijklmn",dm2core,dm1act) # 100001
        dm3full[2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum("jkln,im->ijklmn",dm2core,dm1act) # 100010
        dm3full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc] = einsum("jkmn,il->ijklmn",dm2core,dm1act) # 100100
        # 9 terms
        dm3full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("il,jkmn->ijklmn",dm1core,dm2act) # 011011
        dm3full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum("im,jkln->ijklmn",dm1core,dm2act) # 011101
        dm3full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = einsum("in,jklm->ijklmn",dm1core,dm2act) # 011110
        dm3full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = -einsum("jl,ikmn->ijklmn",dm1core,dm2act) # 101011
        dm3full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = einsum("jm,ikln->ijklmn",dm1core,dm2act) # 101101
        dm3full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = -einsum("jn,iklm->ijklmn",dm1core,dm2act) # 101110
        dm3full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("kl,ijmn->ijklmn",dm1core,dm2act) # 110011
        dm3full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum("km,ijln->ijklmn",dm1core,dm2act) # 110101
        dm3full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = einsum("kn,ijlm->ijklmn",dm1core,dm2act) # 110110
        # 70 terms
        dm4full[:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no] = -einsum("ijkmnp,lq->ijklmnpq",dm3core,dm1act) # 00010001
        dm4full[:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc] = einsum("ijkmnq,lp->ijklmnpq",dm3core,dm1act) # 00010010
        dm4full[:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc] = -einsum("ijkmpq,ln->ijklmnpq",dm3core,dm1act) # 00010100
        dm4full[:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc] = einsum("ijknpq,lm->ijklmnpq",dm3core,dm1act) # 00011000
        dm4full[:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no] = einsum("ijlmnp,kq->ijklmnpq",dm3core,dm1act) # 00100001
        dm4full[:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum("ijlmnq,kp->ijklmnpq",dm3core,dm1act) # 00100010
        dm4full[:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc] = einsum("ijlmpq,kn->ijklmnpq",dm3core,dm1act) # 00100100
        dm4full[:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc] = -einsum("ijlnpq,km->ijklmnpq",dm3core,dm1act) # 00101000
        dm4full[:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no] = -einsum("iklmnp,jq->ijklmnpq",dm3core,dm1act) # 01000001
        dm4full[:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc] = einsum("iklmnq,jp->ijklmnpq",dm3core,dm1act) # 01000010
        dm4full[:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc] = -einsum("iklmpq,jn->ijklmnpq",dm3core,dm1act) # 01000100
        dm4full[:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc] = einsum("iklnpq,jm->ijklmnpq",dm3core,dm1act) # 01001000
        dm4full[2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no] = einsum("jklmnp,iq->ijklmnpq",dm3core,dm1act) # 10000001
        dm4full[2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum("jklmnq,ip->ijklmnpq",dm3core,dm1act) # 10000010
        dm4full[2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc] = einsum("jklmpq,in->ijklmnpq",dm3core,dm1act) # 10000100
        dm4full[2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc] = -einsum("jklnpq,im->ijklmnpq",dm3core,dm1act) # 10001000
        dm4full[:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("ijmn,klpq->ijklmnpq",dm2core,dm2act) # 00110011
        dm4full[:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum("ijmp,klnq->ijklmnpq",dm2core,dm2act) # 00110101
        dm4full[:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = einsum("ijmq,klnp->ijklmnpq",dm2core,dm2act) # 00110110
        dm4full[:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] = einsum("ijnp,klmq->ijklmnpq",dm2core,dm2act) # 00111001
        dm4full[:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum("ijnq,klmp->ijklmnpq",dm2core,dm2act) # 00111010
        dm4full[:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc] = einsum("ijpq,klmn->ijklmnpq",dm2core,dm2act) # 00111100
        dm4full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = -einsum("ikmn,jlpq->ijklmnpq",dm2core,dm2act) # 01010011
        dm4full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = einsum("ikmp,jlnq->ijklmnpq",dm2core,dm2act) # 01010101
        dm4full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = -einsum("ikmq,jlnp->ijklmnpq",dm2core,dm2act) # 01010110
        dm4full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] = -einsum("iknp,jlmq->ijklmnpq",dm2core,dm2act) # 01011001
        dm4full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = einsum("iknq,jlmp->ijklmnpq",dm2core,dm2act) # 01011010
        dm4full[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc] = -einsum("ikpq,jlmn->ijklmnpq",dm2core,dm2act) # 01011100
        dm4full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("ilmn,jkpq->ijklmnpq",dm2core,dm2act) # 01100011
        dm4full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum("ilmp,jknq->ijklmnpq",dm2core,dm2act) # 01100101
        dm4full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = einsum("ilmq,jknp->ijklmnpq",dm2core,dm2act) # 01100110
        dm4full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] = einsum("ilnp,jkmq->ijklmnpq",dm2core,dm2act) # 01101001
        dm4full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum("ilnq,jkmp->ijklmnpq",dm2core,dm2act) # 01101010
        dm4full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc] = einsum("ilpq,jkmn->ijklmnpq",dm2core,dm2act) # 01101100
        dm4full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("jkmn,ilpq->ijklmnpq",dm2core,dm2act) # 10010011
        dm4full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum("jkmp,ilnq->ijklmnpq",dm2core,dm2act) # 10010101
        dm4full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = einsum("jkmq,ilnp->ijklmnpq",dm2core,dm2act) # 10010110
        dm4full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] = einsum("jknp,ilmq->ijklmnpq",dm2core,dm2act) # 10011001
        dm4full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum("jknq,ilmp->ijklmnpq",dm2core,dm2act) # 10011010
        dm4full[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc] = einsum("jkpq,ilmn->ijklmnpq",dm2core,dm2act) # 10011100
        dm4full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = -einsum("jlmn,ikpq->ijklmnpq",dm2core,dm2act) # 10100011
        dm4full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = einsum("jlmp,iknq->ijklmnpq",dm2core,dm2act) # 10100101
        dm4full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = -einsum("jlmq,iknp->ijklmnpq",dm2core,dm2act) # 10100110
        dm4full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] = -einsum("jlnp,ikmq->ijklmnpq",dm2core,dm2act) # 10101001
        dm4full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = einsum("jlnq,ikmp->ijklmnpq",dm2core,dm2act) # 10101010
        dm4full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc] = -einsum("jlpq,ikmn->ijklmnpq",dm2core,dm2act) # 10101100
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("klmn,ijpq->ijklmnpq",dm2core,dm2act) # 11000011
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum("klmp,ijnq->ijklmnpq",dm2core,dm2act) # 11000101
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = einsum("klmq,ijnp->ijklmnpq",dm2core,dm2act) # 11000110
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] = einsum("klnp,ijmq->ijklmnpq",dm2core,dm2act) # 11001001
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = -einsum("klnq,ijmp->ijklmnpq",dm2core,dm2act) # 11001010
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc] = einsum("klpq,ijmn->ijklmnpq",dm2core,dm2act) # 11001100
        dm4full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = -einsum("im,jklnpq->ijklmnpq",dm1core,dm3act) # 01110111
        dm4full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("in,jklmpq->ijklmnpq",dm1core,dm3act) # 01111011
        dm4full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum("ip,jklmnq->ijklmnpq",dm1core,dm3act) # 01111101
        dm4full[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = einsum("iq,jklmnp->ijklmnpq",dm1core,dm3act) # 01111110
        dm4full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("jm,iklnpq->ijklmnpq",dm1core,dm3act) # 10110111
        dm4full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = -einsum("jn,iklmpq->ijklmnpq",dm1core,dm3act) # 10111011
        dm4full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = einsum("jp,iklmnq->ijklmnpq",dm1core,dm3act) # 10111101
        dm4full[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = -einsum("jq,iklmnp->ijklmnpq",dm1core,dm3act) # 10111110
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = -einsum("km,ijlnpq->ijklmnpq",dm1core,dm3act) # 11010111
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("kn,ijlmpq->ijklmnpq",dm1core,dm3act) # 11011011
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = -einsum("kp,ijlmnq->ijklmnpq",dm1core,dm3act) # 11011101
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = einsum("kq,ijlmnp->ijklmnpq",dm1core,dm3act) # 11011110
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("lm,ijknpq->ijklmnpq",dm1core,dm3act) # 11100111
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = -einsum("ln,ijkmpq->ijklmnpq",dm1core,dm3act) # 11101011
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = einsum("lp,ijkmnq->ijklmnpq",dm1core,dm3act) # 11101101
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = -einsum("lq,ijkmnp->ijklmnpq",dm1core,dm3act) # 11101110
        dm4full[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = einsum("ijklmnpq->ijklmnpq",dm4act) # 11111111
    return dm1full,dm2full,dm3full,dm4full

