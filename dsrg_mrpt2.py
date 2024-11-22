import erihelper
import rdmhelper
import scipy
import numpy as np
from pyscf import gto, scf, mcscf, fci

def dsrg_mrpt2_preparation(mol,mf,nc,no,norb,neleca,nelecb,mo_coeff,ci):
    print('\n[dsrg_mrpt2_preparation]')
    # space
    sp_C = slice(0, nc*2)
    sp_A = slice(nc*2, nc*2+no*2)
    sp_V = slice(nc*2+no*2, norb*2)
    sp_P = slice(nc*2, norb*2)
    sp_H = slice(0, nc*2+no*2)
    sp_T = slice(0, norb*2)

    # Construct one rdm and perform canonicalization (active orbitals are not canonicalized in pyscf)
    dm1act = rdmhelper.genRDM1act(no,neleca,nelecb,ci)
    dm2act = rdmhelper.genRDM2act(no,neleca,nelecb,ci)
    # <i^+j>
    dm1full = np.zeros((2*norb,2*norb))
    dm1full[sp_C,sp_C] = np.identity(2*nc)
    dm1full[sp_A,sp_A] = dm1act

    # h1, h2
    h1spin, h2spin = erihelper.get_int_h1h2(mol, mf, mo_coeff, ianti=1)

    # E0
    e0c = np.einsum('mm->', h1spin[sp_C,sp_C]) + 0.5*np.einsum('mnmn->', h2spin[sp_C,sp_C,sp_C,sp_C])
    fpq_act = h1spin[sp_A,sp_A] + np.einsum('pmqm->pq', h2spin[sp_A,sp_C,sp_A,sp_C])
    e0a = np.einsum('uv,uv->', fpq_act, dm1act) + 0.25*np.einsum('uvxy,uvyx->', h2spin[sp_A,sp_A,sp_A,sp_A], dm2act)
    e0 = e0c + e0a + mol.energy_nuc()

    # Generalized Fock and perform semicanonicalization
    fock = h1spin + np.einsum('prqs,rs->pq',h2spin,dm1full)

    fcc = fock[sp_C,sp_C]
    foo = fock[sp_A,sp_A]
    fvv = fock[sp_V,sp_V]
    erihelper.check_diagonal_matrix(fcc,'fcc')
    erihelper.check_diagonal_matrix(foo,'foo')
    erihelper.check_diagonal_matrix(fvv,'fvv')
    return h1spin,h2spin,dm1act,dm2act,e0,fock

def dsrg_mrpt2_amplitudes(nc,no,norb,fock,h2spin,dm1act,svalue,threshold):
    print('\n[dsrg_mrpt2_amplitudes]')
    # space
    sp_C = slice(0, nc*2)
    sp_A = slice(nc*2, nc*2+no*2)
    sp_V = slice(nc*2+no*2, norb*2)
    sp_P = slice(nc*2, norb*2)
    sp_H = slice(0, nc*2+no*2)
    sp_T = slice(0, norb*2)

    fock_diag = np.diagonal(fock)
    diff_orb1 = fock_diag.reshape(-1, 1) - fock_diag # dij = ei-ej
    diff_orb2 = fock_diag.reshape(-1, 1, 1, 1) + fock_diag.reshape(-1, 1, 1) \
              - fock_diag.reshape(-1, 1) - fock_diag
    # t2
    diff_orb2[np.abs(diff_orb2) < threshold] = 0.0
    t2full = h2spin*(1.0 - np.exp(-svalue*(diff_orb2**2)))/diff_orb2
    t2 = np.zeros_like(t2full)
    t2[sp_H,sp_H,sp_P,sp_P] = t2full[sp_H,sp_H,sp_P,sp_P].copy()
    t2[sp_A,sp_A,sp_A,sp_A] = 0.0
    print("|t2|=", np.linalg.norm(t2[sp_H,sp_H,sp_P,sp_P])) # tijab

    # auxiliary one-body (depends on t2!)
    auxfock = fock + np.einsum('iuax,xu,xu->ia', t2[sp_T,sp_A,sp_T,sp_A],dm1act, diff_orb1[sp_A,sp_A])
    # t1
    diff_orb1[np.abs(diff_orb1) < threshold] = 0.0
    t1full = auxfock*(1.0 - np.exp(-svalue*(diff_orb1**2)))/diff_orb1
    t1 = np.zeros_like(t1full)
    t1[sp_H,sp_P] = t1full[sp_H,sp_P].copy()
    t1[sp_A,sp_A] = 0.0
    print("|t1|=", np.linalg.norm(t1[sp_H,sp_P])) # tia
    return diff_orb1,diff_orb2,fock,auxfock,t1,t2

class DSRG_MRPT2:

    def __init__(self,mol,mf,mc,svalue=0.5,threshold=1.e-14):
        ifHartreeFock = False

        norb = mol.nao
        if ifHartreeFock:
            nc = mol.nelectron//2
            no = 0
            neleca,nelecb = (0,0)
            mo_coeff = mf.mo_coeff
            ci = np.zeros_like(mc.ci)
        else:
            mo_coeff = mc.mo_coeff.copy()
            nc = mc.ncore
            no = mc.ncas
            neleca,nelecb = mc.nelecas
            ci = mc.ci
        #     # HF limit
        #     ci = np.zeros_like(mc.ci)
        #     ci[0,0] = 1.0
        #     mo_coeff = mf.mo_coeff

        nv = norb - nc - no
        print('[DSRG-MRPT2] svalue=',svalue)
        print('norb=',norb,' nc,no,nv=',(nc,no,nv),' neleca,nelecb=',(neleca,nelecb))

        # space
        sp_C = slice(0, nc*2)
        sp_A = slice(nc*2, nc*2+no*2)
        sp_V = slice(nc*2+no*2, norb*2)
        sp_P = slice(nc*2, norb*2)
        sp_H = slice(0, nc*2+no*2)
        sp_T = slice(0, norb*2)

        # prepation
        h1spin0,h2spin0,dm1act0,dm2act0,e0,fock = dsrg_mrpt2_preparation(mol,mf,nc,no,norb,neleca,nelecb,mo_coeff,ci)
        print('e0=',e0,' e_hf=',mf.e_tot,' e_cas=',mc.e_tot,' e0-e_cas=',e0-mc.e_tot)
        assert(abs(e0-mc.e_tot)<1.e-10)

        # semi-canonical orbitals for the active space
        foo = fock[sp_A,sp_A]
        foo_av = 0.5*(foo[::2,::2] + foo[1::2,1::2]) # spin-average
        eorb_act, u_act = scipy.linalg.eigh(foo_av)
        mo_coeff_act = mo_coeff[:,nc:nc+no].dot(u_act)
        mo_coeff[:,nc:nc+no] = mo_coeff_act.copy()
        # rotation ci wavefunction
        ci_new = fci.addons.transform_ci(ci,(neleca,nelecb),u_act)
        h1spin,h2spin,dm1act,dm2act,e0,fock = dsrg_mrpt2_preparation(mol,mf,nc,no,norb,neleca,nelecb,mo_coeff,ci_new)
        print('e0=',e0,' e_hf=',mf.e_tot,' e_cas=',mc.e_tot,' e0-e_cas=',e0-mc.e_tot)
        assert(abs(e0-mc.e_tot)<1.e-10)
        self.e0 = e0
        # t amplitude
        diff_orb1,diff_orb2,fock,auxfock,t1,t2 = dsrg_mrpt2_amplitudes(nc,no,norb,fock,h2spin,dm1act,svalue,threshold)
        # e2
        # effective one-body simh1spin
        simh1spin = fock + auxfock*np.exp(-svalue*diff_orb1**2)
        # effective two-body simh2spin
        simh2spin = h2spin*(1+np.exp(-svalue*diff_orb2**2))

        # save
        self.info = (nc,no,norb,neleca,nelecb,dm1act,dm2act,t1,t2,simh1spin,simh2spin,ci_new,u_act,ci)

    def kernel(self,oldbasis=True):
        print('\n[dsrg_mrpt2_kernel] oldbasis=',oldbasis)
        nc,no,norb,neleca,nelecb,dm1act,dm2act,t1,t2,simh1spin,simh2spin,ci_new,u_act,ci = self.info

        # space
        sp_C = slice(0, nc*2)
        sp_A = slice(nc*2, nc*2+no*2)
        sp_V = slice(nc*2+no*2, norb*2)
        sp_P = slice(nc*2, norb*2)
        sp_H = slice(0, nc*2+no*2)
        sp_T = slice(0, norb*2)

        # DSRG-MRPT2 energy
        # <[F,T1]>
        # A1
        e2a = np.einsum('am,ma->', simh1spin[sp_P,sp_C], t1[sp_C,sp_P])
        # A2
        e2a += np.einsum('ev,ue,vu->', simh1spin[sp_V,sp_A], t1[sp_A,sp_V], dm1act) \
             - np.einsum('um,mv,vu->', simh1spin[sp_A,sp_C], t1[sp_C,sp_A], dm1act)

        # <[F,T2]>
        # B1
        e2b = 0.5*np.einsum('ex,uvey,xyvu->', simh1spin[sp_V,sp_A], t2[sp_A,sp_A,sp_V,sp_A], dm2act) \
            - 0.5*np.einsum('vm,umxy,xyvu->', simh1spin[sp_A,sp_C], t2[sp_A,sp_C,sp_A,sp_A], dm2act)
        # B2
        e2b += - np.einsum('ex,uvey,xu,yv->', simh1spin[sp_V,sp_A], t2[sp_A,sp_A,sp_V,sp_A], dm1act, dm1act) \
             + np.einsum('vm,umxy,xu,yv->', simh1spin[sp_A,sp_C], t2[sp_A,sp_C,sp_A,sp_A], dm1act, dm1act)

        # <[V,T1]>
        # C1
        e2c = 0.5*np.einsum('evxy,ue,xyvu->', simh2spin[sp_V,sp_A,sp_A,sp_A], t1[sp_A,sp_V], dm2act) \
            - 0.5*np.einsum('uvmy,mx,xyvu->', simh2spin[sp_A,sp_A,sp_C,sp_A], t1[sp_C,sp_A], dm2act)
        # C2
        e2c += - np.einsum('evxy,ue,xu,yv->', simh2spin[sp_V,sp_A,sp_A,sp_A], t1[sp_A,sp_V], dm1act, dm1act) \
             + np.einsum('uvmy,mx,xu,yv->', simh2spin[sp_A,sp_A,sp_C,sp_A], t1[sp_C,sp_A], dm1act, dm1act)

        e2d = np.zeros(9)
        # <[V,T2]>
        # D1
        e2d[1] = 0.25*np.einsum('abmn,mnab->', simh2spin[sp_P,sp_P,sp_C,sp_C], t2[sp_C,sp_C,sp_P,sp_P]) # MP2 like
        # D2
        e2d[2] = + 0.5*np.einsum('abmu,mvab,uv->', simh2spin[sp_P,sp_P,sp_C,sp_A], t2[sp_C,sp_A,sp_P,sp_P], dm1act) \
                - 0.5*np.einsum('avmn,mnau,uv->', simh2spin[sp_P,sp_A,sp_C,sp_C], t2[sp_C,sp_C,sp_P,sp_A], dm1act)
        # D3
        e2d[3] = + 0.125*np.einsum('abxy,uvab,xyvu->', simh2spin[sp_P,sp_P,sp_A,sp_A], t2[sp_A,sp_A,sp_P,sp_P], dm2act, optimize=True) \
            + 0.125*np.einsum('uvmn,mnxy,xyvu->', simh2spin[sp_A,sp_A,sp_C,sp_C], t2[sp_C,sp_C,sp_A,sp_A], dm2act, optimize=True) \
            + np.einsum('aumx,mvay,xyvu->', simh2spin[sp_P,sp_A,sp_C,sp_A], t2[sp_C,sp_A,sp_P,sp_A], dm2act, optimize=True)
        # D4
        e2d[4] = - np.einsum('aumx,mvay,xu,yv->', simh2spin[sp_P,sp_A,sp_C,sp_A], t2[sp_C,sp_A,sp_P,sp_A], dm1act, dm1act, optimize=True)
        # D6
        e2d[6] =  + 0.5*np.einsum('ewxy,uvez,xw,yzvu->', simh2spin[sp_V,sp_A,sp_A,sp_A], t2[sp_A,sp_A,sp_V,sp_A], dm1act, dm2act, optimize=True) \
                + 0.5*np.einsum('ewxy,uvez,zu,xywv->', simh2spin[sp_V,sp_A,sp_A,sp_A], t2[sp_A,sp_A,sp_V,sp_A], dm1act, dm2act, optimize=True)
        # D7
        e2d[7] = - 0.5*np.einsum('uvmz,mwxy,xw,yzvu->', simh2spin[sp_A,sp_A,sp_C,sp_A], t2[sp_C,sp_A,sp_A,sp_A], dm1act, dm2act, optimize=True) \
                - 0.5*np.einsum('uvmz,mwxy,zu,xywv->', simh2spin[sp_A,sp_A,sp_C,sp_A], t2[sp_C,sp_A,sp_A,sp_A], dm1act, dm2act, optimize=True)
        # D8
        e2d[8] = - np.einsum('ewxy,uvez,yu,zv,xw->', simh2spin[sp_V,sp_A,sp_A,sp_A], t2[sp_A,sp_A,sp_V,sp_A], dm1act, dm1act, dm1act, optimize=True) \
                + np.einsum('uvmz,mwxy,yu,zv,xw->', simh2spin[sp_A,sp_A,sp_C,sp_A], t2[sp_C,sp_A,sp_A,sp_A], dm1act, dm1act, dm1act, optimize=True)

        # D5
        dm3act = rdmhelper.genRDM3act(no, neleca, nelecb, ci_new)
        e2d5_v = -0.25*np.einsum('ewxy,uvez,xyzwvu->', simh2spin[sp_V,sp_A,sp_A,sp_A], t2[sp_A,sp_A,sp_V,sp_A], dm3act, optimize=True)
        e2d5_c = +0.25*np.einsum('uvmz,mwxy,xyzwvu->', simh2spin[sp_A,sp_A,sp_C,sp_A], t2[sp_C,sp_A,sp_A,sp_A], dm3act, optimize=True)
        e2d[5] = e2d5_v + e2d5_c

        # computation in old basis
        if oldbasis:
            dm3act_old = rdmhelper.genRDM3act(no, neleca, nelecb, ci) # <x+y+zwvu>
            # backtransformation
            u_act2 = np.zeros((2*no,2*no))
            u_act2[::2,::2] = u_act
            u_act2[1::2,1::2] = u_act
            # e_v
            simh2spin_vaaa_old = np.einsum('ewxy,Xx,Yy,Ww->eWXY',simh2spin[sp_V,sp_A,sp_A,sp_A],u_act2,u_act2,u_act2.conj(),optimize=True)
            t2_aava_old = np.einsum('uvez,Uu,Vv,Zz->UVeZ',t2[sp_A,sp_A,sp_V,sp_A],u_act2.conj(),u_act2.conj(),u_act2,optimize=True)
            e2d5_v_old = -0.25*np.einsum('eWXY,UVeZ,XYZWVU->', simh2spin_vaaa_old, t2_aava_old, dm3act_old, optimize=True)
            # e_c
            simh2spin_aaca_old = np.einsum('uvmz,Uu,Vv,Zz->UVmZ',simh2spin[sp_A,sp_A,sp_C,sp_A],u_act2.conj(),u_act2.conj(),u_act2,optimize=True)
            t2_caaa_old = np.einsum('mwxy,Ww,Xx,Yy->mWXY',t2[sp_C,sp_A,sp_A,sp_A],u_act2.conj(),u_act2,u_act2,optimize=True)
            e2d5_c_old = 0.25*np.einsum('UVmZ,mWXY,XYZWVU->', simh2spin_aaca_old, t2_caaa_old, dm3act_old, optimize=True)
            # sum
            e2d5_old = e2d5_v_old + e2d5_c_old
            print('e2d5_v=',e2d5_v,e2d5_v_old,e2d5_v_old-e2d5_v)
            print('e2d5_c=',e2d5_c,e2d5_c_old,e2d5_c_old-e2d5_c)
            print('e2d5=',e2d[5],' e2d5_old=',e2d5_old,' diff=',e2d5_old-e2d[5])
            assert(abs(e2d5_old-e2d[5])<1.e-10)

            # save
            self.dm3act = dm3act_old
            self.hv = simh2spin_vaaa_old
            self.tv = t2_aava_old
            self.hc = simh2spin_aaca_old
            self.tc = t2_caaa_old
            self.e2d5v = e2d5_v_old
            self.e2d5c = e2d5_c_old
            self.e2d5 = e2d5_old

        # collect all contributions
        print('e2a=',e2a)
        print('e2b=',e2b)
        print('e2c=',e2c)

        e2d_sum = np.sum(e2d)
        for i in range(1,9):
            print('e2d: i=',i,' e2d[i]=',e2d[i])
        print('e2d=',e2d_sum)

        e2 = e2a + e2b + e2c + e2d_sum
        print('e2=',e2)
        self.e2 = e2
        self.etot = self.e0 + e2
        print('e0=',self.e0)
        print('etot=',self.etot)
        return e2

if __name__ == '__main__':

    r = 1.0
    mol = gto.Mole()
    
    mol.atom = [
        ['N', ( 0., 0.    , 0. )],
        ['N', ( 0., 0.    , r )]
        ]
    
    mol.basis = '6-31g'
    mol.symmetry = True
    mol.verbose = 5
    mol.build()
    print(mol.nao,mol.nelectron)
   
    mf = scf.RHF(mol)
    e_hf = mf.kernel()

    mc = mcscf.CASSCF(mf, 6, 6) # 3o,4e
    mc.conv_tol = 1.e-10
    e_casscf = mc.kernel()[0]

    pt2 = DSRG_MRPT2(mol,mf,mc)
    pt2.kernel()

    # from Chenyang
    # E0 (reference)                 =   -108.961200569206056
    # <[F, T1]>                      =     -0.005720259603019
    # <[F, T2]>                      =      0.008202646590544
    # <[V, T1]>                      =      0.004373748761684
    # <[V, T2]> (C_2)^4              =     -0.103302443112298
    # <[V, T2]> C_4 (C_2)^2 HH       =      0.002656070566047
    # <[V, T2]> C_4 (C_2)^2 PP       =      0.004139049276583
    # <[V, T2]> C_4 (C_2)^2 PH       =      0.023431213578831
    # <[V, T2]> C_6 C_2              =     -0.001351016553907
    # <[V, T2]>                      =     -0.074427126244744
    # DSRG-MRPT2 correlation energy  =     -0.067570990495535
    # DSRG-MRPT2 total energy        =   -109.028771559701596
    assert(abs(pt2.e0 - -108.9612005692060) < 1.e-8)
    assert(abs(pt2.e2 - -0.067570990495535) < 1.e-8)
    assert(abs(pt2.etot - -109.028771559701596) < 1.e-8)

    print(pt2.e2d5)

