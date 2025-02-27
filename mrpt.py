from pyscf import ao2mo, fci
from opt_einsum import contract as einsum
import numpy as np
import scipy

def genMRPTinfo(mol,mf,mc):
    # Setup integrals and dimensions
    mo_coeff = mc.mo_coeff
    h1 = mo_coeff.T.dot(mf.get_hcore()).dot(mo_coeff)
    h2 = ao2mo.outcore.general_iofree(mol,(mo_coeff,)*4,compact=0)
    k = mol.nao_nr()
    h2 = h2.reshape(k,k,k,k)
    h1.shape,h2.shape
    
    norb = mol.nao
    nc = mc.ncore
    na = mc.ncas
    nv = norb - nc - na
    orblst_c = list(range(nc))
    orblst_a = list(range(nc,nc+na))
    orblst_v = list(range(nc+na,norb))
    orblst_i = orblst_c + orblst_v
    orblst_f = list(range(norb))
    nelecA_a,nelecB_a = mc.nelecas
    nelecA = nc + nelecA_a
    nelecB = nc + nelecB_a
    print('orblst_c,orblst_a,orblst_v,orblst_f,nelecA_a,nelecB_a,nelecA,nelecB:',\
          orblst_c,orblst_a,orblst_v,orblst_f,nelecA_a,nelecB_a,nelecA,nelecB)

    # Setup zeroth-order Hamiltonian
    # dm[x,y] = <Exy>
    dm1act = mc.fcisolver.make_rdm1(mc.ci, na, mc.nelecas)
    h1core = 2*einsum('pqii->pq',h2[np.ix_(orblst_f,orblst_f,orblst_c,orblst_c)])\
           - einsum('piiq->pq',h2[np.ix_(orblst_f,orblst_c,orblst_c,orblst_f)])
    h1act = einsum('pqyx,yx->qp',h2[np.ix_(orblst_f,orblst_f,orblst_a,orblst_a)],dm1act) \
          - 0.5*einsum('pyxq,yx->qp',h2[np.ix_(orblst_f,orblst_a,orblst_a,orblst_f)],dm1act)
    # h1eff = hpq + sum_i (2[pq|ii]-[pi|iq])
    # fock = h1eff + sum_i ([pq|xy]-1/2[px|yq])*dm[x,y]
    h1eff = h1 + h1core
    fock = h1eff + h1act
    
    # Check
    fock_cv = fock[np.ix_(orblst_c,orblst_v)]
    fock_ca = fock[np.ix_(orblst_c,orblst_a)]
    fock_av = fock[np.ix_(orblst_a,orblst_v)]
    diff_cv = np.linalg.norm(fock_cv)
    diff_ca = np.linalg.norm(fock_ca)
    diff_av = np.linalg.norm(fock_av)
    print('diff_cv,diff_ca,diff_av=',diff_cv,diff_ca,diff_av)
    if diff_cv > 1.e-8:
        print('Warning: |fcv| should be zero due to the Brillouin condition for CASSCF orbitals!')
        
    return nelecA_a,nelecB_a,nelecA,nelecB,norb,nc,na,nv,h1,h2,h1core,h1act,h1eff,fock,orblst_c,orblst_a,orblst_v,orblst_i,orblst_f

def genH0dyall(h1,h2,fock,h1eff,orblst_c,orblst_a,orblst_v,orblst_i,orblst_f):
    h1dyall = np.zeros_like(h1)
    h2dyall = np.zeros_like(h2)
    h1dyall[np.ix_(orblst_c,orblst_c)] = fock[np.ix_(orblst_c,orblst_c)]
    h1dyall[np.ix_(orblst_v,orblst_v)] = fock[np.ix_(orblst_v,orblst_v)]
    h1dyall[np.ix_(orblst_a,orblst_a)] = h1eff[np.ix_(orblst_a,orblst_a)]
    h2dyall[np.ix_(orblst_a,orblst_a,orblst_a,orblst_a)] = h2[np.ix_(orblst_a,orblst_a,orblst_a,orblst_a)]
    return h1dyall,h2dyall

def genH0grp(h1,h2,h1act,h1eff,fock,orblst_c,orblst_a,orblst_v,orblst_i,orblst_f):
    h1grp = np.zeros_like(h1)
    h2grp = np.zeros_like(h2)
    h1grp[np.ix_(orblst_c,orblst_c)] = h1[np.ix_(orblst_c,orblst_c)] + h1act[np.ix_(orblst_c,orblst_c)]
    h1grp[np.ix_(orblst_v,orblst_v)] = fock[np.ix_(orblst_v,orblst_v)]
    h1grp[np.ix_(orblst_a,orblst_a)] = h1eff[np.ix_(orblst_a,orblst_a)]
    h2grp[np.ix_(orblst_c,orblst_c,orblst_c,orblst_c)] = h2[np.ix_(orblst_c,orblst_c,orblst_c,orblst_c)]
    h2grp[np.ix_(orblst_v,orblst_v,orblst_v,orblst_v)] = h2[np.ix_(orblst_v,orblst_v,orblst_v,orblst_v)]
    h2grp[np.ix_(orblst_a,orblst_a,orblst_a,orblst_a)] = h2[np.ix_(orblst_a,orblst_a,orblst_a,orblst_a)]
    return h1grp,h2grp

def genH0grp2(h1,h2,h1act,h1eff,orblst_c,orblst_a,orblst_v,orblst_i,orblst_f):
    h1grp2 = np.zeros_like(h1)
    h2grp2 = np.zeros_like(h2)
    h1grp2[np.ix_(orblst_i,orblst_i)] = h1[np.ix_(orblst_i,orblst_i)] + h1act[np.ix_(orblst_i,orblst_i)]
    h1grp2[np.ix_(orblst_a,orblst_a)] = h1eff[np.ix_(orblst_a,orblst_a)]
    h2grp2[np.ix_(orblst_i,orblst_i,orblst_i,orblst_i)] = h2[np.ix_(orblst_i,orblst_i,orblst_i,orblst_i)]
    h2grp2[np.ix_(orblst_a,orblst_a,orblst_a,orblst_a)] = h2[np.ix_(orblst_a,orblst_a,orblst_a,orblst_a)]
    return h1grp2,h2grp2

def genH0fink(h1,h2,orblst_c,orblst_a,orblst_v,orblst_i,orblst_f):
    h1fink = np.zeros_like(h1)
    h2fink = np.zeros_like(h2)
    h1fink[np.ix_(orblst_c,orblst_c)] = h1[np.ix_(orblst_c,orblst_c)] 
    h1fink[np.ix_(orblst_v,orblst_v)] = h1[np.ix_(orblst_v,orblst_v)]
    h1fink[np.ix_(orblst_a,orblst_a)] = h1[np.ix_(orblst_a,orblst_a)]
    h2fink[np.ix_(orblst_c,orblst_c,orblst_c,orblst_c)] = h2[np.ix_(orblst_c,orblst_c,orblst_c,orblst_c)]
    h2fink[np.ix_(orblst_v,orblst_v,orblst_v,orblst_v)] = h2[np.ix_(orblst_v,orblst_v,orblst_v,orblst_v)]
    h2fink[np.ix_(orblst_a,orblst_a,orblst_a,orblst_a)] = h2[np.ix_(orblst_a,orblst_a,orblst_a,orblst_a)]
    # additional interactions: [XX|YY],[XY|YX],[YY|XX],[YX|XY]
    # c<->a
    h2fink[np.ix_(orblst_c,orblst_c,orblst_a,orblst_a)] = h2[np.ix_(orblst_c,orblst_c,orblst_a,orblst_a)]
    h2fink[np.ix_(orblst_c,orblst_a,orblst_a,orblst_c)] = h2[np.ix_(orblst_c,orblst_a,orblst_a,orblst_c)]
    h2fink[np.ix_(orblst_a,orblst_a,orblst_c,orblst_c)] = h2[np.ix_(orblst_a,orblst_a,orblst_c,orblst_c)]
    h2fink[np.ix_(orblst_a,orblst_c,orblst_c,orblst_a)] = h2[np.ix_(orblst_a,orblst_c,orblst_c,orblst_a)]
    # c<->v
    h2fink[np.ix_(orblst_c,orblst_c,orblst_v,orblst_v)] = h2[np.ix_(orblst_c,orblst_c,orblst_v,orblst_v)]
    h2fink[np.ix_(orblst_c,orblst_v,orblst_v,orblst_c)] = h2[np.ix_(orblst_c,orblst_v,orblst_v,orblst_c)]
    h2fink[np.ix_(orblst_v,orblst_v,orblst_c,orblst_c)] = h2[np.ix_(orblst_v,orblst_v,orblst_c,orblst_c)]
    h2fink[np.ix_(orblst_v,orblst_c,orblst_c,orblst_v)] = h2[np.ix_(orblst_v,orblst_c,orblst_c,orblst_v)]
    # a<->v
    h2fink[np.ix_(orblst_a,orblst_a,orblst_v,orblst_v)] = h2[np.ix_(orblst_a,orblst_a,orblst_v,orblst_v)]
    h2fink[np.ix_(orblst_a,orblst_v,orblst_v,orblst_a)] = h2[np.ix_(orblst_a,orblst_v,orblst_v,orblst_a)]
    h2fink[np.ix_(orblst_v,orblst_v,orblst_a,orblst_a)] = h2[np.ix_(orblst_v,orblst_v,orblst_a,orblst_a)]
    h2fink[np.ix_(orblst_v,orblst_a,orblst_a,orblst_v)] = h2[np.ix_(orblst_v,orblst_a,orblst_a,orblst_v)]
    return h1fink,h2fink

def genH0fink2(h1,h2,h1act,h1eff,orblst_c,orblst_a,orblst_v,orblst_i,orblst_f):
    #
    # Use to study the effect of including CA,AV,CV interactions in H0?
    #
    h1fink2 = np.zeros_like(h1)
    h2fink2 = np.zeros_like(h2)
    h1fink2[np.ix_(orblst_c,orblst_c)] = h1[np.ix_(orblst_c,orblst_c)] + h1act[np.ix_(orblst_c,orblst_c)] 
    h1fink2[np.ix_(orblst_v,orblst_v)] = h1[np.ix_(orblst_v,orblst_v)]
    h1fink2[np.ix_(orblst_a,orblst_a)] = h1eff[np.ix_(orblst_a,orblst_a)] 
    h2fink2[np.ix_(orblst_c,orblst_c,orblst_c,orblst_c)] = h2[np.ix_(orblst_c,orblst_c,orblst_c,orblst_c)]
    h2fink2[np.ix_(orblst_v,orblst_v,orblst_v,orblst_v)] = h2[np.ix_(orblst_v,orblst_v,orblst_v,orblst_v)]
    h2fink2[np.ix_(orblst_a,orblst_a,orblst_a,orblst_a)] = h2[np.ix_(orblst_a,orblst_a,orblst_a,orblst_a)]
    # additional interactions: [XX|YY],[XY|YX],[YY|XX],[YX|XY]
    # c<->v
    h2fink2[np.ix_(orblst_c,orblst_c,orblst_v,orblst_v)] = h2[np.ix_(orblst_c,orblst_c,orblst_v,orblst_v)]
    h2fink2[np.ix_(orblst_c,orblst_v,orblst_v,orblst_c)] = h2[np.ix_(orblst_c,orblst_v,orblst_v,orblst_c)]
    h2fink2[np.ix_(orblst_v,orblst_v,orblst_c,orblst_c)] = h2[np.ix_(orblst_v,orblst_v,orblst_c,orblst_c)]
    h2fink2[np.ix_(orblst_v,orblst_c,orblst_c,orblst_v)] = h2[np.ix_(orblst_v,orblst_c,orblst_c,orblst_v)]
    # a<->v
    h2fink2[np.ix_(orblst_a,orblst_a,orblst_v,orblst_v)] = h2[np.ix_(orblst_a,orblst_a,orblst_v,orblst_v)]
    h2fink2[np.ix_(orblst_a,orblst_v,orblst_v,orblst_a)] = h2[np.ix_(orblst_a,orblst_v,orblst_v,orblst_a)]
    h2fink2[np.ix_(orblst_v,orblst_v,orblst_a,orblst_a)] = h2[np.ix_(orblst_v,orblst_v,orblst_a,orblst_a)]
    h2fink2[np.ix_(orblst_v,orblst_a,orblst_a,orblst_v)] = h2[np.ix_(orblst_v,orblst_a,orblst_a,orblst_v)]
    return h1fink2,h2fink2

def genConfigurationSubspaces(norb, nc, na, nelecA, nelecB, nelecA_a, nelecB_a):
    occlstA = fci.cistring.gen_occslst(range(norb), nelecA)
    occlstB = fci.cistring.gen_occslst(range(norb), nelecB)
    indx = 0
    cmap = {}
    for isa in occlstA:
        for jsb in occlstB:
            ncA = len(np.argwhere(isa < nc))
            naA = len(np.argwhere(isa < nc+na)) - ncA
            nvA = len(np.argwhere(isa >= nc+na))
            ncB = len(np.argwhere(jsb < nc))
            naB = len(np.argwhere(jsb < nc+na)) - ncB
            nvB = len(np.argwhere(jsb >= nc+na))
            # n particle, m hole
            key = (nvA+nvB,ncA+ncB-2*nc,naA-nelecA_a,naB-nelecB_a) 
            assert np.sum(key) == 0
            if key in cmap:
                cmap[key].append(indx)
            else:
                cmap[key] = [indx]
            indx += 1
    # Subspaces
    print('Configuration subspaces:')
    dims = 0
    for key in cmap:
        print('(np,nh,dnA,dnB)=',key,'dim=',len(cmap[key]))
        dims += len(cmap[key])
    print('total dim=',dims)
    return cmap

def pt2classified(H0n,Vn,cmap,beta=1.0,eps=1.e-10,iprt=0):
    e,v = scipy.linalg.eigh(H0n)
    e0gs = e[0]
    v0gs = v[:,0]
    e1gs = v0gs.T.dot(Vn.dot(v0gs))
    neff = H0n.shape[0]
    Imat = np.identity(neff)
    Pmat = einsum('i,j->ij',v0gs,v0gs)
    Qmat = Imat - Pmat
    Aeff = (H0n - e0gs*Imat) + beta*Pmat + eps*np.diag(Imat)
    rhs = Vn.dot(v0gs)
    rhs = -Qmat.dot(rhs)
    psinminus1 = scipy.linalg.solve(Aeff,rhs)
    e2 = v0gs.T.dot(Vn.dot(psinminus1))
    bra = v0gs.T.dot(Vn)
    e2dict = {}
    for key in cmap:
        idx = cmap[key];
        e2key = bra[idx].dot(psinminus1[idx])
        e2dict[key] = e2key
        if iprt > 0: print(key,e2key)
    # Partition
    e2sum = 0.0
    # 1
    eSr = 0.0
    if (1, 0, -1, 0) in e2dict: eSr += e2dict[(1, 0, -1, 0)] # remove alpha
    if (1, 0, 0, -1) in e2dict: eSr += e2dict[(1, 0, 0, -1)] # remove beta
    e2sum += eSr
    # 2
    eSi = 0.0
    if (0, -1, 1, 0) in e2dict: eSi += e2dict[(0, -1, 1, 0)] # add alpha
    if (0, -1, 0, 1) in e2dict: eSi += e2dict[(0, -1, 0, 1)] # add beta
    e2sum += eSi
    # 3
    eSijrs = 0.0
    if (2, -2, 0, 0) in e2dict: eSijrs += e2dict[(2, -2, 0, 0)] # MP2 like
    e2sum += eSijrs
    # 4
    eSijr = 0.0
    if (1, -2, 1, 0) in e2dict: eSijr += e2dict[(1, -2, 1, 0)]
    if (1, -2, 0, 1) in e2dict: eSijr += e2dict[(1, -2, 0, 1)]
    e2sum += eSijr
    # 5
    eSrsi = 0.0
    if (2, -1, -1, 0) in e2dict: eSrsi += e2dict[(2, -1, -1, 0)] 
    if (2, -1, 0, -1) in e2dict: eSrsi += e2dict[(2, -1, 0, -1)]
    e2sum += eSrsi
    # 6
    eSrs = 0.0
    if (2, 0, -2, 0) in e2dict: eSrs += e2dict[(2,0,-2,0)] 
    if (2, 0, -1, -1) in e2dict: eSrs += e2dict[(2,0,-1,-1)]
    if (2, 0, 0, -2) in e2dict: eSrs += e2dict[(2,0,0,-2)]
    e2sum += eSrs
    # 7
    eSij = 0.0
    if (0, -2, 2, 0) in e2dict: eSij += e2dict[(0,-2,2,0)]
    if (0, -2, 1, 1) in e2dict: eSij += e2dict[(0,-2,1,1)]
    if (0, -2, 0, 2) in e2dict: eSij += e2dict[(0,-2,0,2)]
    e2sum += eSij
    # 8
    eSri = 0.0
    if (1, -1, 0, 0) in e2dict: eSri += e2dict[(1, -1, 0, 0)]
    if (1, -1, 1, -1) in e2dict: eSri += e2dict[(1, -1, 1, -1)]
    if (1, -1, -1, 1) in e2dict: eSri += e2dict[(1, -1, -1, 1)]
    e2sum += eSri
    e2rest = e2 - e2sum
    print("Summary:")
    print("Sr    (-1)', E =", eSr)
    print("Si    (+1)', E =", eSi)
    print("Sijrs (0)  , E =", eSijrs)
    print("Sijr  (+1) , E =", eSijr)
    print("Srsi  (+1) , E =", eSrsi)
    print("Srs   (-2) , E =", eSrs)
    print("Sij   (+2) , E =", eSij)
    print("Sri   (0)' , E =", eSri) 
    print("sums E=",e2sum)
    print("rest E=", e2rest)
    return e2