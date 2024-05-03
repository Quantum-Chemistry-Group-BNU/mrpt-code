import numpy as np
import erihelper

def genPartition(mol, mf, mo_coeff, dims, dm1full, dm2full, e_hf, e_casscf, ifHartreeFock, choiceOfH0 = 'Dyall'):

    nc,no,nv,norb = dims

    # E0
    h1spin,h2spin = erihelper.get_int_h1h2(mol, mf, mo_coeff)
    
    e0 = np.einsum('ij,ij',h1spin,dm1full) \
        + 0.25*np.einsum('ijkl,ijlk',h2spin,dm2full) \
        + mol.energy_nuc()
    print('e0=',e0,' e_hf=',e_hf,' e_cas=',e_casscf)

    # Generalized Fock
    fock = h1spin + np.einsum('pqrs,qs->pr',h2spin,dm1full)
    fcc = fock[:2*nc,:2*nc]
    fvv = fock[2*nc+2*no:,2*nc+2*no:]
    erihelper.check_diagonal_matrix(fcc,'fcc')
    erihelper.check_diagonal_matrix(fvv,'fvv')
    
    if not ifHartreeFock:
        foo = fock[2*nc:2*nc+2*no,2*nc:2*nc+2*no]
        erihelper.check_diagonal_matrix(foo,'foo')
    
    h1spin0 = np.zeros_like(h1spin)
    h2spin0 = np.zeros_like(h2spin)
    
    if choiceOfH0 == 'Dyall':
        # Dyall H0
        h1spin0[:2*nc,:2*nc] = fcc
        h1spin0[2*nc+2*no:,2*nc+2*no:] = fvv
        if not ifHartreeFock:
            # heff_xy = h1_xy + h2_xiyi 
            h1spin0[2*nc:2*nc+2*no,2*nc:2*nc+2*no] = h1spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no] \
                       +np.einsum('xiyi->xy',h2spin[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc])    
            # h2^(0)_wxyz = h2_wxyz
            h2spin0[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = h2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    elif choiceOfH0 == 'Fink':
        # Fink H0
        h1spin0[:2*nc,:2*nc] = h1spin[:2*nc,:2*nc]
        h1spin0[2*nc:2*nc+2*no,2*nc:2*nc+2*no] = h1spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no]
        h1spin0[2*nc+2*no:,2*nc+2*no:] = h1spin[2*nc+2*no:,2*nc+2*no:]
        # 3 + 3*2*2 = 3 + 12 = 15
        # tijkl
        h2spin0[:2*nc,:2*nc,:2*nc,:2*nc] = h2spin[:2*nc,:2*nc,:2*nc,:2*nc] 
        #tixkz 
        h2spin0[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no] = h2spin[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no]
        #tixyl 
        h2spin0[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] = h2spin[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc] 
        #tibkd 
        h2spin0[:2*nc,2*nc+2*no:,:2*nc,2*nc+2*no:] = h2spin[:2*nc,2*nc+2*no:,:2*nc,2*nc+2*no:] 
        #tibcl 
        h2spin0[:2*nc,2*nc+2*no:,2*nc+2*no:,:2*nc] = h2spin[:2*nc,2*nc+2*no:,2*nc+2*no:,:2*nc]
        #twjkz
        h2spin0[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] = h2spin[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no] 
        #twjyl 
        h2spin0[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] = h2spin[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc] 
        #twxyz 
        h2spin0[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = h2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] 
        #twbyd 
        h2spin0[2*nc:2*nc+2*no,2*nc+2*no:,2*nc:2*nc+2*no,2*nc+2*no:] = h2spin[2*nc:2*nc+2*no,2*nc+2*no:,2*nc:2*nc+2*no,2*nc+2*no:] 
        #twbcz 
        h2spin0[2*nc:2*nc+2*no,2*nc+2*no:,2*nc+2*no:,2*nc:2*nc+2*no] = h2spin[2*nc:2*nc+2*no,2*nc+2*no:,2*nc+2*no:,2*nc:2*nc+2*no] 
        #tajkd 
        h2spin0[2*nc+2*no:,:2*nc,:2*nc,2*nc+2*no:] = h2spin[2*nc+2*no:,:2*nc,:2*nc,2*nc+2*no:] 
        #tajcl 
        h2spin0[2*nc+2*no:,:2*nc,2*nc+2*no:,:2*nc] = h2spin[2*nc+2*no:,:2*nc,2*nc+2*no:,:2*nc] 
        #taxyd 
        h2spin0[2*nc+2*no:,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc+2*no:] = h2spin[2*nc+2*no:,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc+2*no:] 
        #taxcz 
        h2spin0[2*nc+2*no:,2*nc:2*nc+2*no,2*nc+2*no:,2*nc:2*nc+2*no] = h2spin[2*nc+2*no:,2*nc:2*nc+2*no,2*nc+2*no:,2*nc:2*nc+2*no] 
        #tabcd 
        h2spin0[2*nc+2*no:,2*nc+2*no:,2*nc+2*no:,2*nc+2*no:] = h2spin[2*nc+2*no:,2*nc+2*no:,2*nc+2*no:,2*nc+2*no:]
    
    hHFspin0 = h1spin0 + np.einsum('pqrs,qs->pr',h2spin0,dm1full)
    erihelper.check_diagonal_matrix(hHFspin0,'hHFspin0') # it is usually only block diagonal

    # Perturbation
    v1spin = h1spin - h1spin0
    v2spin = h2spin - h2spin0
    vHFspin = v1spin + np.einsum('pqrs,qs->pr',v2spin,dm1full)
    print("|v2spin|=",np.linalg.norm(v2spin))
    print("|vHFspin|=",np.linalg.norm(vHFspin))

    e0dyall = np.einsum('pq,pq',h1spin0,dm1full) \
        + 0.25*np.einsum('pqrs,pqsr',h2spin0,dm2full)
    e1dyall = np.einsum('pq,pq',v1spin,dm1full) \
            + 0.25*np.einsum('pqrs,pqsr',v2spin,dm2full)
    etot = e0dyall + e1dyall + mol.energy_nuc()
    print(etot,etot-e_hf,etot-e_casscf)
    assert(abs(etot-e0)<1.e-8)
    
    return etot,hHFspin0,h2spin0,vHFspin,v2spin
