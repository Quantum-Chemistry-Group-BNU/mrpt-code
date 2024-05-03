import numpy as np
import cuCCequation

def update_t1CUact(t1,t2,dims,integrals,dmfull,cumulants,eta=1.e-10):
    debug = False

    r1 = cuCCequation.genT1equationCUact(t1,t2,dims,integrals,dmfull,cumulants)

    nc,no,nv,norb = dims

    # clear txy
    r1[2*nc:2*nc+2*no,2*nc:2*nc+2*no] = 0.0

    tij = r1[:2*nc,:2*nc]
    txj = r1[2*nc:2*nc+2*no,:2*nc]
    taj = r1[2*nc+2*no:,:2*nc]
    tiy = r1[:2*nc,2*nc:2*nc+2*no]
    txy = r1[2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    tay = r1[2*nc+2*no:,2*nc:2*nc+2*no]
    tib = r1[:2*nc,2*nc+2*no:]
    txb = r1[2*nc:2*nc+2*no,2*nc+2*no:]
    tab = r1[2*nc+2*no:,2*nc+2*no:]
    if debug:
        print(' norm of r1:',1,np.linalg.norm(tij))
        print(' norm of r1:',2,np.linalg.norm(txj)) # !
        print(' norm of r1:',3,np.linalg.norm(taj)) # !
        print(' norm of r1:',4,np.linalg.norm(tiy))
        print(' norm of r1:',5,np.linalg.norm(txy)) # !
        print(' norm of r1:',6,np.linalg.norm(tay)) # !
        print(' norm of r1:',7,np.linalg.norm(tib))
        print(' norm of r1:',8,np.linalg.norm(txb))
        print(' norm of r1:',9,np.linalg.norm(tab))

    # clear rxy
    r1[2*nc:2*nc+2*no,2*nc:2*nc+2*no] = 0.0

    diagHF = np.diag(integrals[1])
    eai = (diagHF.reshape(-1,1) - diagHF)
    t1new = t1 + r1/(eai+eta)

    # clear txy
    t1new[2*nc:2*nc+2*no,2*nc:2*nc+2*no] = 0.0

    return r1,t1new


def update_t2CUact(t1,t2,dims,integrals,dmfull,cumulants,eta=1.e-10):
    debug = False

    r2 = cuCCequation.genT2equationCUact(t1,t2,dims,integrals,dmfull,cumulants)

    nc,no,nv,norb = dims
    
    # clear twxyz
    r2[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = 0.0

    tijkl = r2[:2*nc,:2*nc,:2*nc,:2*nc]
    tijkz = r2[:2*nc,:2*nc,:2*nc,2*nc:2*nc+2*no]
    tijkd = r2[:2*nc,:2*nc,:2*nc,2*nc+2*no:]
    tijyl = r2[:2*nc,:2*nc,2*nc:2*nc+2*no,:2*nc]
    tijyz = r2[:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    tijyd = r2[:2*nc,:2*nc,2*nc:2*nc+2*no,2*nc+2*no:]
    tijcl = r2[:2*nc,:2*nc,2*nc+2*no:,:2*nc]
    tijcz = r2[:2*nc,:2*nc,2*nc+2*no:,2*nc:2*nc+2*no]
    tijcd = r2[:2*nc,:2*nc,2*nc+2*no:,2*nc+2*no:]
    tixkl = r2[:2*nc,2*nc:2*nc+2*no,:2*nc,:2*nc]
    tixkz = r2[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no]
    tixkd = r2[:2*nc,2*nc:2*nc+2*no,:2*nc,2*nc+2*no:]
    tixyl = r2[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc]
    tixyz = r2[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    tixyd = r2[:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc+2*no:]
    tixcl = r2[:2*nc,2*nc:2*nc+2*no,2*nc+2*no:,:2*nc]
    tixcz = r2[:2*nc,2*nc:2*nc+2*no,2*nc+2*no:,2*nc:2*nc+2*no]
    tixcd = r2[:2*nc,2*nc:2*nc+2*no,2*nc+2*no:,2*nc+2*no:]
    tibkl = r2[:2*nc,2*nc+2*no:,:2*nc,:2*nc]
    tibkz = r2[:2*nc,2*nc+2*no:,:2*nc,2*nc:2*nc+2*no]
    tibkd = r2[:2*nc,2*nc+2*no:,:2*nc,2*nc+2*no:]
    tibyl = r2[:2*nc,2*nc+2*no:,2*nc:2*nc+2*no,:2*nc]
    tibyz = r2[:2*nc,2*nc+2*no:,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    tibyd = r2[:2*nc,2*nc+2*no:,2*nc:2*nc+2*no,2*nc+2*no:]
    tibcl = r2[:2*nc,2*nc+2*no:,2*nc+2*no:,:2*nc]
    tibcz = r2[:2*nc,2*nc+2*no:,2*nc+2*no:,2*nc:2*nc+2*no]
    tibcd = r2[:2*nc,2*nc+2*no:,2*nc+2*no:,2*nc+2*no:]
    twjkl = r2[2*nc:2*nc+2*no,:2*nc,:2*nc,:2*nc]
    twjkz = r2[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc:2*nc+2*no]
    twjkd = r2[2*nc:2*nc+2*no,:2*nc,:2*nc,2*nc+2*no:]
    twjyl = r2[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,:2*nc]
    twjyz = r2[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    twjyd = r2[2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no,2*nc+2*no:]
    twjcl = r2[2*nc:2*nc+2*no,:2*nc,2*nc+2*no:,:2*nc]
    twjcz = r2[2*nc:2*nc+2*no,:2*nc,2*nc+2*no:,2*nc:2*nc+2*no]
    twjcd = r2[2*nc:2*nc+2*no,:2*nc,2*nc+2*no:,2*nc+2*no:]
    twxkl = r2[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,:2*nc]
    twxkz = r2[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no]
    twxkd = r2[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc,2*nc+2*no:]
    twxyl = r2[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc]
    twxyz = r2[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    twxyd = r2[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc+2*no:]
    twxcl = r2[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc+2*no:,:2*nc]
    twxcz = r2[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc+2*no:,2*nc:2*nc+2*no]
    twxcd = r2[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc+2*no:,2*nc+2*no:]
    twbkl = r2[2*nc:2*nc+2*no,2*nc+2*no:,:2*nc,:2*nc]
    twbkz = r2[2*nc:2*nc+2*no,2*nc+2*no:,:2*nc,2*nc:2*nc+2*no]
    twbkd = r2[2*nc:2*nc+2*no,2*nc+2*no:,:2*nc,2*nc+2*no:]
    twbyl = r2[2*nc:2*nc+2*no,2*nc+2*no:,2*nc:2*nc+2*no,:2*nc]
    twbyz = r2[2*nc:2*nc+2*no,2*nc+2*no:,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    twbyd = r2[2*nc:2*nc+2*no,2*nc+2*no:,2*nc:2*nc+2*no,2*nc+2*no:]
    twbcl = r2[2*nc:2*nc+2*no,2*nc+2*no:,2*nc+2*no:,:2*nc]
    twbcz = r2[2*nc:2*nc+2*no,2*nc+2*no:,2*nc+2*no:,2*nc:2*nc+2*no]
    twbcd = r2[2*nc:2*nc+2*no,2*nc+2*no:,2*nc+2*no:,2*nc+2*no:]
    tajkl = r2[2*nc+2*no:,:2*nc,:2*nc,:2*nc]
    tajkz = r2[2*nc+2*no:,:2*nc,:2*nc,2*nc:2*nc+2*no]
    tajkd = r2[2*nc+2*no:,:2*nc,:2*nc,2*nc+2*no:]
    tajyl = r2[2*nc+2*no:,:2*nc,2*nc:2*nc+2*no,:2*nc]
    tajyz = r2[2*nc+2*no:,:2*nc,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    tajyd = r2[2*nc+2*no:,:2*nc,2*nc:2*nc+2*no,2*nc+2*no:]
    tajcl = r2[2*nc+2*no:,:2*nc,2*nc+2*no:,:2*nc]
    tajcz = r2[2*nc+2*no:,:2*nc,2*nc+2*no:,2*nc:2*nc+2*no]
    tajcd = r2[2*nc+2*no:,:2*nc,2*nc+2*no:,2*nc+2*no:]
    taxkl = r2[2*nc+2*no:,2*nc:2*nc+2*no,:2*nc,:2*nc]
    taxkz = r2[2*nc+2*no:,2*nc:2*nc+2*no,:2*nc,2*nc:2*nc+2*no]
    taxkd = r2[2*nc+2*no:,2*nc:2*nc+2*no,:2*nc,2*nc+2*no:]
    taxyl = r2[2*nc+2*no:,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:2*nc]
    taxyz = r2[2*nc+2*no:,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    taxyd = r2[2*nc+2*no:,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc+2*no:]
    taxcl = r2[2*nc+2*no:,2*nc:2*nc+2*no,2*nc+2*no:,:2*nc]
    taxcz = r2[2*nc+2*no:,2*nc:2*nc+2*no,2*nc+2*no:,2*nc:2*nc+2*no]
    taxcd = r2[2*nc+2*no:,2*nc:2*nc+2*no,2*nc+2*no:,2*nc+2*no:]
    tabkl = r2[2*nc+2*no:,2*nc+2*no:,:2*nc,:2*nc]
    tabkz = r2[2*nc+2*no:,2*nc+2*no:,:2*nc,2*nc:2*nc+2*no]
    tabkd = r2[2*nc+2*no:,2*nc+2*no:,:2*nc,2*nc+2*no:]
    tabyl = r2[2*nc+2*no:,2*nc+2*no:,2*nc:2*nc+2*no,:2*nc]
    tabyz = r2[2*nc+2*no:,2*nc+2*no:,2*nc:2*nc+2*no,2*nc:2*nc+2*no]
    tabyd = r2[2*nc+2*no:,2*nc+2*no:,2*nc:2*nc+2*no,2*nc+2*no:]
    tabcl = r2[2*nc+2*no:,2*nc+2*no:,2*nc+2*no:,:2*nc]
    tabcz = r2[2*nc+2*no:,2*nc+2*no:,2*nc+2*no:,2*nc:2*nc+2*no]
    tabcd = r2[2*nc+2*no:,2*nc+2*no:,2*nc+2*no:,2*nc+2*no:]
    if debug:
        print(' norm of r2:',0,np.linalg.norm(tijkl))
        print(' norm of r2:',1,np.linalg.norm(tijkz))
        print(' norm of r2:',2,np.linalg.norm(tijkd))
        print(' norm of r2:',3,np.linalg.norm(tijyl))
        print(' norm of r2:',4,np.linalg.norm(tijyz))
        print(' norm of r2:',5,np.linalg.norm(tijyd))
        print(' norm of r2:',6,np.linalg.norm(tijcl))
        print(' norm of r2:',7,np.linalg.norm(tijcz))
        print(' norm of r2:',8,np.linalg.norm(tijcd))
        print(' norm of r2:',9,np.linalg.norm(tixkl))
        print(' norm of r2:',10,np.linalg.norm(tixkz))
        print(' norm of r2:',11,np.linalg.norm(tixkd))
        print(' norm of r2:',12,np.linalg.norm(tixyl))
        print(' norm of r2:',13,np.linalg.norm(tixyz))
        print(' norm of r2:',14,np.linalg.norm(tixyd))
        print(' norm of r2:',15,np.linalg.norm(tixcl))
        print(' norm of r2:',16,np.linalg.norm(tixcz))
        print(' norm of r2:',17,np.linalg.norm(tixcd))
        print(' norm of r2:',18,np.linalg.norm(tibkl))
        print(' norm of r2:',19,np.linalg.norm(tibkz))
        print(' norm of r2:',20,np.linalg.norm(tibkd))
        print(' norm of r2:',21,np.linalg.norm(tibyl))
        print(' norm of r2:',22,np.linalg.norm(tibyz))
        print(' norm of r2:',23,np.linalg.norm(tibyd))
        print(' norm of r2:',24,np.linalg.norm(tibcl))
        print(' norm of r2:',25,np.linalg.norm(tibcz))
        print(' norm of r2:',26,np.linalg.norm(tibcd))
        print(' norm of r2:',27,np.linalg.norm(twjkl))
        print(' norm of r2:',28,np.linalg.norm(twjkz))
        print(' norm of r2:',29,np.linalg.norm(twjkd))
        print(' norm of r2:',30,np.linalg.norm(twjyl))
        print(' norm of r2:',31,np.linalg.norm(twjyz))
        print(' norm of r2:',32,np.linalg.norm(twjyd))
        print(' norm of r2:',33,np.linalg.norm(twjcl))
        print(' norm of r2:',34,np.linalg.norm(twjcz))
        print(' norm of r2:',35,np.linalg.norm(twjcd))
        print(' norm of r2:',36,np.linalg.norm(twxkl)) # ! 1. t^{wx}_{kl}
        print(' norm of r2:',37,np.linalg.norm(twxkz)) # ! 2. t^{wx}_{kz}
        print(' norm of r2:',38,np.linalg.norm(twxkd))
        print(' norm of r2:',39,np.linalg.norm(twxyl)) # !
        print(' norm of r2:',40,np.linalg.norm(twxyz)) # ! - active
        print(' norm of r2:',41,np.linalg.norm(twxyd))
        print(' norm of r2:',42,np.linalg.norm(twxcl))
        print(' norm of r2:',43,np.linalg.norm(twxcz))
        print(' norm of r2:',44,np.linalg.norm(twxcd))
        print(' norm of r2:',45,np.linalg.norm(twbkl)) # ! 3. t^{wb}_{kl}
        print(' norm of r2:',46,np.linalg.norm(twbkz)) # ! 4. t^{wb}_{kz}
        print(' norm of r2:',47,np.linalg.norm(twbkd))
        print(' norm of r2:',48,np.linalg.norm(twbyl)) # !
        print(' norm of r2:',49,np.linalg.norm(twbyz)) # ! 5. t^{wb}_{yz}
        print(' norm of r2:',50,np.linalg.norm(twbyd))
        print(' norm of r2:',51,np.linalg.norm(twbcl))
        print(' norm of r2:',52,np.linalg.norm(twbcz))
        print(' norm of r2:',53,np.linalg.norm(twbcd))
        print(' norm of r2:',54,np.linalg.norm(tajkl))
        print(' norm of r2:',55,np.linalg.norm(tajkz))
        print(' norm of r2:',56,np.linalg.norm(tajkd))
        print(' norm of r2:',57,np.linalg.norm(tajyl))
        print(' norm of r2:',58,np.linalg.norm(tajyz))
        print(' norm of r2:',59,np.linalg.norm(tajyd))
        print(' norm of r2:',60,np.linalg.norm(tajcl))
        print(' norm of r2:',61,np.linalg.norm(tajcz))
        print(' norm of r2:',62,np.linalg.norm(tajcd))
        print(' norm of r2:',63,np.linalg.norm(taxkl)) # ! equivalent to t^{wb}_{kl}
        print(' norm of r2:',64,np.linalg.norm(taxkz)) # !
        print(' norm of r2:',65,np.linalg.norm(taxkd))
        print(' norm of r2:',66,np.linalg.norm(taxyl)) # !
        print(' norm of r2:',67,np.linalg.norm(taxyz)) # !
        print(' norm of r2:',68,np.linalg.norm(taxyd))
        print(' norm of r2:',69,np.linalg.norm(taxcl))
        print(' norm of r2:',70,np.linalg.norm(taxcz))
        print(' norm of r2:',71,np.linalg.norm(taxcd))
        print(' norm of r2:',72,np.linalg.norm(tabkl)) # ! 6. t^{ab}_{kl}
        print(' norm of r2:',73,np.linalg.norm(tabkz)) # ! 7. t^{ab}_{kz}
        print(' norm of r2:',74,np.linalg.norm(tabkd))
        print(' norm of r2:',75,np.linalg.norm(tabyl)) # !
        print(' norm of r2:',76,np.linalg.norm(tabyz)) # ! 8. t^{ab}_{yz}
        print(' norm of r2:',77,np.linalg.norm(tabyd))
        print(' norm of r2:',78,np.linalg.norm(tabcl))
        print(' norm of r2:',79,np.linalg.norm(tabcz))
        print(' norm of r2:',80,np.linalg.norm(tabcd))

    # clear twxyz
    r2[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = 0.0

    diagHF = np.diag(integrals[1])
    eai = (diagHF.reshape(-1,1) - diagHF)
    eabij = eai.reshape(-1,1) + eai.reshape(-1)
    eabij = eabij.reshape((2*norb,2*norb,2*norb,2*norb)).transpose(0,2,1,3) # aibj->abij
    t2new = t2 + r2/(eabij+eta)

    # clear twxyz
    t2new[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no] = 0.0

    return r2,t2new

