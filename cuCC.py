import numpy as np
import cuCCsolver
import diis_class

def cuCC_diis_get_evec(data):
    t,r = data
    return r

def cuCC_diis_dump(f,name,data):
    if name in f: del f[name]
    f[name] = data
    return 0

def cuCC_diis_load(f,name):
    data = np.array(f[name])
    return data

def cuCC_diis_trace(a,b):
    return a.dot(b)

def cuCC_diis_scale(a,fac):
    return a*fac

def cuCC_diis_add(a,b,alpha=1.0,beta=1.0):
    return alpha*a+beta*b

class CCSD:
    def __init__(self,dims,integrals,dmfull,cumulants):
        self.dims = dims
        self.integrals = integrals
        self.dmfull = dmfull
        self.cumulants = cumulants
        # solver
        self.maxcycle = 100
        self.damping= 1.e-8
        self.etol = 1.e-10
        self.rtol = 1.e-5
        # results
        self.ept2 = 0.0
        self.ecc = 0.0
        self.t1 = None
        self.t2 = None

    def kernel(self,tname='diisTmp'):
        diis = diis_class.DIIS()
        diis.get_evec = cuCC_diis_get_evec
        diis.dump = cuCC_diis_dump
        diis.load = cuCC_diis_load
        diis.trace = cuCC_diis_trace
        diis.scale = cuCC_diis_scale
        diis.add = cuCC_diis_add
        diis.tname = tname
        diis.clean()
        diis.init()
        
        vHFspin = self.integrals[3]
        v2spin = self.integrals[4]
        norb = self.dims[-1]
        t1 = np.zeros((2*norb,2*norb))
        t2 = np.zeros((2*norb,2*norb,2*norb,2*norb))
        ecc0 = 0.0
        
        for it in range(self.maxcycle):
            r1,t1new = cuCCsolver.update_t1CUact(t1,t2,self.dims,self.integrals,self.dmfull,self.cumulants,self.damping)
            r2,t2new = cuCCsolver.update_t2CUact(t1,t2,self.dims,self.integrals,self.dmfull,self.cumulants,self.damping)
            
            diff1 = np.linalg.norm(t2new + t2new.transpose(0,1,3,2))
            diff2 = np.linalg.norm(t2new + t2new.transpose(1,0,2,3)) 
            
            # see Crawford & Schaefer
            # Ecorr = f[ia]t[ai] + 0.25<ij||ab>t[ab,ij] + 0.5<ij||ab>t[ai]t[bj]
            self.ecc = np.einsum('ia,ai',vHFspin,t1new) \
                + 0.5*np.einsum('ijab,ai,bj',v2spin,t1new,t1new) \
                + 0.25*np.einsum('ijab,abij',v2spin,t2new)
            if it == 0:
                self.ept2 = self.ecc
                print('maxcycle=',self.maxcycle)
                print('damping=',self.damping)
                print('ept2=',self.ept2)
            r1norm = np.linalg.norm(r1)
            r2norm = np.linalg.norm(r2)
            print('it=',it,' ecc=',self.ecc,' de=',self.ecc-ecc0,\
                    ' |r1|,|r2|=',r1norm,r2norm)
            #print(' check antisymmetry:',(diff1,diff2))
            if(abs(self.ecc-ecc0)<self.etol or max(r1norm,r2norm)<self.rtol): 
                print('converged!')
                break
            ecc0 = self.ecc
        
            dat = np.hstack((t1new.reshape(-1),t2new.reshape(-1)))
            err = np.hstack((r1.reshape(-1),r2.reshape(-1)))
            diis_result = diis.kernel(it,[dat,err])
            if diis_result[0]: 
                tamp = diis_result[1]
                dim = 2*norb
                t1 = tamp[:dim*dim].reshape(dim,dim)
                t2 = tamp[dim*dim:].reshape(dim,dim,dim,dim)
            else:
                t1 = t1new
                t2 = t2new
        
        self.t1 = t1
        self.t2 = t2
        diis.final()
        return 0

    def decomposition(self):
        vHFspin = self.integrals[3]
        v2spin = self.integrals[4]
        e_1 = np.einsum('ia,ai',vHFspin,self.t1) 
        e_2a = 0.5*np.einsum('ijab,ai,bj',v2spin,self.t1,self.t1) 
        e_2b = 0.25*np.einsum('ijab,abij',v2spin,self.t2)
        print('e_corr=',e_1+e_2a+e_2b)
        print('e_1=',e_1)
        print('e_2a=',e_2a)
        print('e_2b=',e_2b)

        nc,no,nv,norb = self.dims
        self.e_xi = np.einsum('ix,xi',vHFspin[:2*nc,2*nc:2*nc+2*no],self.t1[2*nc:2*nc+2*no,:2*nc])
        self.e_ai = np.einsum('ia,ai',vHFspin[:2*nc,2*nc+2*no:],self.t1[2*nc+2*no:,:2*nc])
        self.e_ax = np.einsum('xa,ax',vHFspin[2*nc:2*nc+2*no,2*nc+2*no:],self.t1[2*nc+2*no:,2*nc:2*nc+2*no])

        "NOT DONE YET!"

        return 0

