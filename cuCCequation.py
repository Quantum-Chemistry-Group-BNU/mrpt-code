import numpy as np
#from numpy import einsum as einsum
from opt_einsum import contract as einsum

# t1
def genT1equationCUact(t1,t2,dims,integrals,dmfull,cumulants):

    nc,no,nv,norb = dims
    etot,hHFspin0,h2spin0,vHFspin,v2spin = integrals
    ph_cu,hp_cu = dmfull
    pphh_cu,phph_cu,phhp_cu,hpph_cu,hhpp_cu,pphphh_cu,pphhph_cu,phpphh_cu,phhpph_cu = cumulants

    po = np.identity(2*norb)[2*nc:2*nc+2*no,:] # <u|j>

    rA0 = -einsum("pq,ap,iq->ai",vHFspin,hp_cu,ph_cu)

#     rAc = -einsum("pq,iapq->ai",vHFspin,phph_cu) \
#         +0.5*einsum("pqrs,ap,iqrs->ai",v2spin,hp_cu,pphh_cu,po) \
#         -0.5*einsum("pqrs,ir,apqs->ai",v2spin,ph_cu,hpph_cu,po) \
#         +0.25*einsum("pqrs,iapqrs->ai",v2spin,phpphh_cu)
    rAc = 0.5*einsum("pqrs,ap,uqrs,ui->ai",v2spin[:,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no],hp_cu,pphh_cu,po) \
        -0.5*einsum("pqrs,ir,upqs,ua->ai",v2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:,2*nc:2*nc+2*no],ph_cu,hpph_cu,po)

    rB0 = +einsum("pq,iq,ap->ai",vHFspin,ph_cu,t1) \
        -einsum("pq,ap,qi->ai",vHFspin,hp_cu,t1) \
        +einsum("pq,qi,ap->ai",vHFspin,t1,t1) \
        -einsum("pq,aqip->ai",vHFspin,t2) \
        -einsum("pqrs,ap,ir,sq->ai",v2spin,hp_cu,ph_cu,t1) \
        +einsum("pqrs,ir,ap,sq->ai",v2spin,ph_cu,t1,t1) \
        -einsum("pqrs,ap,ri,sq->ai",v2spin,hp_cu,t1,t1) \
        +einsum("pqrs,ri,ap,sq->ai",v2spin,t1,t1,t1) \
        +0.5*einsum("pqrs,ir,aspq->ai",v2spin,ph_cu,t2) \
        -0.5*einsum("pqrs,ap,rsiq->ai",v2spin,hp_cu,t2) \
        +0.5*einsum("pqrs,ri,aspq->ai",v2spin,t1,t2) \
        +0.5*einsum("pqrs,ap,rsiq->ai",v2spin,t1,t2) \
        -einsum("pqrs,rp,asiq->ai",v2spin,t1,t2)

#     rBc = +0.5*einsum("pqrs,apqr,si->ai",v2spin,hpph_cu,t1) \
#         +0.5*einsum("pqrs,iprs,aq->ai",v2spin,pphh_cu,t1) \
#         -einsum("pqrs,iapr,sq->ai",v2spin,phph_cu,t1) # no contribution as txy is set to zero!
    rBc = +0.5*einsum("pqrs,upqr,si,ua->ai",v2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:],hpph_cu,t1,po) \
        +0.5*einsum("pqrs,uprs,aq,ui->ai",v2spin[2*nc:2*nc+2*no,:,2*nc:2*nc+2*no,2*nc:2*nc+2*no],pphh_cu,t1,po)

    rC0 = +einsum("pi,ap->ai",hHFspin0,t1) \
        -einsum("ap,pi->ai",hHFspin0,t1) \
        +einsum("pqis,pa,sq->ai",h2spin0,ph_cu,t1) \
        +einsum("pqis,ap,sq->ai",h2spin0,t1,t1) \
        +0.5*einsum("pqis,aspq->ai",h2spin0,t2) \
        -einsum("aqrs,ir,sq->ai",h2spin0,ph_cu,t1) \
        -einsum("aqrs,ri,sq->ai",h2spin0,t1,t1) \
        -0.5*einsum("aqrs,rsiq->ai",h2spin0,t2)

    residual = rA0 + rB0 + rC0 + rAc + rBc
    return residual

# t2
def genT2equationCUact(t1,t2,dims,integrals,dmfull,cumulants):

    nc,no,nv,norb = dims
    etot,hHFspin0,h2spin0,vHFspin,v2spin = integrals
    ph_cu,hp_cu = dmfull
    pphh_cu,phph_cu,phhp_cu,hpph_cu,hhpp_cu,pphphh_cu,pphhph_cu,phpphh_cu,phhpph_cu = cumulants

    po = np.identity(2*norb)[2*nc:2*nc+2*no,:] # <u|j>

    # V-equation:
    rA0 = -einsum("pqrs,ap,bq,ir,js->abij",v2spin,hp_cu,hp_cu,ph_cu,ph_cu)

#     rAc = +2*einsum("pq,iq,jabp->abij",vHFspin,ph_cu,phhp_cu) \
#         -2*einsum("pq,ap,ijbq->abij",vHFspin,hp_cu,pphh_cu) \         # these terms contribute to twxyz only
#         +einsum("pq,ijabpq->abij",vHFspin,pphhph_cu) \                # delete
#         +einsum("pqrs,apqr,ijbs->abij",v2spin,hpph_cu,pphh_cu) \      # delete
#         +einsum("pqrs,iabp,jqrs->abij",v2spin,phhp_cu,pphh_cu) \      # delete
#         -0.25*einsum("pqrs,abpq,ijrs->abij",v2spin,hhpp_cu,pphh_cu) \ # delete 
#         -2.*einsum("pqrs,iapr,jbqs->abij",v2spin,phph_cu,phph_cu) \   # delete
#         +0.5*einsum("pqrs,ap,bq,ijrs->abij",v2spin,hp_cu,hp_cu,pphh_cu) \
#         +0.5*einsum("pqrs,ir,js,abpq->abij",v2spin,ph_cu,ph_cu,hhpp_cu) \
#         -4.*einsum("pqrs,ap,ir,jbqs->abij",v2spin,hp_cu,ph_cu,phph_cu) \
#         +einsum("pqrs,ap,ijbqrs->abij",v2spin,hp_cu,pphphh_cu) \
#         +einsum("pqrs,ir,jabpqs->abij",v2spin,ph_cu,phhpph_cu)
#         # We can neglect this term for HF and CAS/Dyall cases!
#         #-0.25*einsum("pqrs,ijabpqrs->abij",v2spin,pphhpphh_cu)
    rAc = +2*einsum("pq,iq,uvwp,uj,va,wb->abij",vHFspin[2*nc:2*nc+2*no,:],ph_cu,phhp_cu,po,po,po) \
        -2*einsum("pq,ap,uvwq,ui,vj,wb->abij",vHFspin[:,2*nc:2*nc+2*no],hp_cu,pphh_cu,po,po,po) \
        +0.5*einsum("pqrs,ap,bq,uvrs,ui,vj->abij",v2spin[:,:,2*nc:2*nc+2*no,2*nc:2*nc+2*no],hp_cu,hp_cu,pphh_cu,po,po) \
        +0.5*einsum("pqrs,ir,js,uvpq,ua,vb->abij",v2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:,:],ph_cu,ph_cu,hhpp_cu,po,po) \
        -4.*einsum("pqrs,ap,ir,uvqs,uj,vb->abij",v2spin[:,2*nc:2*nc+2*no,:,2*nc:2*nc+2*no],hp_cu,ph_cu,phph_cu,po,po) \
        +einsum("pqrs,ap,uvwqrs,ui,vj,wb->abij",v2spin[:,2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no],hp_cu,pphphh_cu,po,po,po) \
        +einsum("pqrs,ir,uvwpqs,uj,va,wb->abij",v2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:,2*nc:2*nc+2*no],ph_cu,phhpph_cu,po,po,po)

    rB0 = +2*einsum("pq,ap,bqij->abij",vHFspin,hp_cu,t2) \
        -2*einsum("pq,iq,abjp->abij",vHFspin,ph_cu,t2) \
        -2*einsum("pq,qi,abjp->abij",vHFspin,t1,t2) \
        -2*einsum("pq,ap,bqij->abij",vHFspin,t1,t2) \
        +2.*einsum("pqrs,ap,ir,js,bq->abij",v2spin,hp_cu,ph_cu,ph_cu,t1) \
        -2.*einsum("pqrs,ap,bq,ir,sj->abij",v2spin,hp_cu,hp_cu,ph_cu,t1) \
        +4.*einsum("pqrs,ap,ir,sj,bq->abij",v2spin,hp_cu,ph_cu,t1,t1) \
        -einsum("pqrs,ap,bq,ri,sj->abij",v2spin,hp_cu,hp_cu,t1,t1) \
        -einsum("pqrs,ir,js,ap,bq->abij",v2spin,ph_cu,ph_cu,t1,t1) \
        +2.*einsum("pqrs,ap,ri,sj,bq->abij",v2spin,hp_cu,t1,t1,t1) \
        -2.*einsum("pqrs,ir,sj,ap,bq->abij",v2spin,ph_cu,t1,t1,t1) \
        -einsum("pqrs,ri,sj,ap,bq->abij",v2spin,t1,t1,t1,t1) \
        -0.5*einsum("pqrs,ap,bq,rsij->abij",v2spin,hp_cu,hp_cu,t2) \
        -0.5*einsum("pqrs,ir,js,abpq->abij",v2spin,ph_cu,ph_cu,t2) \
        -4.*einsum("pqrs,ap,ir,bsjq->abij",v2spin,hp_cu,ph_cu,t2) \
        +4.*einsum("pqrs,ir,ap,bsjq->abij",v2spin,ph_cu,t1,t2) \
        +2.*einsum("pqrs,ir,sp,abjq->abij",v2spin,ph_cu,t1,t2) \
        +einsum("pqrs,ap,bq,rsij->abij",v2spin,hp_cu,t1,t2) \
        -einsum("pqrs,ir,sj,abpq->abij",v2spin,ph_cu,t1,t2) \
        -2.*einsum("pqrs,ap,rq,bsij->abij",v2spin,hp_cu,t1,t2) \
        -4.*einsum("pqrs,ap,ri,bsjq->abij",v2spin,hp_cu,t1,t2) \
        +einsum("pqrs,arij,bspq->abij",v2spin,t2,t2) \
        +einsum("pqrs,abip,rsjq->abij",v2spin,t2,t2) \
        -0.25*einsum("pqrs,rsij,abpq->abij",v2spin,t2,t2) \
        -2.*einsum("pqrs,arip,bsjq->abij",v2spin,t2,t2) \
        +4.*einsum("pqrs,ri,ap,bsjq->abij",v2spin,t1,t1,t2) \
        +2.*einsum("pqrs,ri,sp,abjq->abij",v2spin,t1,t1,t2) \
        +2.*einsum("pqrs,ap,rq,bsij->abij",v2spin,t1,t1,t2) \
        -0.5*einsum("pqrs,ri,sj,abpq->abij",v2spin,t1,t1,t2) \
        -0.5*einsum("pqrs,ap,bq,rsij->abij",v2spin,t1,t1,t2)

#     rBc = -2*einsum("pq,iabp,qj->abij",vHFspin,phhp_cu,t1) \
#         -2*einsum("pq,ijaq,bp->abij",vHFspin,pphh_cu,t1) \
#         +4.*einsum("pqrs,ir,japs,bq->abij",v2spin,ph_cu,phph_cu,t1) \
#         +2.*einsum("pqrs,ir,jabp,sq->abij",v2spin,ph_cu,phhp_cu,t1) \
#         +einsum("pqrs,ir,abpq,sj->abij",v2spin,ph_cu,hhpp_cu,t1) \
#         -einsum("pqrs,ap,ijrs,bq->abij",v2spin,hp_cu,pphh_cu,t1) \
#         -2.*einsum("pqrs,ap,ijbr,sq->abij",v2spin,hp_cu,pphh_cu,t1) \
#         -4.*einsum("pqrs,ap,ibqr,sj->abij",v2spin,hp_cu,phph_cu,t1) \
#         +einsum("pqrs,iabpqr,sj->abij",v2spin,phhpph_cu,t1) \
#         +einsum("pqrs,ijabpr,sq->abij",v2spin,pphhph_cu,t1) \ # delete twxyz
#         -einsum("pqrs,ijaprs,bq->abij",v2spin,pphphh_cu,t1) \
#         +4.*einsum("pqrs,iapr,sj,bq->abij",v2spin,phph_cu,t1,t1) \
#         +0.5*einsum("pqrs,abpq,ri,sj->abij",v2spin,hhpp_cu,t1,t1) \
#         +0.5*einsum("pqrs,ijrs,ap,bq->abij",v2spin,pphh_cu,t1,t1) \
#         -2.*einsum("pqrs,iabp,rj,sq->abij",v2spin,phhp_cu,t1,t1) \
#         -2.*einsum("pqrs,ijar,bp,sq->abij",v2spin,pphh_cu,t1,t1) \
#         +0.25*einsum("pqrs,abpq,rsij->abij",v2spin,hhpp_cu,t2) \
#         +0.25*einsum("pqrs,ijrs,abpq->abij",v2spin,pphh_cu,t2) \
#         -einsum("pqrs,apqr,bsij->abij",v2spin,hpph_cu,t2) \
#         -einsum("pqrs,iabp,rsjq->abij",v2spin,phhp_cu,t2) \
#         -einsum("pqrs,ijar,bspq->abij",v2spin,pphh_cu,t2) \
#         -einsum("pqrs,iprs,abjq->abij",v2spin,pphh_cu,t2) \
#         -4.*einsum("pqrs,iapr,bsjq->abij",v2spin,phph_cu,t2)
    rBc = -2*einsum("pq,uvwp,qj,ui,va,wb->abij",vHFspin[2*nc:2*nc+2*no,:],phhp_cu,t1,po,po,po) \
        -2*einsum("pq,uvwq,bp,ui,vj,wa->abij",vHFspin[:,2*nc:2*nc+2*no],pphh_cu,t1,po,po,po) \
        +4.*einsum("pqrs,ir,uvps,bq,uj,va->abij",v2spin[2*nc:2*nc+2*no,:,:,2*nc:2*nc+2*no],ph_cu,phph_cu,t1,po,po) \
        +2.*einsum("pqrs,ir,uvwp,sq,uj,va,wb->abij",v2spin[2*nc:2*nc+2*no,:,:,:],ph_cu,phhp_cu,t1,po,po,po) \
        +einsum("pqrs,ir,uvpq,sj,ua,vb->abij",v2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:,:],ph_cu,hhpp_cu,t1,po,po) \
        -einsum("pqrs,ap,uvrs,bq,ui,vj->abij",v2spin[:,:,2*nc:2*nc+2*no,2*nc:2*nc+2*no],hp_cu,pphh_cu,t1,po,po) \
        -2.*einsum("pqrs,ap,uvwr,sq,ui,vj,wb->abij",v2spin[:,:,2*nc:2*nc+2*no,:],hp_cu,pphh_cu,t1,po,po,po) \
        -4.*einsum("pqrs,ap,uvqr,sj,ui,vb->abij",v2spin[:,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:],hp_cu,phph_cu,t1,po,po) \
        +einsum("pqrs,uvwpqr,sj,ui,va,wb->abij",v2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:],phhpph_cu,t1,po,po,po) \
        -einsum("pqrs,uvwprs,bq,ui,vj,wa->abij",v2spin[2*nc:2*nc+2*no,:,2*nc:2*nc+2*no,2*nc:2*nc+2*no],pphphh_cu,t1,po,po,po) \
        +4.*einsum("pqrs,uvpr,sj,bq,ui,va->abij",v2spin[2*nc:2*nc+2*no,:,2*nc:2*nc+2*no,:],phph_cu,t1,t1,po,po) \
        +0.5*einsum("pqrs,uvpq,ri,sj,ua,vb->abij",v2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:,:],hhpp_cu,t1,t1,po,po) \
        +0.5*einsum("pqrs,uvrs,ap,bq,ui,vj->abij",v2spin[:,:,2*nc:2*nc+2*no,2*nc:2*nc+2*no],pphh_cu,t1,t1,po,po) \
        -2.*einsum("pqrs,uvwp,rj,sq,ui,va,wb->abij",v2spin[2*nc:2*nc+2*no,:,:,:],phhp_cu,t1,t1,po,po,po) \
        -2.*einsum("pqrs,uvwr,bp,sq,ui,vj,wa->abij",v2spin[:,:,2*nc:2*nc+2*no,:],pphh_cu,t1,t1,po,po,po) \
        +0.25*einsum("pqrs,uvpq,rsij,ua,vb->abij",v2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:,:],hhpp_cu,t2,po,po) \
        +0.25*einsum("pqrs,uvrs,abpq,ui,vj->abij",v2spin[:,:,2*nc:2*nc+2*no,2*nc:2*nc+2*no],pphh_cu,t2,po,po) \
        -einsum("pqrs,upqr,bsij,ua->abij",v2spin[2*nc:2*nc+2*no,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:],hpph_cu,t2,po) \
        -einsum("pqrs,uvwp,rsjq,ui,va,wb->abij",v2spin[2*nc:2*nc+2*no,:,:,:],phhp_cu,t2,po,po,po) \
        -einsum("pqrs,uvwr,bspq,ui,vj,wa->abij",v2spin[:,:,2*nc:2*nc+2*no,:],pphh_cu,t2,po,po,po) \
        -einsum("pqrs,uprs,abjq,ui->abij",v2spin[2*nc:2*nc+2*no,:,2*nc:2*nc+2*no,2*nc:2*nc+2*no],pphh_cu,t2,po) \
        -4.*einsum("pqrs,uvpr,bsjq,ui,va->abij",v2spin[2*nc:2*nc+2*no,:,2*nc:2*nc+2*no,:],phph_cu,t2,po,po)

    # H0-equation
    rC0 = -einsum("pi,abjp->abij",hHFspin0,t2) \
        +einsum("pj,abip->abij",hHFspin0,t2) \
        -einsum("bp,apij->abij",hHFspin0,t2) \
        +einsum("ap,bpij->abij",hHFspin0,t2)

    rC0i = -einsum("pqis,pa,qb,sj->abij",h2spin0,ph_cu,ph_cu,t1) \
        +2.*einsum("pqis,pa,sj,bq->abij",h2spin0,ph_cu,hp_cu,t1) \
        -2.*einsum("pqis,pa,sj,bq->abij",h2spin0,ph_cu,t1,t1) \
        +einsum("pqis,sj,ap,bq->abij",h2spin0,hp_cu,t1,t1) \
        -einsum("pqis,sj,ap,bq->abij",h2spin0,t1,t1,t1) \
        +0.5*einsum("pqis,sj,abpq->abij",h2spin0,hp_cu,t2) \
        +2.*einsum("pqis,pa,bsjq->abij",h2spin0,ph_cu,t2) \
        -0.5*einsum("pqis,sj,abpq->abij",h2spin0,t1,t2) \
        +einsum("pqis,sp,abjq->abij",h2spin0,t1,t2) \
        +2.*einsum("pqis,ap,bsjq->abij",h2spin0,t1,t2)

#     rCci = -einsum("pqis,pjab,sq->abij",h2spin0,pphh_cu,t1) \ # delete txy=0
#         +0.5*einsum("pqis,pqab,sj->abij",h2spin0,pphh_cu,t1) \
#         +2.*einsum("pqis,psja,bq->abij",h2spin0,phph_cu,t1)
    rCci = 0.5*einsum("pqis,pquv,sj,ua,vb->abij",h2spin0[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:,:],pphh_cu,t1,po,po) \
        +2.*einsum("pqis,psuv,bq,uj,va->abij",h2spin0[2*nc:2*nc+2*no,:,:,2*nc:2*nc+2*no],phph_cu,t1,po,po)

    rC0j = +einsum("pqjs,pa,qb,si->abij",h2spin0,ph_cu,ph_cu,t1) \
        +2.*einsum("pqjs,is,pa,bq->abij",h2spin0,ph_cu,ph_cu,t1) \
        +einsum("pqjs,is,ap,bq->abij",h2spin0,ph_cu,t1,t1) \
        +2.*einsum("pqjs,pa,si,bq->abij",h2spin0,ph_cu,t1,t1) \
        +einsum("pqjs,si,ap,bq->abij",h2spin0,t1,t1,t1) \
        -2.*einsum("pqjs,pa,bsiq->abij",h2spin0,ph_cu,t2) \
        +0.5*einsum("pqjs,is,abpq->abij",h2spin0,ph_cu,t2) \
        -2.*einsum("pqjs,ap,bsiq->abij",h2spin0,t1,t2) \
        -einsum("pqjs,sp,abiq->abij",h2spin0,t1,t2) \
        +0.5*einsum("pqjs,si,abpq->abij",h2spin0,t1,t2)

#     rCcj = -2.*einsum("pqjs,ipsa,bq->abij",h2spin0,pphh_cu,t1) \
#         -einsum("pqjs,ipab,sq->abij",h2spin0,pphh_cu,t1) \    # delete 
#         -0.5*einsum("pqjs,pqab,si->abij",h2spin0,pphh_cu,t1)
    rCcj = -2.*einsum("pqjs,upsv,bq,ui,va->abij",h2spin0[2*nc:2*nc+2*no,:,:,2*nc:2*nc+2*no],pphh_cu,t1,po,po) \
        -0.5*einsum("pqjs,pquv,si,ua,vb->abij",h2spin0[2*nc:2*nc+2*no,2*nc:2*nc+2*no,:,:],pphh_cu,t1,po,po)

    rC0b = -einsum("bqrs,ir,js,aq->abij",h2spin0,ph_cu,ph_cu,t1) \
        -2.*einsum("bqrs,ir,qa,sj->abij",h2spin0,ph_cu,ph_cu,t1) \
        -einsum("bqrs,qa,ri,sj->abij",h2spin0,ph_cu,t1,t1) \
        -2.*einsum("bqrs,ir,sj,aq->abij",h2spin0,ph_cu,t1,t1) \
        -einsum("bqrs,ri,sj,aq->abij",h2spin0,t1,t1,t1) \
        +2.*einsum("bqrs,ir,asjq->abij",h2spin0,ph_cu,t2) \
        -0.5*einsum("bqrs,qa,rsij->abij",h2spin0,ph_cu,t2) \
        +2.*einsum("bqrs,ri,asjq->abij",h2spin0,t1,t2) \
        +einsum("bqrs,rq,asij->abij",h2spin0,t1,t2) \
        -0.5*einsum("bqrs,aq,rsij->abij",h2spin0,t1,t2)

#     rCcb = +2.*einsum("bqrs,iqra,sj->abij",h2spin0,pphh_cu,t1) \
#         +0.5*einsum("bqrs,ijrs,aq->abij",h2spin0,pphh_cu,t1) \
#         -einsum("bqrs,ijra,sq->abij",h2spin0,pphh_cu,t1)  # delete
    rCcb = +2.*einsum("bqrs,uqrv,sj,ui,va->abij",h2spin0[:,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:],pphh_cu,t1,po,po) \
        +0.5*einsum("bqrs,uvrs,aq,ui,vj->abij",h2spin0[:,:,2*nc:2*nc+2*no,2*nc:2*nc+2*no],pphh_cu,t1,po,po)

    rC0a = +einsum("aqrs,ir,js,bq->abij",h2spin0,ph_cu,ph_cu,t1) \
        -2.*einsum("aqrs,bq,ir,sj->abij",h2spin0,hp_cu,ph_cu,t1) \
        +2.*einsum("aqrs,ir,sj,bq->abij",h2spin0,ph_cu,t1,t1) \
        -einsum("aqrs,bq,ri,sj->abij",h2spin0,hp_cu,t1,t1) \
        +einsum("aqrs,ri,sj,bq->abij",h2spin0,t1,t1,t1) \
        -0.5*einsum("aqrs,bq,rsij->abij",h2spin0,hp_cu,t2) \
        -2.*einsum("aqrs,ir,bsjq->abij",h2spin0,ph_cu,t2) \
        +0.5*einsum("aqrs,bq,rsij->abij",h2spin0,t1,t2) \
        -einsum("aqrs,rq,bsij->abij",h2spin0,t1,t2) \
        -2.*einsum("aqrs,ri,bsjq->abij",h2spin0,t1,t2)

#     rCca = -0.5*np.einsum("aqrs,ijrs,bq->abij",h2spin0,pphh_cu,t1) \
#         -np.einsum("aqrs,ijbr,sq->abij",h2spin0,pphh_cu,t1) \ # delete
#         -2.*np.einsum("aqrs,ibqr,sj->abij",h2spin0,phph_cu,t1)
    rCca = -0.5*np.einsum("aqrs,uvrs,bq,ui,vj->abij",h2spin0[:,:,2*nc:2*nc+2*no,2*nc:2*nc+2*no],pphh_cu,t1,po,po) \
        -2.*np.einsum("aqrs,uvqr,sj,ui,vb->abij",h2spin0[:,2*nc:2*nc+2*no,2*nc:2*nc+2*no,:],phph_cu,t1,po,po)

    rAB = rA0 + rB0 + rAc + rBc
    rAB = 0.5*(rAB - einsum('abij->baij',rAB))
    rAB = 0.5*(rAB - einsum('abij->abji',rAB))

    rCij = rC0i + rC0j + rCci + rCcj
    rCij = 0.5*(rCij - einsum('abij->baij',rCij))
    rCab = rC0a + rC0b + rCca + rCcb
    rCab = 0.5*(rCab - einsum('abij->abji',rCab))
    rC = rC0 + rCij + rCab

    residual = rAB + rC
    return residual

