import numpy as np
#from numpy import einsum as einsum
from opt_einsum import contract as einsum

def getCumulant(norb,dm1full,dm2full,dm3full):
    iden = np.identity(2*norb)

    # <ph>
    ph = dm1full
    ph_cu = ph
    # <hp>
    hp = iden - ph
    hp_cu = hp

    #
    # 2-RDM and cumulants
    #
    # <p1p2h3p4h5h6> = delta[h3p4]<p1p2h5h6> - <p1p2p4h3h5h6>
    # 1. <pphh>_cu = <p1p2h3h4>_cu = <p1p2h3h4> - <p1h4><p2h3> + <p1h3><p2h4>
    pphh = dm2full
    pphh_cu = pphh \
            +einsum("ik,jl->ijkl",ph_cu,ph_cu) \
            -einsum("il,jk->ijkl",ph_cu,ph_cu)
    print('pphh_cu:',pphh_cu.shape,np.linalg.norm(pphh_cu))
    # 2. <phph>_cu = <p1h2p3h4>_cu = <p1h2p3h4> - <p1h2><p3h4> - <p1h4><h2p3>
    # <p1h2p3h4> = <delta[h2,p3]<p1h4> - <p1p3h2h4>
    phph = einsum('il,jk->ijkl',ph,iden) \
            - einsum('ikjl->ijkl',dm2full)
    phph_cu = phph \
            -einsum("il,jk->ijkl",ph_cu,hp_cu) \
            -einsum("ij,kl->ijkl",ph_cu,ph_cu)
    print('phph_cu:',phph_cu.shape,np.linalg.norm(phph_cu))
    # 3. <phhp>_cu = <p1h2h3p4>_cu = <p1h2h3p4> - <p1h2><h3p4> + <p1h3><h2p4>
    # <p1h2h3p4> = delta[h3p4]<p1h2> - <p1h2p4h3>
    phhp = einsum('ij,kl->ijkl',ph,iden) \
            - einsum('ijlk->ijkl',phph)
    phhp_cu = phhp \
            +einsum("ik,jl->ijkl",ph_cu,hp_cu) \
            -einsum("ij,kl->ijkl",ph_cu,hp_cu)
    print('phhp_cu:',phhp_cu.shape,np.linalg.norm(phhp_cu))
    # 4. <hpph>_cu = <h1p2p3h4>_cu = <h1p2p3h4> - <h1p2><p3h4> + <h1p3><p2h4>
    # <h1p2p3h4> = delta[h1,p2]<p3h4> - <p2h1p3h4>
    hpph = einsum('ij,kl->ijkl',iden,ph) \
            - einsum('jikl->ijkl',phph)
    hpph_cu = hpph \
            +einsum("ik,jl->ijkl",hp_cu,ph_cu) \
            -einsum("ij,kl->ijkl",hp_cu,ph_cu)
    print('hpph_cu:',hpph_cu.shape,np.linalg.norm(hpph_cu))
    # 5. <hhpp>_cu = <h1h2p3p4>_cu = <h1h2p3p4> - <h1p4><h2p3> + <h1p3><h2p4>
    # <h1h2p3p4> = delta[h2p3]<h1p4> - <h1p3h2p4> = delta[h2p3]<h1p4> - delta[h2p4]<h1p3> + <h1p3p4h2>
    hhpp = einsum('il,jk->ijkl',hp,iden) \
            - einsum('ik,jl->ijkl',hp,iden) \
            + einsum('iklj->ijkl',hpph)
    hhpp_cu = hhpp \
            +einsum("ik,jl->ijkl",hp_cu,hp_cu) \
            -einsum("il,jk->ijkl",hp_cu,hp_cu)
    print('hhpp_cu:',hhpp_cu.shape,np.linalg.norm(hhpp_cu))

    #
    # 3-RDM and cumulants
    #
    # 1. <p1p2h3p4h5h6> = delta[h3p4]<p1p2h5h6> - <p1p2p4h3h5h6>
    pphphh = einsum('kl,ijmn->ijklmn',iden,dm2full) \
            - einsum('ijlkmn->ijklmn',dm3full)
    pphphh_cu = pphphh \
                +einsum("im,jn,kl->ijklmn",ph_cu,ph_cu,hp_cu) \
                -einsum("in,jm,kl->ijklmn",ph_cu,ph_cu,hp_cu) \
                -einsum("ik,jm,ln->ijklmn",ph_cu,ph_cu,ph_cu) \
                +einsum("im,jk,ln->ijklmn",ph_cu,ph_cu,ph_cu) \
                +einsum("ik,jn,lm->ijklmn",ph_cu,ph_cu,ph_cu) \
                -einsum("in,jk,lm->ijklmn",ph_cu,ph_cu,ph_cu) \
                +einsum("ijkm,ln->ijklmn",pphh_cu,ph_cu) \
                -einsum("ikln,jm->ijklmn",phph_cu,ph_cu) \
                +einsum("im,jkln->ijklmn",ph_cu,phph_cu) \
                -einsum("ijkn,lm->ijklmn",pphh_cu,ph_cu) \
                +einsum("iklm,jn->ijklmn",phph_cu,ph_cu) \
                -einsum("in,jklm->ijklmn",ph_cu,phph_cu) \
                -einsum("ijmn,kl->ijklmn",pphh_cu,hp_cu) \
                +einsum("ik,jlmn->ijklmn",ph_cu,pphh_cu) \
                -einsum("ilmn,jk->ijklmn",pphh_cu,ph_cu)
    print('pphphh_cu:',pphphh_cu.shape,np.linalg.norm(pphphh_cu))
    # 2. <p1p2h3h4p5h6> = delta[h4p5]<p1p2h3h6> - <p1p2h3p5h4h6>
    pphhph = einsum('lm,ijkn->ijklmn',iden,dm2full) \
            - einsum('ijkmln->ijklmn',pphphh)
    pphhph_cu = pphhph \
                -einsum("il,jn,km->ijklmn",ph_cu,ph_cu,hp_cu) \
                +einsum("in,jl,km->ijklmn",ph_cu,ph_cu,hp_cu) \
                +einsum("ik,jn,lm->ijklmn",ph_cu,ph_cu,hp_cu) \
                -einsum("in,jk,lm->ijklmn",ph_cu,ph_cu,hp_cu) \
                +einsum("ik,jl,mn->ijklmn",ph_cu,ph_cu,ph_cu) \
                -einsum("il,jk,mn->ijklmn",ph_cu,ph_cu,ph_cu) \
                +einsum("ijln,km->ijklmn",pphh_cu,hp_cu) \
                -einsum("ijkn,lm->ijklmn",pphh_cu,hp_cu) \
                +einsum("iklm,jn->ijklmn",phhp_cu,ph_cu) \
                -einsum("in,jklm->ijklmn",ph_cu,phhp_cu) \
                +einsum("ikmn,jl->ijklmn",phph_cu,ph_cu) \
                -einsum("il,jkmn->ijklmn",ph_cu,phph_cu) \
                -einsum("ijkl,mn->ijklmn",pphh_cu,ph_cu) \
                +einsum("ik,jlmn->ijklmn",ph_cu,phph_cu) \
                -einsum("ilmn,jk->ijklmn",phph_cu,ph_cu)
    print('pphhph_cu:',pphhph_cu.shape,np.linalg.norm(pphhph_cu))
    # 3. <p1h2p3p4h5h6> = delta[h2p3]<p1p4h5h6> - <p1p3h2p4h5h6>
    phpphh = einsum('jk,ilmn->ijklmn',iden,dm2full) \
            - einsum('ikjlmn->ijklmn',pphphh)
    phpphh_cu = phpphh \
                -einsum("im,jl,kn->ijklmn",ph_cu,hp_cu,ph_cu) \
                +einsum("in,jl,km->ijklmn",ph_cu,hp_cu,ph_cu) \
                +einsum("im,jk,ln->ijklmn",ph_cu,hp_cu,ph_cu) \
                -einsum("in,jk,lm->ijklmn",ph_cu,hp_cu,ph_cu) \
                +einsum("ij,km,ln->ijklmn",ph_cu,ph_cu,ph_cu) \
                -einsum("ij,kn,lm->ijklmn",ph_cu,ph_cu,ph_cu) \
                +einsum("ijln,km->ijklmn",phph_cu,ph_cu) \
                +einsum("ijkm,ln->ijklmn",phph_cu,ph_cu) \
                +einsum("im,jkln->ijklmn",ph_cu,hpph_cu) \
                -einsum("ijlm,kn->ijklmn",phph_cu,ph_cu) \
                -einsum("ijkn,lm->ijklmn",phph_cu,ph_cu) \
                -einsum("in,jklm->ijklmn",ph_cu,hpph_cu) \
                +einsum("ikmn,jl->ijklmn",pphh_cu,hp_cu) \
                -einsum("ilmn,jk->ijklmn",pphh_cu,hp_cu) \
                -einsum("ij,klmn->ijklmn",ph_cu,pphh_cu)
    print('phpphh_cu:',phpphh_cu.shape,np.linalg.norm(phpphh_cu))
    # 4. <p1h2h3p4p5h6> = delta[h3p4]<p1h2p5h6> - <p1h2p4h3p5h6>
    #                   = delta[h3p4]<p1h2p5h6>
    #                    -delta[h2p4]<p1h3p5h6>
    #                    +<p1p4h2h3p5h6>
    phhpph = einsum('kl,ijmn->ijklmn',iden,phph) \
            -einsum('jl,ikmn->ijklmn',iden,phph) \
            +einsum('iljkmn->ijklmn',pphhph)
    phhpph_cu = phhpph \
                +einsum("in,jl,km->ijklmn",ph_cu,hp_cu,hp_cu) \
                -einsum("in,jm,kl->ijklmn",ph_cu,hp_cu,hp_cu) \
                -einsum("ik,jm,ln->ijklmn",ph_cu,hp_cu,ph_cu) \
                +einsum("ik,jl,mn->ijklmn",ph_cu,hp_cu,ph_cu) \
                +einsum("ij,km,ln->ijklmn",ph_cu,hp_cu,ph_cu) \
                -einsum("ij,kl,mn->ijklmn",ph_cu,hp_cu,ph_cu) \
                +einsum("ijln,km->ijklmn",phph_cu,hp_cu) \
                +einsum("ijkm,ln->ijklmn",phhp_cu,ph_cu) \
                -einsum("ikln,jm->ijklmn",phph_cu,hp_cu) \
                -einsum("in,jklm->ijklmn",ph_cu,hhpp_cu) \
                +einsum("ikmn,jl->ijklmn",phph_cu,hp_cu) \
                -einsum("ijmn,kl->ijklmn",phph_cu,hp_cu) \
                -einsum("ijkl,mn->ijklmn",phhp_cu,ph_cu) \
                +einsum("ik,jlmn->ijklmn",ph_cu,hpph_cu) \
                -einsum("ij,klmn->ijklmn",ph_cu,hpph_cu)
    print('phhpph_cu:',phhpph_cu.shape,np.linalg.norm(phhpph_cu))
    return ph_cu,hp_cu,\
            pphh_cu,phph_cu,phhp_cu,hpph_cu,hhpp_cu,\
            pphphh_cu,pphhph_cu,phpphh_cu,phhpph_cu


def getCumulant1234(norb,dm1full,dm2full,dm3full,dm4full):
    iden = np.identity(2*norb)
    # <ph>
    ph = dm1full
    ph_cu = ph
    # <hp>
    hp = iden - ph
    hp_cu = hp

    # 2-RDM and cumulants
    # 1. <pphh>_cu = <p1p2h3h4>_cu = <p1p2h3h4> - <p1h4><p2h3> + <p1h3><p2h4>
    pphh_cu = dm2full \
            +einsum("ik,jl->ijkl",ph_cu,ph_cu) \
            -einsum("il,jk->ijkl",ph_cu,ph_cu)
    print('pphh_cu:',pphh_cu.shape,np.linalg.norm(pphh_cu))
    # 3-RDM and cumulants
    ppphhh_cu = dm3full \
            +einsum("il,jm,kn->ijklmn",ph_cu,ph_cu,ph_cu) \
            -einsum("im,jl,kn->ijklmn",ph_cu,ph_cu,ph_cu) \
            -einsum("il,jn,km->ijklmn",ph_cu,ph_cu,ph_cu) \
            +einsum("in,jl,km->ijklmn",ph_cu,ph_cu,ph_cu) \
            +einsum("im,jn,kl->ijklmn",ph_cu,ph_cu,ph_cu) \
            -einsum("in,jm,kl->ijklmn",ph_cu,ph_cu,ph_cu) \
            +einsum("ijln,km->ijklmn",pphh_cu,ph_cu) \
            -einsum("ikln,jm->ijklmn",pphh_cu,ph_cu) \
            +einsum("im,jkln->ijklmn",ph_cu,pphh_cu) \
            -einsum("ijlm,kn->ijklmn",pphh_cu,ph_cu) \
            +einsum("iklm,jn->ijklmn",pphh_cu,ph_cu) \
            -einsum("in,jklm->ijklmn",ph_cu,pphh_cu) \
            +einsum("ikmn,jl->ijklmn",pphh_cu,ph_cu) \
            -einsum("il,jkmn->ijklmn",ph_cu,pphh_cu) \
            -einsum("ijmn,kl->ijklmn",pphh_cu,ph_cu)
    print('ppphhh_cu:',ppphhh_cu.shape,np.linalg.norm(ppphhh_cu))
    # 4-RDM and cumulants
    pppphhhh_cu = dm4full \
            -einsum("im,jn,kp,lq->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("in,jm,kp,lq->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("im,jp,kn,lq->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            -einsum("ip,jm,kn,lq->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            -einsum("in,jp,km,lq->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("ip,jn,km,lq->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("im,jn,kq,lp->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            -einsum("in,jm,kq,lp->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            -einsum("im,jq,kn,lp->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("iq,jm,kn,lp->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("in,jq,km,lp->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            -einsum("iq,jn,km,lp->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            -einsum("im,jp,kq,ln->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("ip,jm,kq,ln->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("im,jq,kp,ln->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            -einsum("iq,jm,kp,ln->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            -einsum("ip,jq,km,ln->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("iq,jp,km,ln->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("in,jp,kq,lm->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            -einsum("ip,jn,kq,lm->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            -einsum("in,jq,kp,lm->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("iq,jn,kp,lm->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("ip,jq,kn,lm->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            -einsum("iq,jp,kn,lm->ijklmnpq",ph_cu,ph_cu,ph_cu,ph_cu) \
            +einsum("ijmq,kn,lp->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("ikmq,jn,lp->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("in,jkmq,lp->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("ijmq,kp,ln->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("ikmq,jp,ln->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("ip,jkmq,ln->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("ilmq,jn,kp->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("in,jlmq,kp->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("ilmq,jp,kn->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("ip,jlmq,kn->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("in,jp,klmq->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            -einsum("ip,jn,klmq->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            -einsum("ijmp,kn,lq->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("ikmp,jn,lq->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("in,jkmp,lq->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("ijmp,kq,ln->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("ikmp,jq,ln->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("iq,jkmp,ln->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("ilmp,jn,kq->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("in,jlmp,kq->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("ilmp,jq,kn->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("iq,jlmp,kn->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("in,jq,klmp->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            +einsum("iq,jn,klmp->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            +einsum("ijmn,kp,lq->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("ikmn,jp,lq->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("ip,jkmn,lq->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("ijmn,kq,lp->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("ikmn,jq,lp->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("iq,jkmn,lp->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("ilmn,jp,kq->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("ip,jlmn,kq->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("ilmn,jq,kp->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("iq,jlmn,kp->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("ip,jq,klmn->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            -einsum("iq,jp,klmn->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            +einsum("iknq,jm,lp->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("im,jknq,lp->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("ijnq,km,lp->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("ilnq,jm,kp->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("im,jlnq,kp->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("ilnq,jp,km->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("ip,jlnq,km->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("im,jp,klnq->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            +einsum("ip,jm,klnq->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            +einsum("ijnq,kp,lm->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("iknq,jp,lm->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("ip,jknq,lm->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("iknp,jm,lq->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("im,jknp,lq->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("ijnp,km,lq->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("ilnp,jm,kq->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("im,jlnp,kq->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("ilnp,jq,km->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("iq,jlnp,km->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("im,jq,klnp->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            -einsum("iq,jm,klnp->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            -einsum("ijnp,kq,lm->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("iknp,jq,lm->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("iq,jknp,lm->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("ilpq,jm,kn->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("im,jlpq,kn->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("ilpq,jn,km->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("in,jlpq,km->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("im,jn,klpq->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            -einsum("in,jm,klpq->ijklmnpq",ph_cu,ph_cu,pphh_cu) \
            -einsum("ikpq,jm,ln->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("im,jkpq,ln->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            +einsum("ijpq,km,ln->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            +einsum("ikpq,jn,lm->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("in,jkpq,lm->ijklmnpq",ph_cu,pphh_cu,ph_cu) \
            -einsum("ijpq,kn,lm->ijklmnpq",pphh_cu,ph_cu,ph_cu) \
            -einsum("ikmp,jlnq->ijklmnpq",pphh_cu,pphh_cu) \
            +einsum("ilnq,jkmp->ijklmnpq",pphh_cu,pphh_cu) \
            +einsum("ijmp,klnq->ijklmnpq",pphh_cu,pphh_cu) \
            -einsum("iknq,jlmp->ijklmnpq",pphh_cu,pphh_cu) \
            +einsum("ilmp,jknq->ijklmnpq",pphh_cu,pphh_cu) \
            +einsum("ijnq,klmp->ijklmnpq",pphh_cu,pphh_cu) \
            -einsum("ijkmnq,lp->ijklmnpq",ppphhh_cu,ph_cu) \
            +einsum("ijlmnq,kp->ijklmnpq",ppphhh_cu,ph_cu) \
            -einsum("iklmnq,jp->ijklmnpq",ppphhh_cu,ph_cu) \
            +einsum("ip,jklmnq->ijklmnpq",ph_cu,ppphhh_cu) \
            +einsum("ikmq,jlnp->ijklmnpq",pphh_cu,pphh_cu) \
            -einsum("ilnp,jkmq->ijklmnpq",pphh_cu,pphh_cu) \
            -einsum("ijmq,klnp->ijklmnpq",pphh_cu,pphh_cu) \
            +einsum("iknp,jlmq->ijklmnpq",pphh_cu,pphh_cu) \
            -einsum("ilmq,jknp->ijklmnpq",pphh_cu,pphh_cu) \
            -einsum("ijnp,klmq->ijklmnpq",pphh_cu,pphh_cu) \
            +einsum("ijkmnp,lq->ijklmnpq",ppphhh_cu,ph_cu) \
            -einsum("ijlmnp,kq->ijklmnpq",ppphhh_cu,ph_cu) \
            +einsum("iklmnp,jq->ijklmnpq",ppphhh_cu,ph_cu) \
            -einsum("iq,jklmnp->ijklmnpq",ph_cu,ppphhh_cu) \
            +einsum("ijkmpq,ln->ijklmnpq",ppphhh_cu,ph_cu) \
            -einsum("ijlmpq,kn->ijklmnpq",ppphhh_cu,ph_cu) \
            +einsum("iklmpq,jn->ijklmnpq",ppphhh_cu,ph_cu) \
            -einsum("in,jklmpq->ijklmnpq",ph_cu,ppphhh_cu) \
            +einsum("ikmn,jlpq->ijklmnpq",pphh_cu,pphh_cu) \
            -einsum("ilpq,jkmn->ijklmnpq",pphh_cu,pphh_cu) \
            -einsum("ijmn,klpq->ijklmnpq",pphh_cu,pphh_cu) \
            +einsum("ikpq,jlmn->ijklmnpq",pphh_cu,pphh_cu) \
            -einsum("ilmn,jkpq->ijklmnpq",pphh_cu,pphh_cu) \
            -einsum("ijpq,klmn->ijklmnpq",pphh_cu,pphh_cu) \
            +einsum("ijlnpq,km->ijklmnpq",ppphhh_cu,ph_cu) \
            -einsum("iklnpq,jm->ijklmnpq",ppphhh_cu,ph_cu) \
            +einsum("im,jklnpq->ijklmnpq",ph_cu,ppphhh_cu) \
            -einsum("ijknpq,lm->ijklmnpq",ppphhh_cu,ph_cu) 
    print('pppphhhh_cu:',pppphhhh_cu.shape,np.linalg.norm(pppphhhh_cu))
    return ph_cu,hp_cu,pphh_cu,ppphhh_cu,pppphhhh_cu
