"""Select the exact closest pair of proxy spheres without a dense batch-by-pair matrix."""
import torch
import triton
import triton.language as tl


@triton.jit
def _nearest(A,B,RA,RB,Pair,Gap,NA:tl.constexpr,NB:tl.constexpr,BLOCK:tl.constexpr):
    j=tl.program_id(0)%NB
    n=tl.program_id(0)//NB
    i=tl.arange(0,BLOCK)
    good=i<NA
    ai=(n*NA+i)*3
    bj=(n*NB+j)*3
    x=tl.load(A+ai,mask=good,other=0.)-tl.load(B+bj)
    y=tl.load(A+ai+1,mask=good,other=0.)-tl.load(B+bj+1)
    z=tl.load(A+ai+2,mask=good,other=0.)-tl.load(B+bj+2)
    dist=tl.sqrt(x*x+y*y+z*z)-tl.load(RA+i,mask=good,other=0.)-tl.load(RB+j)
    dist=tl.where(good,dist,float("inf"))
    tl.store(Pair+n*NB+j,tl.argmin(dist,axis=0))
    tl.store(Gap+n*NB+j,tl.min(dist,axis=0))


def nearest(a,b,ra,rb):
    n,na,_=a.shape
    nb=len(rb)
    pair=torch.empty((n,nb),device=a.device,dtype=torch.int32)
    gap=torch.empty((n,nb),device=a.device,dtype=a.dtype)
    with torch.no_grad():
        _nearest[(nb*n,)](a.contiguous(),b.contiguous(),ra,rb,pair,gap,na,nb,triton.next_power_of_2(na))
        j=gap.argmin(-1)
        rows=torch.arange(n,device=a.device)
        i=pair[rows,j].long()
    return torch.linalg.vector_norm(a[rows,i]-b[rows,j],dim=-1)-ra[i]-rb[j]
