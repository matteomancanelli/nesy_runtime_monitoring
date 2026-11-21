import itertools, random
# Product-t-norm fuzzy LTLf (dLTLf default) vs exact probability, independent Bernoulli atoms per step.
def fuzzy_resp(a,b):            # G(a -> F b), evaluated backward as in dLTLf
    L=len(a); Fb=[0]*(L+1); v=1.0
    for i in reversed(range(L)):
        Fb[i]=b[i]+Fb[i+1]-b[i]*Fb[i+1]
    for i in range(L):
        imp=1-a[i]+a[i]*Fb[i]   # a->Fb = not a  or Fb  (prob. sum)
        v*=imp
    return v
def fuzzy_F(a):
    v=0.0
    for x in reversed(a): v=x+v-x*v
    return v
def exact(pred,a,b):
    L=len(a); tot=0.0
    for bits in itertools.product([0,1],repeat=2*L):
        A,B=bits[:L],bits[L:]; w=1.0
        for i in range(L):
            w*= a[i] if A[i] else 1-a[i]; w*= b[i] if B[i] else 1-b[i]
        if pred(A,B): tot+=w
    return tot
resp=lambda A,B: all((not A[i]) or any(B[i:]) for i in range(len(A)))
Fa=lambda A,B: any(A)
random.seed(0)
for L in (2,4,6,8):
    worst=0; worstF=0
    for _ in range(200):
        a=[random.random() for _ in range(L)]; b=[random.random() for _ in range(L)]
        worst=max(worst,abs(fuzzy_resp(a,b)-exact(resp,a,b)))
        worstF=max(worstF,abs(fuzzy_F(a)-exact(Fa,a,b)))
    a=[0.5]*L;b=[0.5]*L
    print(f"L={L}: response max|fuzzy-exact|={worst:.3f}  (p=.5: fuzzy {fuzzy_resp(a,b):.3f} vs exact {exact(resp,a,b):.3f});  F a max err={worstF:.1e}")
