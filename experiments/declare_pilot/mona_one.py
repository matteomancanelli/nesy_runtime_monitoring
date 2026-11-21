import sys, time, resource
resource.setrlimit(resource.RLIMIT_AS,(1_500_000_000,)*2)
from ltlf2dfa.parser.ltlf import LTLfParser
f=sys.argv[1]; t=time.time()
dot=LTLfParser()(f).to_dfa()
import re
n=len(set(re.findall(r'^\s*(\d+)\s*\[', dot, re.M))) or len(set(re.findall(r'(\d+) -> ', dot)))
print(n, f"{time.time()-t:.2f}")
