import numpy as np
def calibrate(prob,y):
    scores=1-prob[np.arange(len(y)),y]
    return float(np.sort(np.r_[scores,1])[int(np.ceil(.95*(len(y)+1)))-1])

def decision(p,bounds,q):
    selected=np.flatnonzero(1-p<=q)
    uncertain=len(selected)!=1 or np.max(bounds[1]-bounds[0])>.35
    return selected,uncertain
