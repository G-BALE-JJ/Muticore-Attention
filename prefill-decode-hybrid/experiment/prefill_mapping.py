"""Use idle workers for N stripes while retaining each existing 64-row TU group."""
from itertools import groupby


def split_n(tasks, workers):
    result=[]
    for _, wave in groupby(tasks,key=lambda t:t[0]):
        group=list(wave)
        eligible=(len(group)*2<=workers and any(t[7]>1 for t in group) and
                  all(t[2]==0 and t[3]==1 and t[16]==0 and not t[31] for t in group) and
                  sorted(t[1] for t in group)==list(range(len(group))) and
                  len({(t[5],t[8],t[9],t[12],t[13]) for t in group})==1)
        if not eligible:
            result.extend(group)
            continue
        tiles=(group[0][8]+63)//64
        stripes=min(workers//len(group),tiles)
        width=64*((tiles+stripes-1)//stripes)
        for old in group:
            for stripe,col in enumerate(range(0,old[8],width)):
                t=old.copy()
                t[1]=old[1]+stripe*len(group)
                t[5]+=col*t[13]
                t[6]+=col*t[15]
                t[8]=min(width,old[8]-col)
                result.append(t)
    return result
