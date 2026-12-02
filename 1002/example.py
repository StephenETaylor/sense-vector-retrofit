"""
This is a piece of example code, which is more-or-less hardwired.
"""
import numpy as np
import gensim.models as gm
from nltk.corpus import wordnet as wn

startWord = 'table'
embedding = '~/spring26/additive/English12/model.bin'

model = None  # but global...
stats = dict()      # key with integers, 1 .. 10 -- list of cosine similarities
                    # at that key rank

def dist_stats(dist, sim):
    global stats
    lis = stats.get(dist, None)
    if lis is None: 
        stats[dist] = [sim]
        return
    lis.append(sim)



def main():
    """
    main exists only to find example synsets to 
    test (using example() 
    """
    global model

    wl = []
    for ss in wn.synsets(startWord):
        wl.append(ss)
        
        for lemma in ss.lemmas():
            lname = lemma.name()
            wl.append(lname)
            wl.append(len(wn.synsets(lname)))

    print(wl)

    model = gm.KeyedVectors.load_word2vec_format(embedding, binary = True)

    for ss in wn.synsets(startWord):
        n,e,l = example(ss)
        if not e:
            print (ss,n,l)
    for distk in sorted(stats.keys()):
        distl = stats[distk]
        print(f'{distl} ({len(distl)}) mean cos: {sum(distl)/len(distl)}')



def example(ss):
    """
    The idea of this routine is to attempt to approximate to what degree the 
    various 'synonyms' of this synset approximate the synset.
    This might be guessed from the number of synsets of each synonym lemma,
    but my plan is to find which lemmas are 'closer' by looking at their
    distance from each other.  Only makes sense if we have three or more ...
    If one of the three has only one synset, we could make that the center.
    """
    global stats

    if type(ss) == type('s'):
        synset_obj = wn.synset(ss)
    else:
        synset_obj = ss
    lemmas = synset_obj.lemmas()
    neighbors = []
    errflag = False
    for i in lemmas:
        nm = i.name()
        st = len(wn.synsets(nm))
        if nm in model.key_to_index:
            neighbors.append((nm,st,model.most_similar(nm)))
        else:
            neighbors.append((nm,st,'*no embedding*'))
            errflag = True
    #print(neighbors)
    least = leastNm = None
    if not errflag:
        # gather some statistics
        for l in neighbors:
            nm, sc, near = l
            if least is None or sc < least:
                least = sc
                leastNm = nm
            for i,(w,d) in enumerate(near):
                dist_stats(i,d)


    return neighbors, errflag, leastNm


if __name__ == '__main__': main()
