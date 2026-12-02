"""
This is a piece of example code, which is more-or-less hardwired.
"""
import gensim.models as gm
import math
from nltk.corpus import wordnet as wn
import numpy as np
import random

startWord = 'table'
embedding = '~/spring26/additive/English12/model.bin'

model = None  # but global...
model = gm.KeyedVectors.load_word2vec_format(embedding, binary = True)

stats = dict()      # key with integers, 1 .. 10 -- list of cosine similarities
                    # at that key rank

def dist_stats(dist, sim):
    global stats
    lis = stats.get(dist, None)
    if lis is None: 
        stats[dist] = [sim]
        return
    lis.append(sim)
    return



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


    for ss in wn.synsets(startWord):
        n,e,l = example(ss)
        if not e:
            print (ss,n,l)

    for distk in sorted(stats.keys()):
        distl = stats[distk]
        print(f'{distk} ({len(distl)} items) mean dist: {sum(distl)/len(distl)}')


def distFromCosN(cos):
    """
    computes the distance from the cosine, given that the embeddings were
    normalized.

    In this situation, the vectors have length 1, and the origin and the 
    two vector endpoints define a plane.  The vector endpoints lie on a circle
    in that plane with radius 1, thus the distance between them is a chord
    of the circle.

    If we draw a line from the origin to the center of the chord, it will
    meet with a right angle, dividing the angle at the origin exactly in two,
    so if we can find the sin(acos(cos)/2), the sine of half the angle between
    the two vectors, we can determine the half-length of the chord as 
    radius * sin(theta/2).

    We do so with a 'half-angle identity':

    sin(theta/2) = sqrt((1-cos(theta))/2)

    """
    sinHalf = math.sqrt((1-cos)/2) # half-angle identity from Wikipedia
    dist = 2*sinHalf  # since the radius of the circle is 1, no mult for that

    return dist

def distFromCosU(cos,nx, ny):
    """
    computes the Euclidean distance between two vectors, given the
    cosine between the two vectors and the vector norms.
    I made the calculation on 2 December 2026, but am not debugging it
    today, since I don't have a clear plan to use it soon.

    Note that the norms are easily available in gensim for "word" as
    norm_word = model.norms[model.key_to_index["word"]]

    The hash and table lookup should be quite a bit less computation
    than math.sqrt(vx.dot(vx)), but the latter might have fewer pagefaults.
    """
    dist = math.sqrt(yn**2 + nx**2 - 2*cos*ny*(ny + nx))
    return dist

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
            lneighbors = model.most_similar(nm)
            distances = []
            for j, (ln,cos) in enumerate(lneighbors):
                dist = distFromCosN(cos)
                distances.append((ln,dist))
                dist_stats(j,dist)

            neighbors.append((nm,st,distances))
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


def main1():
    """
    make a table relating rank to distance
    """
    reps = 100
    max_rank = 1200

    base = 1000    # I think most stop wors are more frequent than this
    totals = np.zeros(shape=max_rank, dtype=np.double)
    vector_size = model.vectors.shape[0]

    for i in range(reps):
        ix = random.randint(base,vector_size) 
        word = model.index_to_key[ix]
        neighbors = most_similar_by_word(word,topn=max_rank)
        for j, (_,cos) in enumerate(max_rank):
            totals[j] += distFromCosN(cos)

    totals = totals/reps
    i = 1
    while i<log2(max_rank):
        print(i, totals[i])




if __name__ == '__main__': main1()
