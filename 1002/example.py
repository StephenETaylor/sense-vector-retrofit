#!/usr/bin/env python3
"""
This is a piece of example code, which is more-or-less hardwired.
"""
import gensim.models as gm
import itertools as it
import math
from nltk.corpus import wordnet as wn
import numpy as np
import random
import sys
import time

startWord = 'table'
if len(sys.argv) > 2:
    embedding = sys.argv[2]
else:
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



def main0():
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
    global reps, s0, s1, s2

    reps = 100

    # titles of these dicts based on the items in the wikipedia
    # article Standard_deviation#Rapid_calculation_methods
    s0 = dict()
    s1 = dict()
    s2 = dict()
    
    max_rank = 1024
    for i in range(10):
        start_time = time.time()

        base = 1000    # I think most stop wors are more frequent than this
        tlength = math.floor(max_rank)
        totals = np.zeros(shape=tlength, dtype=np.double)
        totals2 = np.zeros(shape=tlength, dtype=np.double)
        vector_size = model.vectors.shape[0]

        for i in range(reps):
            ix = random.randint(base,vector_size) 
            word = model.index_to_key[ix]
            neighbors = model.similar_by_word(word,topn=max_rank)
            for j, (_,cos) in enumerate(neighbors):
                dfc = distFromCosN(cos)
                totals[j] += dfc
                totals2[j] += dfc * dfc

        
        #totals = totals/reps
        #totals2 = totals2/reps

        print(reps, max_rank, time.time()-start_time)
        print()

    #    i = 0
    #    print(1, stuff(0, totals[i], totals2[i]))
        i = 1
        while i <= max_rank:
            print(i, stuff(i-1, totals[i-1],  totals2[i-1]))
            i += i

        max_rank += max_rank

def sigma(mean, meansq):
    sigma2 = meansq - mean**2
    return math.sqrt(sigma2)

def stuff(i, tot, tot2):
    """
    keep track of S0, S1, S2 for each value of i
    S0 contains total number of times this value of i has been used, if any
    S1 contains sum of values for this value of i
    s2 contains sum of squares of values for this value of i

    return string containing:  i, mean, standard deviation
    """
    global reps, s0, s1, s2

    if i not in s0:
        S0 = reps
        S1 = tot
        S2 = tot2
    else:
        S0 = reps + s0[i]
        S1 = tot + s1[i]
        S2 = tot2 + s2[i]
    s0[i] = S0
    s1[i] = S1
    s2[i] = S2
    mean = S1 / S0
    meansq = S2 / S0
    stddev = sigma(mean, meansq)
    return f'{mean} +/- {stddev}'

    #print(i, stufftotals, '+/-', sigma(stufftotals, stufftotals2))

PLOT = False
def main2():
    """
    make a graph relating rank to angle.

    That is, plot (log of the) the angle (log(acos(V.dot(W)))
    between vector V and W, 
    versus (log rank-percentile) where rank-percentile is
    the fraction of the total vocabulary = rank/N,  
    and rank is one plus the number of vectors in the embedding closer   
    to V than W.

    In order to smooth the graph, we plot the average for multiple random 
    values of V.
    """
    global reps, s0, s1, s2

    reps = 100

    # titles of these dicts based on the items in the wikipedia
    # article Standard_deviation#Rapid_calculation_methods
    s0 = dict()
    s1 = dict()
    s2 = dict()
    
    vector_size = model.vectors.shape[0]

    # set up a normalized copy of model vectors
    model.fill_norms()
    narray = model.vectors / model.norms[:,np.newaxis]   #an array of normalized vectors for
    neighbors = np.ndarray(shape= vector_size, dtype = np.float32)

    mrl = math.floor(math.log(vector_size,2)) #largest power of two in output table
    max_rank = math.floor(2**mrl + 1)
    base = 1000    # I think most stop words are more frequent than this
                     # (assuming that model vectors sorted by frequency)
                     # ((weak assumption!) (word2vec sorts, gensim doesn't))
    tlength = mrl+1
    totals = np.zeros(shape=tlength, dtype=np.float64) #type is output of acos
    totals2 = np.zeros(shape=tlength, dtype=np.float64)


    for i in range(1):      #(10):
        start_time = time.time()

        for i in range(reps):
            ix = random.randint(base,vector_size) 
            wordix = model.index_to_key[ix]
            norm_vec = narray[ix]
            neighbors = narray @ norm_vec  # get cosines for all words
            neighbors.sort()   #sort cosines, so neighbors is arranged by rank

            #neighbors = model.similar_by_word(word,topn=max_rank)
            #for j, (_,cos) in enumerate(neighbors):
            j = 1
            k = 1
            while j <= tlength:
                cos = neighbors[-k-1]  # because largest cosines later in array 
                #dfc = distFromCosN(cos)
                dfc = math.acos(cos)  #instead of the chord length, the angle.
                totals[j-1] += dfc
                totals2[j-1] += dfc * dfc
                j += 1
                k += k

        
        totals = totals/reps 
        totals2 = totals2/reps

        print()
        print(reps, max_rank, time.time()-start_time)
        print()

        # want to get just a table
        if PLOT:
            import matplotlib.pyplot as plt

            NN = max_rank
            x = [i for i in range(19)]
            y = [math.log(totals[i],2) for i in x]
            fig,ax = plt.subplots()
            ax.plot(x,y)
            plt.savefig('foo.png')
            plt.show()

        else:

            fh = open('tab.txt','w')
            i = 1
            while i <= mrl:
                #print(i, stuff(i-1, totals[i-1],  totals2[i-1]))
                print(i, totals[i-1], '+/-', sigma(totals[i-1], totals2[i-1]))
                print(i, totals[i-1], '+/-', sigma(totals[i-1], totals2[i-1]),
                      file = fh)
                i += 1

            print('last', math.log(vector_size-1,2), math.acos(neighbors[0]))
            print('last', math.log(vector_size-1,2), math.acos(neighbors[0]),
                  file = fh)
            fh.close()



        #max_rank += max_rank


def main3():
    """
    how similar are the distributions of the 300 different  coordinates
    for my embedding?

    compute means and sigma**2 for each of them.

    """
    if model.vector_size != model.vectors.shape[1]:
        print ('my plans do not match my universe')

    means = np.zeros(shape=model.vector_size)
    sigmas = np.zeros(shape=model.vector_size)

    means = model.vectors.mean(axis=0)
    temp = model.vectors * model.vectors
    sigmas = temp.mean(axis=0)
    means2 = means * means
    sigmas += (-1) * means2
    sigmas = np.sqrt(sigmas)
    mins = model.vectors.min(axis=0)
    maxes = model.vectors.max(axis=0)
    
    
    print(f'Considering the {model.vector_size} coordinates for each '
    f'vector in {embedding}')
    print(f'\nvalues       max   (col)    mean        min   (col)')
    print(f'mins\t {mins.max(): .6f} ({np.argmax(mins)}) {mins.mean(): .6f}, {mins.min(): .6f} ({np.argmin(mins):3d})')
    print(f'maxes\t {maxes.max(): .6f} ({np.argmax(maxes):3d}) {maxes.mean(): .6f}, {maxes.min(): .6f} ({np.argmin(maxes):3d})')
    print(f'means\t {means.max(): .6f} ({np.argmax(means):3d}) {means.mean(): .6f}, {means.min(): .6f} ({np.argmin(means):3d})')
    print(f'sigmas\t {sigmas.max(): .6f} ({np.argmax(sigmas):3d}) {sigmas.mean(): .6f}, {sigmas.min(): .6f} ({np.argmin(sigmas):3d})')

    
NUMB = 10 # number of near neighbors to gather.
def main4(word=None):
    """
    a first attempt at cutting in.   accepts a word,  then attempts to work out
    'discounts' and weighted centroid for each synset.

    discount strategy: a synset lemma with only one synset has the greatest weight,
    since the synset embedding would be the same as the lemma embedding. 
       (However, the other synsets of the word will have pulled the embedding
       of the word away from this synset embedding; synsets also have weights,
       which depend on their usage frequency. On this first pass, I don't 
       try to determine the synset weightings, just their centroids.)
    In general, synset lemmas with more synsets should have smaller weighting
    for the synset embedding.  We expect that each lemma has a frequency with which
    it embraces this synset: as above, a lemma with only this synset uses
    it 100% of the time (under the very weak assumption that the Wordnet synset
    list is relatively complete, and at least includes the more common synsets
    of each word.)

    Plausibly, the n synsets of a lemma are used with the Zipf's law frequencies:
    1/sum, 1/(2*sum), 1/(3*sum),..  sum = 1+1/2+1/3... = H_n \approx log(n)+gamma.
    Of course, we don't know which frequency any multiple synset lemma is using,
    and a reasonable first guess is 1/n ... or maybe n/(2H_n).  

    For each of the m synsets of the starter word,
    We attempt to find a set of nearest neighbors for the synset.  Suppose there
    are n lemmas for the synset:
    1. If we had an exact synonym for the synset e.g.
        the lemma with no other synsets discussed above, the nearest neighbors 
        of the synset are identical with its nearest neighbors.
    2. There are some clues from wordnet.  Hypernyms, hyponyms, and antonyms 
        are likely to be close neighbors.  Wordnet has a bunch more relations,
        some of which the synset is likely to participate in, and those
        related words might be neighbors.
    3. If we consider any pair of synset lemmas, the nearest neighbors of
        the synset are obviously neighbors of both lemmas, although probably
        not particularly close ones.

    4. The embedding of a lemma is at the frequency-weighted centroid of its
        synsets, so that centroid is easily available in any word-embedding
        which includes the lemma.  If we assume that the lemma has k synsets,
        including the one we care about, the frequency of our special synset
        likely falls between 1/(kH_k) and 1/H_k, and the average of those
        possibilities is 1/k.

        4A) The nearest neighbors of a word usually fall within a cosine of 1/2
        from the word, (that is, the angle between the tenth-ranked neighbor and
        a word is usually about 60 degrees, or pi/3 radians.)

        4B) So for any lemma with k synsets, its "discount" on average for one  of
        them is 1/k: which means that to find the nearest neighbors of our special
        subset we might hope to find those ten neighbors within the nearest 
        k*10 neighbors of the lemma's word embedding.  Of course we might have 
        to search as far as 
        as 10*k*H_k, which is easy if we know what the nearest neighbor list is,
        but much harder if we don't have any idea.

        4C) Note that in 4B, and throughout this module, we use 'rank' as a 
        distance measure.   Based on statistics from *main2* we believe that 
        acos(x.y), the angle between vectors x and y measured in radians,
        is related directly to rank by an equation similar to
          acos(x.y) = .8228(rank/e**2)**(0.44)
        although there aren't enough statistics in the measurement to justify
        the given precisions.   

        4D) acos is also a usable distance measure; if l_1 has a likely neighbor at
        acos = \theta, and we want to rank it with respect to l_2, then the 
        candidate neighbor must be within (acos(l_1 . l_2) + \theta).

        4E) So: if we start with lemmas with the smallest number of synsets, that's
        good, and if we start with lemmas which are close together, that's good...
        and it would be nice to have a figure of merit which combined the two...

    """

    # get a word
    if word is not None:
        # must be the monosemous_lemma code.  so return after the
        #   first set of measures
        TERSE = True
    else:
        TERSE = False
        word = input('gimme a word or a newline: ')
        if word == '\n': 
            word = start_word  # was 'table' last I looked.

    model.fill_norms()
    narray = model.vectors / model.norms[:,np.newaxis]   #an array of normalized vectors for
                                           # use below

    vectors = dict()
    for syn in wn.synsets(word):
        llist = syn.lemmas()
        llist = [lemma._name for lemma in llist if lemma._name in model]
        cllist = [(len(wn.synsets(lemma)),lemma) for lemma in llist]
        cdlist = []
        truelist = None
        for i,(c,l) in enumerate(cllist):
            for j,(d,m) in enumerate(it.islice(cllist,i+1,10000)): 
                if l == m:
                    print('oops')
                    pass
                ij = i+1+j
                if c <= d:
                    c1, l1, d1, m1 = c , l , d , m
                else:
                    c1, l1, d1, m1 = d, m, c, l

                if truelist is None and c1 == 1:
                    truelist = model.most_similar(l1,topn=NUMB)
                    trueset = {n[0] for n in truelist}
                    truelemma = l1
                    vectors[syn.name] = model[l1]

                cos = model.similarity(l,m) #was cos_similarity()
                cdlist.append((cos,c1,d1,l1,m1))

        cdlist.sort()
        candidate_nearest = dict()
        
        if truelist is not None:
            # this code may not get exercised for awhile...
            # I hope to use it to test assumptions.
            # at the moment it does H_{len(llemma)} test insteat of len(llemma)
            errstrings = []
            for (cos,c,d,l,m) in cdlist:
                    
                precision = 10000
                for ml in (l,m):
                    if ml != truelemma:
                        trueangles = dict()
                        for t in truelist:
                            trueangles[int(precision *
                                (math.acos(similarity(ml,t[0]))))] = t[0]
                        mxtrue = max(trueangles.keys())
                        mxrank = angleToRank(mxtrue/precision)
                        mntrue = min(trueangles.keys())
                        print(mxrank, (cos,c,d,l,m), ml, cosToRank(cos), trueangles[mxtrue],angleToRank(mntrue/precision))
                if TERSE:
                    continue  #skip following code for now...

                for ldiscount in ('min','avg', 'worst'):
                    e_rank_l = estimate_rank(c, cos, l, ldiscount,NUMB) 
                    lset = set()
                    for neighbor in model.most_similar(l, topn=e_rank_l):
                        lset.add(neighbor[0])
                        l_max_cos = neighbor[1]

                    missing = len(trueset - lset)
                    if missing > 0:
                            print(f'Missing {(missing)}' 
                            f' elements of  for {(c, cos, l, ldiscount,NUMB)}'
                            f' rank estimate {e_rank_l}')

                    for mdiscount in ('min','avg', 'worst'):
                        e_rank_m = estimate_rank(d, cos, m, mdiscount,NUMB) 
                        mset = set()
                        for neighbor in model.most_similar(d, topn = e_rank_m):
                            mset.add(neighbor[0])
                        missed = trueset - mset
                        if len(missed)!= 0:
                            errstrings.append(f'Missing {len(missed)}' 
                            f' elements of  for {(d, cos, m, mdiscount,NUMB)}'
                            f' rank estimate {e_rank_m}')
                    for e in errstrings:
                        print(e)


        else:  # else if truelist is None:
          for (cos,c,d,l,m) in cdlist:

            sl = set()
            sm = set()
            #possibly adjust neighbor count to allow for distance apart.
            #if cos is zero, we can use cos(pi/3), corresponding to 10 neighbors
            # cos >0 we can use angle of acos(cos)+pi/3
            # then we can use corresponding ranks to indicate how many neighbors
            # to retrieve.  (as an optimization, we don't need the rank if
            # we do the nearest neighbor search by hand; we can just stop
            # when we reach the appropriate cosine)
            cos_radius = cosadd(cos, 0.5)  #cos between l and m, plus cos(pi/3)
            larray = model[l] @ narray
            iarray = argsort(larray)
            index = 0
            while larray[iarray[index]] > cos_radius:
                key = index_to_key[iarray[index]]
                votes = candidate_nearest.get(key,0)
                candidate_nearest[key] = votes-1  #use negative votes, so
                                                  # a regular sort returns 
                                                  # largest first

        #after the loop
        if truelist is not None: 
            print (f'Found vector for synset {syn.name()} using {truelemma}')
            continue  # we've found the vector for this synset 

        # check out the candidate_nearest lists for highest votes
        # (an optimization here would use a vector_size vote array
        # instead of a dict...)

        for i,(w,v) in enumerate(sorted(candidate_nearest.items(),key=lambda x:x[1])):
            print(w,v)
            if i>20: break
            
            
def similarity(ml,t):
    # check for accuracy problems caused by float32 vs float64
    val = model.similarity(ml,t)
    if val > 1.0:
        return 1.0
    if val < -1.0:
        return -1.0
    else: return val


def estimate_rank(c, cos, l, disc, n):
    """
    make an estimate of the rank which is adequate to retrieve the top n neighbors
    assuming that the lemma l has c synsets, for indicated caution.
    """
    #scos = "%7.5"%cos

    if disc == 'min':
        return c*n
    elif disc == 'avg':
        # estimate the rank needed to reach a word with cos-similarity cos
        # using the rough statistics worked out with main2:
        # rank = (acos(cos)/.8228)**2.27
        rank = cosToRank(cos)
        return rank
    elif disc == 'worst':
        #consider that the wordset might be on the other side of the near lemma
        twoc = cosadd(cos,cos)
        rank = cosToRank(twoc)
        return rank
                                                               
def cosToRank(cos):
    #rank = (math.acos(cos)/.8228)**2.27
    rank = angleToRank(math.acos(cos))
    return math.ceil(rank)
                  
#this pair of functions built from fit.py output 15 Dec 2026
def rankToAngle(rank):
    if rank == 0:
        return 0  # zero rank implies a zero angle
    logrank = math.log(rank,2)
    logangle = 0.043269*(logrank -2) + 0.111216
    angle = 2**logangle
    return angle

#inverse of rankToAngle()
def angleToRank(angle):
    if angle == 0:
        return 0 # zero angle implies zero rank

    logangle = math.log(angle,2)
    logrank = 2+(logangle+0.111216)/0.043269
    rank = int(2**logrank)
    return rank

def cosadd(cosa,cosb):
    """
    cos (a+b) = (cos a)*(cos b) - (sin a)*(sin b)
    """
    cosa2 = cosa*cosa
    cosb2 = cosb*cosb
    # compute (sin a)*(sin b) = sqrt((1-cosa**2)*(1-cosb**2))
    s = math.sqrt(1 - cosa2 - cosb2 + cosa2*cosb2)
    return  cosa*cosb - s

def main5():
    """
    Search for an example of a synset with a lemma having only one synset.

    """
    from nltk.corpus import wordnet as wn
    output_file = 'monosemous_lemmas.txt'

    word_count = synset_count = monosem_count = 0


    print_number=15

    fh = open(output_file,'w')
    for w in wn.words():
        word_count += 1
        for synset in wn.synsets(w):
            synset_count += 1
            for lemma in synset.lemmas():
                if lemma._name in model and lemma._name != w:
                    ls = wn.synsets(lemma._name)
                    if len(ls) == 1:
                        # we found one!
                        monosem_count += 1
                        if print_number > 0:
                            print(f'lemma "{lemma._name}" has one synset, {ls[0]}. It '
                              f' is one of the lemmas of synset {synset}, '
                              f'a synset of word "{w}"')
                        print(lemma._name, file=fh)
                        print_number += -1
    print()
    print(f' words: {word_count} synsets: {synset_count} monosems: {monosem_count}')


def main6():
    """
    This is intended to call main4 with a parameter lemma taken from
    the monosemous_lemmas file.
    """
    for i,lin in zip(range(200),open('monosemous_lemmas.txt')):
        word = lin.strip()
        main4(word)   #main4 does a bunch of printing.


if __name__ == '__main__':
    default = main4
    if len(sys.argv) < 1:
        default()

    else:
    # use argument to choose function
        functions = [main0, main1, main2, main3, main4, main5, main6] #, main7, main8]
        arg = sys.argv[1]
        try:
            a = int(arg)
            function = (functions[a])
             
        except Exception as oops:
            default()
            exit()

        function()
            
