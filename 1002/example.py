"""
This is a piece of example code, which is more-or-less hardwired.
"""
import numpy as np
import gensim.models as gm
from nltk.corpus import wordnet as wn

startWord = 'table'
embedding = '../spring26/additive/English12/model.bin'

model = None  # but global...



def main():

    wl = []
    for ss in wn.synsets('table'):
        wl.append(ss)
        
        for lemma in ss.lemmas():
            lname = lemma.name()
            wl.append(lname)
            wl.append(len(wn.synsets(lname)))

    print(wl)

    print('a classier scaffold would choose an example and continue.  I chose!')
    s = 'table.v02'
    print ('doing ', s)

    model = gm.KeyedVectors.load_word2vec_format(embedding, binary = True)

    example(v)

def example(ss):
    synset_obj = wn.Synset(ss)
    lemmas = synset_obj.lemmas()
    neighbors = []
    for i in lemmas:
        neighbors.append(model.get_neighbors(10))


if __name__ == '__main__': main()
