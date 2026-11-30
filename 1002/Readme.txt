This directory comprises work on extending the 1001 algorithm,
which attempts to find the relatedness of the lemmas of a synset by
means of the distance of the embeddings.  The original idea is that we can
find the nearest neighbor words of a synset from the neighbors (possibly
somewhat distant) of the synset lemmas.   The name of the algorithm,
in addition to its friendliness with Sheherazade, was based on the idea that 
the intersection of the thousand nearest neighbors of each lemma might
give a non-empty set, and that set would be the nearest neighbors of the 
synset.  Of course this idea is based on the mistaken assumption that the
nearest word embeddings to the synset embeddings would necessarily be related;
words with multiple synsets would have their embeddings adjusted in R^d to
a frequency weighted mean of the (hypothetical) embeddings of their
synsets.  Non-the-less, this same caveat applies to every list of related words,
so it doesn't seem fatal.

In order to get non-empty intersections, it proved necessary
to extend the neighborhoods far beyond 1001 neighbors.   This isn't difficult
to do; the algorithm is still cheap to run, because finding the nearest ten
neighbors is usually done by sorting the complete ranking of dot-products
between the center embedding and the whole embedding table.   But I didn't
implement a sort-merge of the sorted lists, instead relying on set-intersection
of sets of increasing size.  (This seems relatively sensible: an embedding with
2^18 words can represent a set of those words in 1024 bytes, and a 4096-byte
set can hold 2^20 words.  numpy arrays allow for rapid operations on these
sets, certainly compared to the original dot-products they are based on.)

However, the first non-empty intersections did not appear to be very exciting.

I didn't yet do a serious examination of the problem, but it is probably
related to the frequency of use of each lemma as the synset.

Since I've discovered a limited synset-frequency table, I could now
attempt to make use of it to decide how many neighbors to take from each
synonym-label in the synset.  For example if one of the synset-lemmas is used
for that synset only 5% of the time, we might expect to need ten times as
many neighbors from that word in order to compare to a different synset-lemma
which is used in the synset-sense 50% of the time. 


But it seems plausible that it is also possible to make the usage estimates
based on intersections-sizes.   Suppose we have four synonyms in the synset.
There are six comparisons between them, for any number of neighbors.
Suppose we choose ten neighbors, and find all six intersections are zero.
This doesn't let us rank the synomyms, but it lets us make a judgement about
the highest percentage of use of the second place synonym, assuming that the
(unknown) first place synonym uses the synset 100% of the time.

{
Since the default minimum frequency for a word in a word2vec embedding is 10,
the frequency of each word is at least 10 in the embedding corpus (of 
course the exact frequency in the embedding corpus is available at embedding 
time, and many word2vec embeddings are ordered by frequency, so assuming that
the frequencies follow Zipf's law, we can retrieve the relative frequencies as
rank/H_N, where N is the number of words in the embedding, and H_N is the
harmonic number of N, 
\[H_N = \sum_{i+1}^N 1/i \approx ln(N) + \gamma\]
(if we denote the size of the corpus by M, we can also estimate M, since the
Nth word, with estimated relative frequency N/H_N, has actual frequency 10,
and estimated probability 10/M. It also seems possible to estimate the number of
tokens in the corpus, making the assumption that the frequency of each token
follows Zipf's law, and that the probability of a token occurring is rank/H_M.
Then the rank of the least common token is found by solving 
\[ (M)(rank/H_M) = 1 \] for rank.

}

Returning to estimate the probability that the second-place synonym is  50% or less usage for the indicated synset:
  it might be useful to know:
	Are the embeddings uniformly distributed over the space that they occupy?
	(do they have a gaussian distribution?)
	    What is the apparent distribution of the coordinates?
	what is the average, std dev, of distance to nearest neighbor?

	what are stats to furthest neighbor, that is the diameter of occupied
	space?

	what about nearest/furthest neighbors in the various directions?
	    probably we could start with the nearest coordinate along the
	     300 axes,
	    but maybe we'd be more interested (at least for normalized
	     embeddings) in the cone (or rather, geodesic circle on the
	     (d-1) normalized hypersphere, formed by ignoring one dimension.)

	what is the relationship between distance and rank?
	    for example, for normalized embeddings, all other embeddings have
	    a Euclidean distance =< 2.

	what about cos similarity and rank?

It is tempting to get involved in answer all these, but first let's
figure out a need for at least one!

Maybe start by working out a concrete example, with real words.


