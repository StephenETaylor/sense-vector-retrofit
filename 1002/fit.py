"""
want to find a function to fit angle as a function of rank,
and vice versa.  I use angle = acos(cos similarity) because angles are additive.
That is, mean and stdev are meaningful for sets of angles, while 
the geometric interpretation of the mean of a set of cosines is less so.

A priori, it seems likely that doubling the angle 
should increase the volume by 2**299 if vectors are uniformly distributed.
So obviously they are not/

[between pi/4 and 3*pi/4,
d cos / d angle is near -1.  But it never gets any smaller than that.  near 0,
d cos/d angle is near 0.  But I think the volume that falls inside the 
angle should increase should increase exponentially with the angle.
Depending on the distribution of the vectors in the space,  the exponent
might be less than the dimension of the vectors; as indeed it seems to be.

Graphing log angle vs log rank seems to give a fairly straight line between
log_2 rank = 5 and log_2 rank = 17.  The standard deviation for small values
of rank is quite high.
"""
import math
import numpy as np

logrank=[]
logangle=[]
sigma = []

# read in the tab.txt file, written by exaxple.py:main2()
# this contains statistics for a particular English embedding.
# the file contains a table of
#  log_2(rank)   versus mean angle , stdev of angle
#  for a number of trials, currently 100 (randomly chosen words)
for i, lin in enumerate(open('tab.txt')):
    line = lin.strip().split()
    if line[0] != 'last':
        logrank.append(float(line[0]))
        logangle.append(math.log(float(line[1]),2))
        sigma.append(line[3])
    else:
        lastRank = float(line[1])
        lastAngle = float(line[2])
        lastlogAngle = math.log(lastAngle,2)

# print out the table 
prev0 = prev1 = None
for lr,la,sg in zip(logrank,logangle, sigma):
    print(f'{lr: 9.6f}', end =' ')

    print(f'{la: 9.6f}', end =' ')
    if prev1 is None:
        print(' -------', end = ' ')
        prev1 = la
    else:
        print(f'{la-prev1: 7.4f}',end = ' ')
        prev1 = la

    print(f'+/- {sg}')




lrank = np.array(logrank)
langle = np.array(logangle)

slopef3 = (langle[17]-langle[2])/(18-3)
def eq3(lr) :
    return slopef3*(lr-2)+langle[2]



handle = open('lra2.gnu','w')
for i,n in enumerate(logrank):
    m = logangle[i]
    l = eq3(n)
    print(n,m,l,l-m,  file = handle)

handle.close()

handle = open('lra3.gnu','w')
for i,n in enumerate(logrank):
    m = logangle[i]
    print(n,eq3(n),  file = handle)
handle.close()

print()
print(f' ({slopef3}) "* (logrank - 2) + {logangle[2]}") = log angle')
print()

def f(r):
    logang = ((r-2) * slopef3 + logangle[2])
    retval = 2** logang
    return retval

for i in range(1,19):
    print(i, f(i), f(i)-2**logangle[i-1], sigma[i-1])

print(lastAngle)
