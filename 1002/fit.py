import math
import numpy as np

logrank=[]
logangle=[]
sigma = []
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

prev0 = prev1 = None
for lr,la,sg in zip(logrank,logangle, sigma):
    print(lr, end =' ')
    prev0 = lr

    print(la, end =' ')
    if prev1 is None:
        print(' -------', end = ' ')
        prev1 = la
    else:
        print(f'{la-prev0: 6.4f}',end = ' ')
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
    logang = ((math.log(r)-2) * slopef3 + logangle[2])
    retval = 2** logang
    return retval

for i in range(1,19):
    print(i, f(i), f(i)-2**logangle[i-1], sigma[i-1])

print(lastAngle)
