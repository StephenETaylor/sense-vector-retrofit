import math
import numpy as np

logrank=[]
logangle=[]
for i, lin in enumerate(open('tab.txt')):
    line = lin.strip().split()
    logrank.append(float(line[0]))
    logangle.append(math.log(float(line[1]),2))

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

print(f' ({slopef3}) "* (logrank - 2) + {logangle[2]}") = log angle')
