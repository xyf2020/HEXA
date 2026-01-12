import random

efSearch = [20,30,40,50,75,100,150,200,300]
glook=[2,3,4,7,10,13,15]
reachLimit=[1,2,4,6,8,10]

m=70
K=10

res = []
for x in efSearch:
    for y in glook:
        for z in reachLimit:
            res.append((x,y,z))
random.shuffle(res)
res = res[:m]
res.sort()
for x in res:
    print(f"--triple {K},{x[0]},{x[1]},{x[2]} \\")