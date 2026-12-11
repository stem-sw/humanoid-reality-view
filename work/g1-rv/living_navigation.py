"""Plan pelvis-center paths in metres on the known living-room floor."""
import heapq
import math

# Conservative footprints include drawers, toy overhangs and the full cart lane.
FLOOR = (2.55, -1.4, 9.45, 4.04)
MARGIN = .36
FIXTURES = [
    ("TV장", (2.55,.49,3.16,2.61)), ("협탁", (4.68,3.27,5.23,3.89)),
    ("소파", (5.26,3.23,7.50,3.94)), ("조명", (7.49,3.42,7.89,3.82)),
    ("테이블", (5.69,2.04,6.41,2.76)), ("장난감", (7.12,1.14,7.75,1.84)),
    ("카트 통로", (4.17,.39,6.40,.85)),
]

def expand(rect, pad):
    x,y,u,v=rect
    return x-pad,y-pad,u+pad,v+pad

LIMITS=expand(FLOOR,-MARGIN)
BLOCKS=[expand(rect,MARGIN) for _,rect in FIXTURES]

def inside(p,rect):
    return rect[0]<=p[0]<=rect[2] and rect[1]<=p[1]<=rect[3]

def walkable(p):
    return inside(p,LIMITS) and not any(inside(p,r) for r in BLOCKS)

def clear(a,b):
    # Intersect the finite segment with the two axis intervals of each obstacle.
    for rect in BLOCKS:
        lo,hi=0.,1.
        for axis in (0,1):
            delta=b[axis]-a[axis]
            if abs(delta)<1e-10:
                if not rect[axis]<=a[axis]<=rect[axis+2]:break
            else:
                t1=(rect[axis]-a[axis])/delta
                t2=(rect[axis+2]-a[axis])/delta
                lo=max(lo,min(t1,t2));hi=min(hi,max(t1,t2))
                if lo>hi:break
        else:return False
    return True

def plan(start,goal):
    if not walkable(goal):raise ValueError("가구와 카트 통로에서 떨어진 밝은 바닥을 선택해 줘.")
    if not walkable(start):raise ValueError("현재 위치에서 경로를 찾을 수 없어. 처음으로를 눌러 줘.")
    if clear(start,goal):return [goal]
    nodes=[start,goal]
    for rect in BLOCKS:
        x,y,u,v=expand(rect,.07)
        nodes.extend(p for p in [(x,y),(x,v),(u,y),(u,v)] if walkable(p))
    frontier=[(0.,0)]
    costs={0:0.};parent={}
    while frontier:
        cost,i=heapq.heappop(frontier)
        if i==1:
            route=[]
            while i:
                route.append(nodes[i]);i=parent[i]
            return route[::-1]
        if cost!=costs[i]:continue
        for j,p in enumerate(nodes):
            c=cost+math.dist(nodes[i],p)
            if c<costs.get(j,math.inf) and clear(nodes[i],p):
                costs[j]=c;parent[j]=i;heapq.heappush(frontier,(c,j))
    raise ValueError("선택한 지점까지 연결된 보행 경로가 없어.")
