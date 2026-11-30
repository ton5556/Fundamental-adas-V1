from collections import defaultdict,deque
import numpy as np

VEHICLES={"car","motorcycle","bus","truck"}

class CollisionEstimator:
    """Monocular bbox-expansion TTC heuristic; not metric ranging or certified FCW."""
    def __init__(self):
        self.history=defaultdict(lambda:deque(maxlen=8))
    @staticmethod
    def in_path(box,lane,w):
        cx=(box[0]+box[2])/2
        if lane["confidence"]>=.45 and lane["left"] and lane["right"]:
            left,right=lane["left"][0],lane["right"][0]; margin=(right-left)*.08
            return left-margin<=cx<=right+margin
        return .34*w<=cx<=.66*w
    def update(self,dets,lane,shape,dt):
        h,w=shape[:2]; objs=[]; candidates=[]
        for d in dets:
            if d["label"] not in VEHICLES: continue
            x1,y1,x2,y2=d["box"]; bh=max(1,y2-y1); tid=d["id"]
            path=self.in_path(d["box"],lane,w); ttc=None
            if tid>=0:
                hist=self.history[tid]; t=hist[-1][0]+dt if hist else dt
                hist.append((t,float(bh)))
                if len(hist)>=4:
                    slope=float(np.polyfit([p[0] for p in hist],[p[1] for p in hist],1)[0])
                    if slope>1: ttc=bh/slope
            o={"id":tid,"label":d["label"],"conf":d["conf"],"box":d["box"],"path":path,"ttc":ttc}
            objs.append(o)
            if path and ttc is not None and d["conf"]>=.35: candidates.append(o)
        if lane["confidence"]<.35:
            return {"level":"LIMITED","message":"FCW LIMITED: LANE UNCERTAIN","ttc":None,"id":None,"objects":objs}
        if not candidates:
            return {"level":"SAFE","message":"NO COLLISION WARNING","ttc":None,"id":None,"objects":objs}
        target=min(candidates,key=lambda x:x["ttc"])
        if target["ttc"]<=1.5: level,msg="DANGER","FORWARD COLLISION WARNING"
        elif target["ttc"]<=3.: level,msg="CAUTION","VEHICLE APPROACHING"
        else: level,msg="SAFE","VEHICLE TRACKED"
        return {"level":level,"message":msg,"ttc":target["ttc"],"id":target["id"],"objects":objs}
