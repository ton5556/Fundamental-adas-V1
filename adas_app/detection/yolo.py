from ultralytics import YOLO

class YoloBackend:
    def __init__(self,path,conf,imgsz):
        self.model=YOLO(path); self.conf=conf; self.imgsz=imgsz
    def detect(self,frame):
        r=self.model.track(frame,persist=True,tracker="bytetrack.yaml",conf=self.conf,imgsz=self.imgsz,verbose=False)[0]
        out=[]
        if r.boxes is None: return out
        ids=r.boxes.id
        for i,b in enumerate(r.boxes):
            cid=int(b.cls[0].item())
            out.append({"id":int(ids[i].item()) if ids is not None else -1,
                        "label":str(self.model.names.get(cid,cid)).lower(),
                        "conf":float(b.conf[0].item()),
                        "box":tuple(int(v) for v in b.xyxy[0].tolist())})
        return out
    def close(self): pass
