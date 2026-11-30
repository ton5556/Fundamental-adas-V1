from .lane.detector import AdaptiveLaneDetector
from .adas.collision import CollisionEstimator
from .detection.yolo import YoloBackend
import cv2

class ADASPipeline:
    def __init__(self,model,conf,imgsz,lane_model=None,lane_classes=None):
        self.lane=AdaptiveLaneDetector(lane_model,lane_classes)
        self.detector=YoloBackend(model,conf,imgsz)
        self.collision=CollisionEstimator()
    def process(self,frame,dt):
        lane_img,lane,debug=self.lane.process(frame)
        dets=self.detector.detect(frame)
        state=self.collision.update(dets,lane,frame.shape,dt)
        out=lane_img.copy()
        for o in state["objects"]:
            x1,y1,x2,y2=o["box"]
            c=(0,0,255) if o["ttc"] is not None and o["ttc"]<3 and o["path"] else ((0,150,255) if o["path"] else (110,110,110))
            label=f'{o["label"]} ID:{o["id"]} {o["conf"]:.2f}'
            if o["ttc"] is not None: label+=f' TTC~{o["ttc"]:.1f}s'
            cv2.rectangle(out,(x1,y1),(x2,y2),c,2)
            cv2.putText(out,label,(x1,max(18,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.46,c,2)
        h,w=out.shape[:2]; cv2.rectangle(out,(8,8),(min(w-8,620),112),(18,18,18),-1)
        color=(0,0,255) if state["level"]=="DANGER" else ((0,180,255) if state["level"] in ("CAUTION","LIMITED") else (0,220,0))
        cv2.putText(out,state["message"],(18,34),cv2.FONT_HERSHEY_SIMPLEX,.62,color,2)
        cv2.putText(out,f'TARGET ID: {state["id"]} | TTC~{state["ttc"]:.1f}s' if state["ttc"] is not None else "TARGET: -- | TTC: --",(18,61),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        cv2.putText(out,f'{lane["status"]} | CONF: {lane["confidence"]:.2f} | {lane["method"]}',(18,88),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,0) if lane["confidence"]>=.45 else (0,180,255),1)
        cv2.putText(out,"AUTO-CAL: ADAPTIVE",(18,106),cv2.FONT_HERSHEY_SIMPLEX,.38,(180,220,255),1)
        return out,debug
    def close(self): self.detector.close()
