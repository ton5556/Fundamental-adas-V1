from collections import deque
import cv2, numpy as np

class AdaptiveLaneDetector:
    """Adaptive CV lane extraction; optional lane-specific segmentation model fusion."""
    def __init__(self,model_path=None,class_ids=None):
        self.left=deque(maxlen=7); self.right=deque(maxlen=7); self.width=None
        self.ai=None; self.class_ids=class_ids
        if model_path:
            from ultralytics import YOLO
            self.ai=YOLO(model_path)
    def ai_mask(self,frame):
        if self.ai is None: return None
        r=self.ai.predict(frame,imgsz=640,conf=.25,verbose=False)[0]
        if r.masks is None: return None
        masks=r.masks.data.cpu().numpy()
        if self.class_ids is not None and r.boxes is not None:
            ids=r.boxes.cls.cpu().numpy().astype(int)
            masks=np.asarray([m for m,c in zip(masks,ids) if c in self.class_ids])
            if len(masks)==0: return None
        return cv2.resize(np.max(masks,axis=0),(frame.shape[1],frame.shape[0]),interpolation=cv2.INTER_NEAREST)>.5
    @staticmethod
    def fit(points,yb,yt):
        if len(points)<2: return None
        try:
            xs=np.array([p[0] for p in points],np.float32); ys=np.array([p[1] for p in points],np.float32)
            a,b=np.polyfit(ys,xs,1)
            return (int(a*yb+b),yb,int(a*yt+b),yt)
        except (ValueError,np.linalg.LinAlgError): return None
    def process(self,frame):
        h,w=frame.shape[:2]; yt=int(.56*h); yb=int(.97*h)
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        road=hsv[int(.62*h):int(.94*h),int(.25*w):int(.75*w)]
        brightness=float(np.median(road[:,:,2])) if road.size else 100
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); roi=gray[yt:yb,int(.04*w):int(.96*w)]
        med=float(np.median(roi)) if roi.size else 100
        contrast=float(np.std(roi)) if roi.size else 0
        blur=float(cv2.Laplacian(roi,cv2.CV_64F).var()) if roi.size else 0
        edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),int(np.clip(.66*med,35,110)),int(np.clip(1.33*med,90,220)))
        white=cv2.inRange(hsv,np.array([0,0,int(np.clip(brightness+35,150,220))]),np.array([180,95,255]))
        yellow=cv2.inRange(hsv,np.array([12,45,70]),np.array([42,255,255]))
        color=cv2.Canny(cv2.bitwise_or(white,yellow),35,120)
        combined=cv2.bitwise_or(edges,color)
        mask=np.zeros((h,w),np.uint8)
        poly=np.array([[(int(.04*w),yb),(int(.38*w),yt),(int(.62*w),yt),(int(.96*w),yb)]],np.int32)
        cv2.fillPoly(mask,poly,255); roi_edges=cv2.bitwise_and(combined,mask)
        method="CV"
        ai=self.ai_mask(frame)
        if ai is not None:
            ai_edges=cv2.Canny(ai.astype(np.uint8)*255,30,90)
            roi_edges=cv2.bitwise_or(roi_edges,cv2.bitwise_and(ai_edges,mask)); method="AI+CV"
        lines=cv2.HoughLinesP(roi_edges,1,np.pi/180,max(25,int(.035*w)),minLineLength=max(25,int(.045*w)),maxLineGap=max(45,int(.07*w)))
        lp=[]; rp=[]
        if lines is not None:
            for line in lines:
                x1,y1,x2,y2=line.reshape(4); dy=y2-y1
                if abs(dy)<12: continue
                slope=(x2-x1)/float(dy); xm=(x1+x2)/2
                if -.1-1.15 < slope < -.12 and xm<w/2: lp += [(x1,y1),(x2,y2)]
                elif .12<slope<1.25 and xm>w/2: rp += [(x1,y1),(x2,y2)]
        l=self.fit(lp,yb,yt); r=self.fit(rp,yb,yt)
        if l and r:
            width=r[0]-l[0]
            if not .18*w<=width<=.92*w or l[0]>=r[0]: l=r=None
            else: self.width=width
        if l: self.left.append(np.array(l,float))
        if r: self.right.append(np.array(r,float))
        l=tuple(np.mean(self.left,axis=0).astype(int)) if self.left else None
        r=tuple(np.mean(self.right,axis=0).astype(int)) if self.right else None
        if l and not r and self.width:
            d=int(self.width); r=(l[0]+d,l[1],l[2]+int(.55*d),l[3])
        elif r and not l and self.width:
            d=int(self.width); l=(r[0]-d,r[1],r[2]-int(.55*d),r[3])
        out=frame.copy(); conf=0.; offset=None; status="LANE NOT AVAILABLE"
        if l: cv2.line(out,l[:2],l[2:],(0,220,0),5)
        if r: cv2.line(out,r[:2],r[2:],(0,220,0),5)
        if l and r:
            center=(l[0]+r[0])/2; offset=(w/2-center)/(w/2)
            conf=float(np.clip(.55*min(1,len(self.left)/3,len(self.right)/3)+.45*np.clip(contrast/45*.45+blur/180*.25+.3,0,1),0,1))
            status="LANE CENTERED"
            if offset>.16: status="LANE DEPARTURE: RIGHT"
            elif offset<-.16: status="LANE DEPARTURE: LEFT"
            cv2.line(out,(int(center),yb),(int((l[2]+r[2])/2),yt),(255,180,0),2)
        elif l or r: status="LANE PARTIAL"; conf=.25
        if conf<.35: status="LANE UNCERTAIN"
        debug=cv2.cvtColor(roi_edges,cv2.COLOR_GRAY2BGR)
        cv2.putText(debug,f"brightness:{brightness:.0f} contrast:{contrast:.0f} blur:{blur:.0f}",(10,24),0,.5,(255,255,255),1)
        return out,{"status":status,"confidence":conf,"left":(l[0],l[1]) if l else None,"right":(r[0],r[1]) if r else None,"method":method},debug
