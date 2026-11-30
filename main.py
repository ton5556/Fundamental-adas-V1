import argparse, time, cv2
from adas_app.pipeline import ADASPipeline

def source_value(s):
    return int(s) if s.isdigit() else s

def main():
    p=argparse.ArgumentParser("ADAS Auto-Calibration v2")
    p.add_argument("--source",default="test2.mp4",help="Webcam index or MP4 path")
    p.add_argument("--model",default="yolov8n.pt")
    p.add_argument("--conf",type=float,default=.35)
    p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--lane-model",default="")
    p.add_argument("--lane-classes",default="")
    p.add_argument("--width",type=int,default=1280)
    p.add_argument("--height",type=int,default=720)
    p.add_argument("--save",default="")
    p.add_argument("--show-debug",action="store_true")
    a=p.parse_args()
    src=source_value(a.source)
    cap=cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src,int) else cv2.VideoCapture(src)
    if not cap.isOpened(): raise RuntimeError(f"Cannot open source: {a.source}")
    if isinstance(src,int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,a.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,a.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    classes=[int(x) for x in a.lane_classes.split(",") if x.strip()]
    app=ADASPipeline(a.model,a.conf,a.imgsz,a.lane_model or None,classes or None)
    writer=None; prev=time.perf_counter(); n=0
    media_fps=float(cap.get(cv2.CAP_PROP_FPS)) if isinstance(src,str) else 0.0
    media_dt=(1.0/media_fps) if media_fps and media_fps>1 else None
    print("[ADAS] Running. Press Q or ESC.")
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            now=time.perf_counter(); wall_dt=max(now-prev,1e-4); prev=now
            # For MP4, use the clip frame interval rather than the PC processing speed.
            dt=media_dt if media_dt is not None else wall_dt
            out,debug=app.process(frame,dt); n+=1
            cv2.putText(out,f"FPS: {1/dt:.1f}",(out.shape[1]-140,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,255),2)
            if a.save:
                if writer is None:
                    writer=cv2.VideoWriter(a.save,cv2.VideoWriter_fourcc(*"mp4v"),25,(out.shape[1],out.shape[0]))
                writer.write(out)
            cv2.imshow("ADAS Auto-Calibration v2",out)
            if a.show_debug: cv2.imshow("Lane Auto-Calibration Debug",debug)
            if cv2.waitKey(1)&0xff in (ord("q"),27): break
    finally:
        cap.release()
        if writer: writer.release()
        cv2.destroyAllWindows(); app.close()
        print(f"[ADAS] Stopped. Frames: {n}")

if __name__=="__main__": main()
