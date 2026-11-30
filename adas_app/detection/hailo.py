"""Hailo adapter contract. Connect this to the user's working Hailo Apps pipeline on Pi OS."""
class HailoBackend:
    def __init__(self,*args,**kwargs):
        try: import hailo_platform
        except ImportError as e:
            raise RuntimeError("HailoRT is not installed here. Use YOLO on Windows.") from e
        raise NotImplementedError("Connect the working Hailo Apps HEF pipeline here.")
    def detect(self,frame): raise NotImplementedError
