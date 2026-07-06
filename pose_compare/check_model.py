# check_model.py
import onnxruntime as ort
import os
MODEL = os.path.join(os.path.dirname(__file__), "..", "checkpoints/bodypose3d/bodypose3dnet_performance.onnx")
sess = ort.InferenceSession(MODEL, providers=["CUDAExecutionProvider"])
for i in sess.get_inputs():
    print("입력:", i.name, i.shape, i.type)
for o in sess.get_outputs():
    print("출력:", o.name, o.shape, o.type)