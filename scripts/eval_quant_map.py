import os, sys, glob, numpy as np, cv2
import onnxruntime as ort
from rknn.api import RKNN

sys.path.append("/mnt/c/Users/HP/Desktop/YOLOv8/rknn_model_zoo/examples/yolov8/python")
import yolov8 as y8

ONNX = "/mnt/c/Users/HP/Desktop/YOLOv8/ultralytics_yolov8-main/ultralytics/best.onnx"
TXT = "/mnt/c/Users/HP/Desktop/YOLOv8/ultralytics_yolov8-main/calib_wsl.txt"
TEST_IMG = "/mnt/c/Users/HP/Desktop/YOLOv8/datasets/yumi_person/images/test"
TEST_LBL = "/mnt/c/Users/HP/Desktop/YOLOv8/datasets/yumi_person/labels/test"
SIZE = 640
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0

y8.OBJ_THRESH = 0.001
y8.NMS_THRESH = 0.65


def letterbox(path, pad=114):
    img = cv2.imread(path)
    h, w = img.shape[:2]
    r = min(SIZE / h, SIZE / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    im = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (SIZE - nw) / 2, (SIZE - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad, pad, pad))
    # 与官方 demo 一致：两个分支都喂 RGB
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return im, (r, dw, dh, w, h)


def load_gt(p):
    stem = os.path.splitext(os.path.basename(p))[0]
    lp = os.path.join(TEST_LBL, stem + ".txt")
    if not os.path.exists(lp):
        return np.zeros((0, 4), np.float32)
    img = cv2.imread(p)
    H, W = img.shape[:2]
    out = []
    for line in open(lp):
        q = line.split()
        if len(q) != 5:
            continue
        cx, cy, bw, bh = map(float, q[1:])
        out.append([(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H])
    return np.array(out, np.float32).reshape(-1, 4)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(br - tl, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def evaluate(preds, gts, iou_ths=np.arange(0.5, 1.0, 0.05)):
    """preds[i] = (boxes Nx4, scores N)；gts[i] = boxes Mx4
    返回 (mAP50, mAP50-95)"""
    n_gt = sum(len(g) for g in gts)
    scores = np.concatenate([p[1] for p in preds if len(p[1])]) if any(len(p[1]) for p in preds) else np.array([])
    if len(scores) == 0 or n_gt == 0:
        return 0.0, 0.0
    # 扁平化预测，并记录所属图像
    img_idx = np.concatenate([np.full(len(p[1]), i, np.int32) for i, p in enumerate(preds) if len(p[1])])
    boxes = np.concatenate([p[0] for p in preds if len(p[1])])
    order = np.argsort(-scores)
    img_idx, boxes, scores = img_idx[order], boxes[order], scores[order]

    # 预计算每个预测与所属图所有 GT 的 IoU
    ious_per = []
    for i in range(len(boxes)):
        g = gts[img_idx[i]]
        ious_per.append(iou_matrix(boxes[i:i + 1], g)[0] if len(g) else np.zeros(0, np.float32))

    aps = []
    for th in iou_ths:
        matched = [np.zeros(len(g), bool) for g in gts]
        tp = np.zeros(len(boxes), bool)
        for i in range(len(boxes)):
            io = ious_per[i]
            if len(io) == 0:
                continue
            gi = int(np.argmax(io))
            if io[gi] >= th and not matched[img_idx[i]][gi]:
                matched[img_idx[i]][gi] = True
                tp[i] = True
        ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
        rec = ctp / n_gt
        prec = ctp / np.maximum(ctp + cfp, 1)
        # 101 点插值（COCO 风格）
        ap = 0.0
        for rr in np.linspace(0, 1, 101):
            pmax = prec[rec >= rr].max() if np.any(rec >= rr) else 0.0
            ap += pmax / 101.0
        aps.append(ap)
    return aps[0], float(np.mean(aps))


imgs = sorted(glob.glob(os.path.join(TEST_IMG, "*.jpg")))
if LIMIT:
    imgs = imgs[:LIMIT]

sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name

rk = RKNN(verbose=False)
rk.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588")
assert rk.load_onnx(model=ONNX) == 0
assert rk.build(do_quantization=True, dataset=TXT) == 0
assert rk.init_runtime(target=None) == 0

preds_o, preds_r, gts = [], [], []
for n, p in enumerate(imgs):
    canvas, (r, dw, dh, W, H) = letterbox(p)
    x = np.transpose(canvas, (2, 0, 1))[None].astype(np.float32) / 255.0
    oa = sess.run(None, {iname: x})
    ob = rk.inference(inputs=[canvas[None]], data_format="nhwc")

    for out, store in ((oa, preds_o), (ob, preds_r)):
        b, c, s = y8.post_process(out)
        if b is None:
            store.append((np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)))
        else:
            bb = b.copy().astype(np.float32)
            bb[:, [0, 2]] = (bb[:, [0, 2]] - dw) / r
            bb[:, [1, 3]] = (bb[:, [1, 3]] - dh) / r
            store.append((bb, s.astype(np.float32)))
    gts.append(load_gt(p))
    if (n + 1) % 100 == 0:
        print("  %d/%d" % (n + 1, len(imgs)), flush=True)

rk.release()

print("\n=== test 集量化前后 mAP（%d 张，GT %d 框） ===" % (len(imgs), sum(len(g) for g in gts)))
a50, a = evaluate(preds_o, gts)
b50, b = evaluate(preds_r, gts)
print("ONNX(fp32)  mAP50=%.4f  mAP50-95=%.4f" % (a50, a))
print("RKNN(int8)  mAP50=%.4f  mAP50-95=%.4f" % (b50, b))
print("掉点        mAP50=%+.4f  mAP50-95=%+.4f" % (b50 - a50, b - a))
