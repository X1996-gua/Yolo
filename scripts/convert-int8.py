import os, random

# ========== 配置区 ==========
src_img_dir = r"C:/Users/HP/Desktop/YOLOv8/datasets/yumi_person/images/train"
src_lbl_dir = r"C:/Users/HP/Desktop/YOLOv8/datasets/yumi_person/labels/train"
out_wsl_txt = r"C:\Users\HP\Desktop\YOLOv8\ultralytics_yolov8-main\calib_wsl.txt"
sample_num = 500
seed = 42

# 分层配额：按每张图内最大目标框高度划分，quota 之和须等于 sample_num
# 远景小目标 / 中距离 / 近景大目标
strata = [
    ("small", 0.00, 0.08, 190),
    ("mid",   0.08, 0.15, 190),
    ("large", 0.15, 1.01, 120),
]
# ============================

random.seed(seed)


def max_box_height(label_path):
    """返回该图中所有标注框的最大归一化高度，无标注返回 None。"""
    if not os.path.exists(label_path):
        return None
    heights = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 5:
                heights.append(float(parts[3]))
    return max(heights) if heights else None


imgs = sorted(f for f in os.listdir(src_img_dir) if f.lower().endswith(".jpg"))

buckets = {name: [] for name, _, _, _ in strata}
skipped = 0
for name in imgs:
    h = max_box_height(os.path.join(src_lbl_dir, os.path.splitext(name)[0] + ".txt"))
    if h is None:
        skipped += 1
        continue
    for stratum_name, lo, hi, _ in strata:
        if lo <= h < hi:
            buckets[stratum_name].append(name)
            break

sampled = []
for stratum_name, lo, hi, quota in strata:
    pool = buckets[stratum_name]
    if len(pool) < quota:
        raise ValueError(
            "层 %s [%.2f, %.2f) 只有 %d 张，不够配额 %d"
            % (stratum_name, lo, hi, len(pool), quota)
        )
    picked = random.sample(pool, quota)
    sampled.extend(picked)
    print("层 %-6s [%.2f, %.2f)  候选 %5d  抽 %3d" % (stratum_name, lo, hi, len(pool), quota))

if len(sampled) != sample_num:
    raise ValueError("抽样总数 %d 与 sample_num %d 不一致" % (len(sampled), sample_num))

sampled.sort()

with open(out_wsl_txt, "w", encoding="utf-8") as f:
    for name in sampled:
        full_win_path = os.path.join(src_img_dir, name)
        # 转WSL路径
        s = full_win_path.replace("\\", "/")
        s = s.replace("C:/", "/mnt/c/")
        f.write(s + "\n")

print("跳过无标注图片：%d 张" % skipped)
print("校准集生成完成：%s（%d 张）" % (out_wsl_txt, len(sampled)))
