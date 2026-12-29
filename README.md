# Yolo — 玉米地行人检测（YOLOv8 → RK3588 NPU）

基于 [airockchip/ultralytics_yolov8](https://github.com/airockchip/ultralytics_yolov8) 改造版训练的玉米地行人检测模型，导出 ONNX 后量化为 RKNN，目标部署在瑞芯微 RK3588。

## 数据集

`datasets/yumi_person/` —— 单类别 `person`

| 划分 | 图片数 | 标注框数 |
|---|---|---|
| train | 5991 | 8310 |
| val | 1712 | — |
| test | 863 | 1038 |

图像统一为 1920×1080，单机位多光照场景采样。标注框尺寸分布：61% 的框归一化高度 < 0.10（远景小目标为主）。

## 训练

`ultralytics/train.py`

- 模型：yolov8n.pt（COCO 预训练）
- 640×640，batch 16，CPU 训练，100 epoch（patience=10，实际 56 轮早停）
- mosaic 0.8 / mixup 0.1 / degrees 5.0 / close_mosaic 10

**验证集结果（第 56 epoch）**

| P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0.931 | 0.890 | 0.957 | 0.758 |

**test 集结果**

| 指标 | 数值 |
|---|---|
| P | 0.899 |
| R | 0.921 |
| mAP@0.5 | 0.946 |
| mAP@0.5:0.95 | 0.689 |
| 最佳 F1 | 0.910 @ conf≈0.42 |

val→test 的 mAP@0.5 只降 1.1 个点，但 mAP@0.5:0.95 降 6.9 个点。说明召回稳定，退化集中在**框的定位精度**，与远景/侧身/遮挡目标的回归难度一致。

## RKNN 量化

`scripts/convert-int8.py` —— 生成量化校准集

分层抽样 500 张（按每张图最大框高度）：

| 分层 | 框高范围 | 候选池 | 抽取 |
|---|---|---|---|
| 远景小目标 | < 0.08 | 2519 | 190 |
| 中距离 | 0.08–0.15 | 2539 | 190 |
| 近景大目标 | ≥ 0.15 | 933 | 120 |

大目标层数量少（仅占 16%），故意提高权重到 24%，避免大目标的激活范围在量化时被裁掉。

`rknn_model_zoo_patch/convert.py` —— 转换脚本（相对官方的唯一改动是 `DATASET_PATH`）

```bash
cd /mnt/c/Users/HP/Desktop/YOLOv8/rknn_model_zoo/examples/yolov8/python
~/miniconda3/envs/rknn/bin/python convert.py \
  /mnt/c/Users/HP/Desktop/YOLOv8/ultralytics_yolov8-main/ultralytics/best.onnx \
  rk3588 i8 <输出路径>.rknn
```

产物：3.87 MB，RKNN Toolkit2 2.3.2，INT8 对称量化。

## 量化前后精度

`scripts/eval_quant_map.py` —— 在 test 集全量 863 张上对比

| 模型 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|
| ONNX (fp32) | 0.9313 | 0.6765 |
| **RKNN (int8)** | **0.9277** | **0.6700** |
| 掉点 | -0.36% | -0.65% |

量化损失可忽略。分层校准集避免了小目标 activation 被裁。

### 验证时踩过的坑

首次对比得到 -25.8% 的巨大掉点，排查后发现是**评估脚本自己的 bug**：ONNX 分支传 RGB、RKNN 分支传 BGR，通道错位。统一为 RGB 后掉点回落到 0.36%。

结论：`rknn.config(mean_values=[[0,0,0]], std_values=[[255,255,255]])` **只做归一化，不做通道转换**。板端必须先把 BGR 转 RGB，再以 NHWC uint8 送入。

## 部署注意

1. **输入**：NHWC、uint8、RGB、letterbox pad 用 114
2. **输出**：9 个 tensor（3 尺度 × [box64, cls1, conf_sum1]），默认 int8；需要 float 就设 `outputs[i].want_float = true`
3. **后处理**：DFL 和 NMS 在 CPU 跑，直接复用 `rknn_model_zoo/examples/yolov8/cpp/postprocess.cc`
4. **置信度阈值**：建议从 0.42 起调（test 集最佳 F1 点），量化后需在板端实拍样本上重扫
5. **Python demo**：`yolov8.py` 中 `IMG_SIZE` 必须与实际模型输入一致，这行同时控制 letterbox 和 stride 计算

## 目录结构

```
datasets/yumi_person/data.yaml    数据集配置
scripts/convert-int8.py           分层抽样生成校准集
scripts/eval_quant_map.py         ONNX/RKNN 量化精度对比
rknn_model_zoo_patch/convert.py   RKNN 转换脚本（打官方仓库用）
ultralytics/train.py              训练入口
```

## 模型改造说明

基于 [airockchip](https://github.com/airockchip/ultralytics_yolov8) 版（commit `0b0bc56`），相对官方 ultralytics 的差异：

- 移除模型内部 DFL 与后处理结构（对量化不友好，且 DFL 在 NPU 上性能差）
- 新增置信度总和输出分支，便于 CPU 侧用阈值快速筛候选框

因此 ONNX 输出为 9 个 tensor，需要配套的 model zoo 后处理代码，不能直接用官方 ultralytics 的 predict。

## 代码更新流程

### 为什么本地推不上去

`YOLOv8/` 已 `git init` 并关联 `origin`，但 **WSL 到 GitHub 的 HTTPS 连接不稳定，`git push` / `git fetch` 会失败**：

```
fatal: unable to access '...': GnuTLS recv error (-110): The TLS connection was non-properly terminated.
fatal: Failed to connect to github.com port 443 after 135195 ms: Could not connect to server
```

`gh auth login` 的浏览器 OAuth 流程同样走不通：WSL 无图形环境，浏览器无法自动唤起；手动打开设备授权页可以完成登录，但登录后仍会被上面的网络问题挡住。

**结论：更新统一走 GitHub API 推送，不依赖本地 git 网络。**

### 实际操作

通知更新后，按这个顺序走：

1. `git status --short` 检查本地改动
2. `git diff` 展示具体变更，确认无误
3. 通过 GitHub API 推送文件
4. 本地 `git commit` 留档

### 已知副作用

远程提交由 API 创建、本地提交由 git 创建，两边 **SHA 不同但内容等价**。表现为：

- 本地 `git log` 与远程 `git log` 历史对不上
- 本地 `git fetch` 因网络失败，无法自动对齐
- 本地 `git status` 仍然干净，文件内容正确

不要去用 `git update-ref` 强行同步到远程 SHA——那个 commit 对象本地不存在，会报 `nonexistent object`。保持两边各自记录即可。

### 环境备忘

| 项 | 说明 |
|---|---|
| git 位置 | 仅在 WSL 内，Windows 端未安装（`git` 不在 PATH） |
| WSL 用户 | `xsw`，项目在 `/mnt/c/Users/HP/Desktop/YOLOv8` |
| HOME 陷阱 | 通过 `wsl -e` 调用时 `HOME` 会被污染成 `C:UsersHP`，git/gh 找不到配置。需显式 `export HOME=/home/xsw` |
| `core.filemode` | 已设为 `false`，避免 WSL/Windows 权限位差异造成大量假改动 |
| rknn 环境 | `~/miniconda3/envs/rknn/bin/python`（Python 3.8.20 + cv2 5.1.0 + rknn 2.3.2） |
