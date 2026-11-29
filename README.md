# 智能分拣视觉系统（Orange Pi 5 Pro · LLM 版）

浙江省大学生工程实践与创新能力大赛 · 智能分拣赛项的视觉方案。
**2026-11-29 封存：比赛已结束，代码冻结，不再维护。**

- 唯一入口：`main_push_llm.py`（视觉大模型为主，NPU 上的 YOLO 仅作回落）
- 六路相机：托盘广角 1 路 + 识别区五路固定机位（①②斜上、③正下、④侧视、⑤镜面）
- 对外只有一个串口：`a` / `c` / `v` → 数字 1~6 或 0、查栏 5 位、`f`
- 显示屏：序号 / 货物名称 / 图片 / 分拣成功总数量

---

## 1. 硬件与系统

| 项 | 值 |
|---|---|
| 板子 | Orange Pi 5 Pro（RK3588），Ubuntu 22.04，主机名 `orangepi5pro` |
| 项目目录 | `~/WaveRider_GongChuang_Vision`（仓库名 `GongChuang_Advanced`，历史遗留差异） |
| Python | miniconda 环境 `llm`（Python 3.10.20） |
| NPU | rknn-toolkit-lite2 2.3.2，NPU 驱动 0.9.6 |
| 串口 | `/dev/ttyS0`，115200 8N1，3.3V TTL，必须共地 |
| 相机 | 1 路托盘广角（1280x960）+ 5 路识别区（1280x720），全部 UVC |
| 显示 | HDMI，1080p 为主；800x480 下表头会被标题压住（已知） |

### 相机别名

按 **USB 物理口**（`ID_PATH`）绑定，不用 by-id（多台相机假序列号相同）。
规则文件：`deploy/70-wave-cameras.rules`，安装后在 `/dev/wave/` 下生成 `cam_pallet` + `cam_detect_1..5`。

带宽约束：**每条 480M 总线最多 2 路 MJPG**，多一路就 `STREAMON` 失败。最终分布：

```
Bus03 fc880000   ①(1.3) + ③(1.4)                       2 路
Bus05 xhci       托盘(1.4) + ②(1.3)                     2 路
Bus01 fc800000   ④(1.1，直插) + 拓展坞→⑤(1.2.2)        2 路
```

> 2026-11-26 现场把 ④/⑤ 的两个上游口对调过（相机没换，⑤ 仍在拓展坞后），
> 规则已按实测 `ID_PATH` 更新。换线后必须重跑：
> `udevadm info -q property -n /dev/videoN | grep ID_PATH`，改规则 → `udevadm control --reload-rules` → `--action=add`。

---

## 2. 流水线

```
电控 a ──► 识别区 5 路各取 1 帧 ──► 裁剪（full，长边 768；⑤ 只取上 60%）
        ──► GPT-6.2-astra 五视角分类（颜色 / 形状 / 贴纸）
        ──► 词表校验 + 形状记忆 + 归类（首次出现分配 1~6，每盒上限 4 件）
        ──► 串口回 1~6 或 0，等 v 后上屏并回 f
        失败/超时 12s ──► YOLO fallback（R4 16 类） ──► 仍失败回 0
电控 c ──► 托盘俯视 ──► LLM 判五栏占用 ──► 回 5 行 1/0（失败保守回全 1）
电控 v ──► 把上一件画进表格、累加总数
```

### 串口协议

| 电控发 | 视觉动作 | 视觉回 | 预算 |
|---|---|---|---|
| `c` | 托盘五栏查栏 | 5 行 `1\n`/`0\n`，左→右 | 12s；失败回全 1 |
| `a` | 识别区 5 视角分类 | `1\n`~`6\n` 或 `0\n` | 12s + 拍照 |
| `v` | 记录 + 上屏 | 画完回 `f\n` | 立即 |
| `b` | 已废弃（识别区不再旋转） | 无 | 只记日志 |

- 单字符 ASCII + `\n`，`ser.readline()` 整行匹配。
- **15 秒无动作本轮结束**，所以 12 秒的 LLM 上限是硬约束。
- 同一盒第 5 件回 `0`（`MAX_ITEMS_PER_CATEGORY=4`），属正常。
- 上电后屏幕纯黑，收到第一个 `a`/`c` 才亮。

---

## 3. 模型

| 文件 | 大小 | 用途 |
|---|---|---|
| `models/shape_detect_area.rknn` | 6.44 MB | 识别区形状，**R4 16 类**（当前部署） |
| `models/color_detect_area.rknn` | 19.95 MB | 识别区颜色，12 类 |
| `models/label_detect_area.rknn` | 6.97 MB | 贴纸位置/类型（本项目关闭） |
| `models/color_large_pallet.rknn` | 6.97 MB | 托盘颜色 |

形状 16 类：`ball cone cube cuboid cylinder cylinder_thinWalled hemisphere parallelepiped prism3 prism3_thinWalled prism4_thinWalled prism5 prism5_thinWalled prism6 pyramid3 pyramid4`

> `prism6_thinWalled`、`pyramid5`、正多面体**不在** 16 类里 —— YOLO 永远判不出，
> 只能靠 LLM。类别表顺序必须与 `shape_detect_area_data.yaml` 一致。

离线评测（`_eval2`，11 项真实图，5 视角投票）：R1 3/11 → R2 5/11 → R3 7/11 → **R4 9/11**。
两条未中：`r001`（→hemisphere，基线本就错）、`r006`（→prism5_thinWalled，16 类无此词）。

---

## 4. 配置（`.env`）

`.env` 不进 git。关键项：

```ini
DASHSCOPE_MODEL=gpt-6.2-astra          # 主模型
DASHSCOPE_BASE_URL=https://api.openai.com/v1
LLM_SERVICE_TIER=ultrafast             # 实测把长尾从 13~19s 压到 5~7s
LLM_TEMPERATURE=                       # GPT 必须留空，填 0 会 400
HTTPS_PROXY=http://127.0.0.1:7890      # 板内 mihomo
NO_PROXY=…,dashscope.aliyuncs.com      # 千问直连

LLM_FALLBACK_MODEL=qwen3-vl-plus       # 启动自检失败时自动切
LLM_FALLBACK_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

LLM_STICKER_ENABLED=0                  # 本轮不判贴纸
YOLO_FALLBACK=1
LLM_FALLBACK_TIMEOUT=12
STAGE_TWO_DETECTION_COUNT=5
DETECT_MIRROR_VIEW_INDEX=5
DETECT_MIRROR_CROP=0,0,1,0.60
```

启动顺序（`deploy/start_vision.sh`）：
**等相机 → 等代理端口 → 网络真实往返 → 模型自检 → 起主程序**。
模型自检必须在网络之后：冷启动时 mihomo 只比服务早约 5 秒，此时端口在监听、隧道未通，
提前探测会误切千问（旧版踩过）。

---

## 5. 运行与自检

```bash
# 服务（开机自启）
sudo systemctl restart wave-vision-llm
journalctl -u wave-vision-llm -f

# 一键体检（退出码 = FAIL 数）
bash tools/venue_check.sh
bash tools/venue_check.sh --classify capture/views/<某组>   # 额外跑一件真实识别
bash tools/venue_check.sh --wait-ready                      # 量真实冷启动

# 离线单件识别（不碰相机/串口）
python tools/offline_debug.py --images d/view_{1,2,3,4,5}.jpg

# 表格离屏渲染
python tools/render_table_offline.py --size 1920x1080
```

实测时间：

| 场景 | 时间 |
|---|---|
| 冷启动 → 可接指令 | **38s**（代理顺利）/ 最长等 120s 再回落 |
| 冷启动 → 预热完成 | 46~49s |
| 热重启 → 可接指令 | 12s |
| `a` → 回包 | **3.2~8.6s**（ultrafast） |
| LLM 超时 | 12s → YOLO 回落（约 +1s） |

---

## 6. 参考图与提示词

- `llm/example/`：空场景参考 **4 张**（托盘 1 + 识别区顶部/底部/侧向 3）+ **14 条形状示例**。
- 命名：`<color>_<shape>[_<pose>]_<view>.jpg`，全 ASCII。
- 镜面示例（⑤）：绿色薄壁圆柱、蓝色薄壁四棱柱，**开口正对镜子**，镜中可见环。
- 提示词（`llm/prompt.py`）里薄壁判定是 4 条按序查找的判据：
  口沿双线 → 有底内腔 → **无底通框** → **⑤ 镜面环**；有底/无底视为同一形状。
- 经验：**不能靠加图提精度**。24 张加到 28 张时单次请求从 45s 涨到 90s，直接超时丢件。
  正确做法是"换图不增图"。

---

## 7. 已知限制（封存时的真实状态）

1. **无底薄壁棱柱**：LLM 仍有一定概率判成 cube / 实心棱柱；YOLO 对 `prism4_thinWalled`
   很强（20/20），对 `prism6_thinWalled`、`pyramid5` 完全不会。
2. **颜色双路径不一致**：LLM 能输出 `deep_blue`/`deep_green`，YOLO 回落会粗化成
   `blue`/`green`（`YOLO_COLOR_COARSE=1`）——同一件走两条路径可能落到不同盒子。
3. **6 类上限**：类别按首次出现分配，第 7 类回 0；一次误判会占掉一个类目，
   后续同类件被挤成"类别已满"。
4. **代理是单点**：只在启动时自检；跑到一半节点挂掉，这一轮超时回 0 或走 YOLO。
5. **灰色**：只加在 LLM 词表（`COLOR_VOCAB`），颜色模型仍是 12 类，YOLO 回落会判成黑/白。
6. **800x480**：标题压表头（1080p 正常）。
7. **时钟**：板子 RTC 常慢几小时，chronyd 会在开机后跳变，日志时间戳可能突变；
   看启动耗时用 `journalctl -o short-monotonic`。

---

## 8. 目录

```
main_push_llm.py        唯一入口（视觉主链路 + 串口 + 显示 + 回落）
main_online.py          线上赛段入口（冻结，仅留档）
test_llm.py             离线单件测试（不依赖相机/串口）
llm/                    qw / prompt / shape_recognition / shape_memory / empty_examples + example/
yolo/                   推理封装、解码、类别计数（fallback 用）
shared/                 const / common（相机·串口·裁剪）/ show（表格绘制）
deploy/                 systemd 单元、start_vision.sh、udev 规则
tools/                  venue_check / offline_debug / render_table / yolo_check / 拍摄与标注脚本
models/                 4 个 rknn + data.yaml
docs/                   RUNBOOK（联调+赛前检查）/ STATUS（11-25 快照）/ HISTORY（旧 README 全文）/ SHOOTING
```

---

## 9. 文档索引

| 文件 | 内容 |
|---|---|
| `docs/RUNBOOK.md` | **现场联调与赛前检查手册**：串口时序、联调步骤、封车清单、应急开关 |
| `docs/HISTORY.md` | 旧版 README 全文（更新记录、调参过程、踩坑细节），封存留档 |
| `docs/STATUS.md` | 2026-11-25 的模块状态快照（历史） |
| `docs/SHOOTING.md` | 拍摄与标注指南（数据采集口径） |

---

## 10. 封存说明

- 最后提交：`d9f7247`（模型自检移到网络就绪之后）。
- 历史版本 tag：`prompt-before-thinwall-20261125`（薄壁判据重写前）。
- `.env` 含真实的模型 key 与代理配置，**不在 git 里**；如果要把目录打包/上传，
  先删掉 `.env` 或把两把 key 换成占位符，并到控制台轮换。
- 训练数据、现场采集、训练产物（`capture/`、`datasets/`、`runs/`）都在 `.gitignore`，
  仅存在本地，按需保留或另存。
