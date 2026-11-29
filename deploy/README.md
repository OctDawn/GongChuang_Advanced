# 部署（Orange Pi 5 Pro）

现场只跑一件事：`main_push_llm.py`，由 systemd 拉起，串口接电控、HDMI 接屏。

## 1. 依赖

```bash
conda create -n llm python=3.10 -y && conda activate llm
pip install opencv-python numpy openai httpx python-dotenv pyserial pygame psutil pyyaml
pip install rknn-toolkit-lite2==2.3.2     # NPU 推理；驱动需 >=0.9.6
```

项目根目录放 `.env`（从 `.env.example` 复制后填 key / 代理 / 型号）。

## 2. 相机别名（必须先做）

`deploy/70-wave-cameras.rules` 按 **USB 物理口** 绑定，生成 `/dev/wave/cam_*`：

```bash
sudo cp deploy/70-wave-cameras.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=video4linux --action=add
ls -l /dev/wave/        # 应有 cam_pallet + cam_detect_1..5 六个
```

换过 USB 口之后别名会消失、服务起不来，按下面流程重钉：

```bash
# 1) 看每个采集节点（index=0）现在的物理口
for n in /dev/video*; do
  [ "$(cat /sys/class/video4linux/$(basename $n)/index 2>/dev/null)" = 0 ] && \
    echo "$n $(udevadm info -q property -n $n | sed -n 's/^ID_PATH=//p')"
done
# 2) 把新 ID_PATH 写进规则，重复第 2 步的 cp + reload + trigger
```

带宽约束：**每条 480M 总线最多 2 路 MJPG**，多一路会 `STREAMON` 失败。

## 3. systemd

```bash
sudo cp deploy/wave-vision-llm.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now wave-vision-llm
systemctl status wave-vision-llm
journalctl -u wave-vision-llm -f
```

单元里的 `ExecStart` 是 `deploy/start_vision.sh`，它负责：
等相机别名 → 等代理端口 → 网络真实往返 → **模型自检（失败切备份模型）** → 起主程序。
`KillSignal=SIGINT`，停止时会走主程序的清理逻辑释放相机。

## 4. 代理

GPT 主模型走板内 mihomo（`127.0.0.1:7890`），千问直连（写进 `NO_PROXY`）。
`deploy/mihomo.service` + `deploy/mihomo-config.example.yaml` 是模板，配置里换成自己的订阅。

## 5. 日常操作

```bash
sudo systemctl restart wave-vision-llm     # 改完 .env / 代码后
bash tools/venue_check.sh                  # 一键体检，退出码 = FAIL 数
journalctl -o short-monotonic -u wave-vision-llm | grep 等待 c   # 启动耗时
```

## 6. 回滚

```bash
git checkout prompt-before-thinwall-20261125 -- llm/prompt.py   # 提示词
git checkout 81aeb75 -- llm/empty_examples.py llm/example/      # 示例图
```

模型回滚：把备份的 `shape_detect_area.rknn` 放回 `models/` 再重启（封存时已删除本地 .bak）。
