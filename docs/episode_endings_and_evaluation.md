# DROID 回合结束、保存与固定布局评估

本轮改动保持网络输入、参数结构、γ=0.99 和夹爪切换惩罚不变。现有 checkpoint
可以继续使用。训练期限在 `examples/experiments/demo/config.py` 中为 130 个有效执行步骤，
包含人工接管步骤；并非严格的墙钟 13 秒。采集演示/分类器数据时不启用训练期限。

## 按键与结束优先级

| 事件 | 操作 | reward | mask | episode_end |
|---|---|---:|---:|---|
| 明确任务失败，如物体超出允许范围 | f / Shift | 0 | 0 | true |
| 仍可继续，只因犹豫而提前重开 | t | 0 | 1 | true |
| 正式期限到达且未成功 | 自动 | 0 | 0 | true |
| 成功 | Space / 分类器 | 1 | 0 | true |

SSH 终端支持 f/F、t/T；原生键盘也支持 f/t 和原有 Shift。结束后仍需复位，再单独按下并释放空格。
明确失败优先于成功；成功优先于普通提前停止。到达正式期限时，t 不能把超时改成截断。
第 130 步的有效观测仍检查成功分类器；成功则 reward=1，否则超时失败。
真正的环境/会话终止不允许被分类器覆盖。

RTC 空步上的结束仍移到最后一条有效 transition；保留那条动作及其 next observation，
不使用复位后的画面。新记录包含 `termination_reason`、`terminated`、`truncated`、
`bootstrap_mask`、`episode_step`、`max_episode_length`、`actor_episode_id`、
`mask_semantics_version=droid_failure_stop_v1` 与分类器 checkpoint 指纹。
grasp critic 的即时奖励还包括 `grasp_penalty`；上表的 reward 是任务奖励。

## 保存与诊断

回合结束先将 online 和 takeover 缓冲写盘，再发送统计、保存视频和等待复位；周期保存继续保留。
每个 pickle 先完整写入临时文件并 fsync，再原子发布，已有文件不会被覆盖。
两个流分别在发布成功后清空，因此部分保存失败后重试不会重复保存已成功的流。
两个文件不是跨目录事务；若进程在两者之间被强杀，可能只完成其中一个。正常退出会保存剩余数据。

RTC 暂存的最后有效行在退出时保留原有 reward/mask/done，附加 `collection_segment_end`，
不会伪造任务失败。新的 actor episode UUID 用于离线回报分段，防止跨重启计算 MC。
SIGKILL、断电不能依靠 Python finally 补存尚未到保存点的数据。

`episode_records/episodes_*.jsonl` 保存运行配置和每轮结束记录；
`timing_logs/actor_actions_*.jsonl` 增加夹爪三个 Q（顺序 close/hold/open）、最高两者差值、
开合目标和实测开度。RTC 诊断通过 request_id 缓存，再与实际执行的 command_id 关联，
不把“最新一次推理”误配给旧命令；不增加网络前向计算次数。

## 固定布局评估

`examples/experiments/demo/eval_plan.json` 提供 L/C/R 三个桌面标记、各 5 次的计划。
先在允许工作区内确定标记位置，并固定方块朝向、篮子位置与机械臂起点。
每次都按控制台指定布局摆放；首次试验也需空格确认。计划是摆放说明，不会自动移动机器人。

以下是以后经授权在训练设备上执行的命令示例，本地实现和测试不会运行它：

```bash
cd examples
python train_rlpd.py --actor --exp_name demo \
  --checkpoint_path /absolute/path/to/run_1021_cap \
  --eval_checkpoint_step 51000 \
  --eval_plan experiments/demo/eval_plan.json \
  --episode_records_dir eval_records --episode_video_dir eval_videos
```

默认沿用随机策略采样；加 `--eval_deterministic` 才改为手臂 mode。
比较的各组必须用相同执行方式、期限、布局和接管规则。过程中若接管，会记录其有效步数。
自主成功率以全部已完成试验为分母，接管成功不计为自主成功；另列未接管子集的条件成功率，
避免因剔除困难试验夸大指标。未完成试验单独计数，不能忽略完成覆盖率。

每轮保存分类器/人工成功键给出的结果，但不当作人工视频复查真值。可在本机生成复查表：

```bash
python tools/summarize_robot_eval.py /path/to/episodes.jsonl --review-template /path/to/review.csv
```

复查视频后，在 CSV 的 `human_success` 填 1 或 0，不确定留空，再运行：

```bash
python tools/summarize_robot_eval.py /path/to/episodes.jsonl --annotations /path/to/review.csv
```

汇总分别报告记录成功率、人工复查自主成功率、超时/提前停止、接管次数、成功步数与时间。
未完成全部未接管试验的人工复查时，不给出整体人工复查自主成功率。

## 后续 mask A/B

离线工具新增 `deployed_confirmed_stop_terminal` 和 `deployed_confirmed_stop_trunc`：
仅对 `termination_reason=operator_stop` 的末行分别使用 mask=0/1。
真正失败、正式超时和原因不明的旧 f 保持一致。没有确认提前停止数据时拒绝启动这两组。
两组应使用同一 checkpoint、同一数据、相同期限背景、配对 seed 和相同更新次数。
这是 actor/critics 联训的标签敏感性实验，尚未增加冻结策略的另一套实验。
评估输出新增夹爪三个 Q 与动作选择比例；Q−历史 MC 仅作描述，`bias_meaningful` 恒为 false。

没有重新运行任何 Mac A/B、JAX/GPU 作业或机器人评估。部署和上述运行需另外授权。
剩余时间/动作历史进入观测留作后续独立设计与 checkpoint 迁移实验。
