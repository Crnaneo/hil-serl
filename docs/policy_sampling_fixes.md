# 保留官方随机评估和优化器行为的动作诊断

按用户要求，已撤回确定性评估和 optimizer_mask 修改，保留官方的随机评估、loss 置零后继续调用所有优化器的行为。新增动作诊断继续保留，未加入探索倍率、BC、动作滤波或 DROID 控制改动。

## 行为变化

- 训练和 `--eval_checkpoint_step=...` 评估均使用 `argmax=False` 随机采样；夹爪仍为 grasp critic argmax。
- SAC、单臂 hybrid 和双臂 hybrid 的 `networks_to_update` 均恢复原有逻辑：未选中 loss 置零，所有优化器仍执行。即使当前梯度为零，Adam 历史动量仍可能推动参数变化，计数和学习率状态也继续推进。
- `common.py` 的优化器实现恢复本次修改前的版本，共享编码器、参数和 checkpoint 结构沿用原有逻辑。
- 保留诊断和评估遇到 truncated 时结束回合的处理。因此本说明仅确认随机评估与优化器行为对齐，不宣称整个 DROID 分支与官方源码完全相同。

## 诊断输出

默认开启 `--action_diagnostics`，每步写一行 JSON 到相对启动目录的 `timing_logs/actor_actions_<time_ns>_<pid>.jsonl`。可用 `--action_diagnostics_dir=/path/to/logs` 指定目录，或 `--noaction_diagnostics` 关闭。

单臂 hybrid 的分布诊断与动作来自同一次前向；没有额外相机/机器人读取，也不进行第二次视觉编码。第一次调用仍会有正常 JIT 编译开销。JSONL 按行刷新，没有逐行 fsync；磁盘故障会告警并关闭该日志。可通过既有 timing CSV 的 infer/buffer 项检查额外耗时。

| 字段 | 含义 |
|---|---|
| `mu`, `sigma` | 六维 tanh 前高斯均值、标准差；sigma 不是 SAC α |
| `mode` | 确定性中心动作 `tanh(μ)`，不是压缩后分布的统计均值 |
| `sampled_action` | 策略原始采样或随机探索动作，包含夹爪 |
| `submitted_action` | 离散化夹爪后提交给 env.step 的动作 |
| `wire_action` | DROID adapter 返回的底层协议指令；环境不提供时为空 |
| `executed_action` | 训练回放动作语义：人工为重建动作，自主为适配后的命令；不能统一理解为实际测得位移 |
| `*_delta` | sampled_action/mode/executed_action 的前六维相邻有符号差 |
| `policy_version` | 训练为该进程本地收到策略的 receive_id；评估为 checkpoint 编号 |
| `policy_version_changed` | 可比较相邻步之间模型版本是否改变 |
| `source`, `intervened`, `transition_valid`, `done`, `episode`, `step` | 区分随机预热、策略、评估、人工接管及数据边界 |

`receive_id=0` 表示尚未收到网络推送。receive_id 与不可变 agent 快照一起读取，可识别推理期间发生的异步网络更新；它不是 learner step，不可跨进程直接比较。每个日志文件表示一个进程运行。

回合首步、人工/自主切换、无效 transition 或随机预热/策略切换时，相邻差为空。模型版本变化保留差值并标记，以便分辨权重更新影响。随机预热以及尚未提供分布诊断接口的其他 agent，mu/sigma/mode 为空。

W&B `action_diagnostics/*` 随既有 `config.log_period` 上报当前步的六轴 mu/sigma/mode/采样动作/回放动作、sigma_mean、sigma_max、sample_to_mode_abs_mean、模型版本变化标记和相邻差的绝对均值/最大值。这些是抽样时刻的统计，不是整个日志周期的均值；完整逐步证据以 JSONL 为准。

## 本地验证

使用兼容的 CPU JAX 环境运行（无需机器人或远端）：

```bash
JAX_PLATFORMS=cpu PYTHONPATH=serl_launcher:examples python -m pytest tests/test_policy_training.py -q
```

覆盖：带真实 Adam 历史的 critic-only 步仍更新参数、所有优化器推进次数、零 loss 动量行为、诊断不改变采样结果、实际评估分支与同种子 argmax=False 输出一致、截断处理，以及动作日志的数据边界与命令区分。底层既有 argmax=True 接口仍可用于离线诊断，但评估入口不使用它。

修改后需重新启动加载这些代码的 actor/learner 才会生效。此修复没有自行部署到远端，也没有运行实体机器人评估。
