# 接口与工程契约规范（SPEC）

## 1. 数据对象与规则契约

### 1.1 候选测量对象 (`WedgeCandidate`)

- 标识字段：`candidate_id`、`chamber_id`、`wall_id`、`slot_index`、`wedge_id`、`wedge_family`
- 声学指标：`band_hz`、`impedance_rayl`、`absorption_alpha`、`cutoff_hz_measured`、`cavity_damping`、`standing_wave_ratio`
- 训练与排序字段：`target_relevance`、`sample_weight`、`raw_logit`、`event_ts`
- 隔离掩码标记：`is_maintenance_wall`、`is_empty_slot`、`is_padding`

### 1.2 版本化声学规则 (`AcousticRuleVersion`)

持久化于 SQLite WAL 表 `acoustic_rules`，关键参数包括：

- `rule_version`：规则版本主键（默认初始版本 `v1`）
- `cutoff_hz`：目标截止频率阈值（Hz）
- `target_impedance_rayl`：目标声阻抗率（Rayl）
- `baseline_offset_rayl`：高基线声阻抗偏移参考量
- `learning_rate`、`grad_clip_norm`、`decay_factor`：排序梯度更新超参
- `leak_z_threshold`、`weight_temperature`、`scale_floor`：异常检测与稳定归一参数

## 2. 数值不变量与一致性要求

| 校验项 | 约束标准 |
| --- | --- |
| 五态重排等价（逐条/微批/合批/乱序/分片） | 归约摘要完全一致，权重与指标最大绝对误差 `<= 1e-12` |
| 填充/检修/空槽掩码隔离 | 混入任意数量非活跃项后，均值、方差、梯度与有效权重和误差 `<= 1e-12` |
| 高基线偏移方差保真 | 输入偏移量 `1e9` 级时方差无有效位塌缩，误差 `<= 1e-12` |
| 极端排序分归一 | 分值范围 `[-1e6, +1e6]` 内全部权重有限、非活跃项权重为 `0.0`、活跃项和为 `1.0` |
| 因果水位围栏 | `event_ts > watermark_ts + max_future_skew_s` 的记录全部阻断 |
| 迟到频带撤回 | 合并后撤回指定子集，归约摘要与未合入该子集的基准状态一致 |
| 换版与回滚隔离 | 乐观锁冲突返回 `409`，成功切换后清空待提交微批缓冲与旧版桶状态 |
| 拆批/乱序逐频带校准等价 | 同一组尖劈无论逐条、微批、合批或乱序上报，各频带闭式校准值（标准化权重、截止频校准、截距）逐位一致，榜单顺序与归一权重一致 |
| 逐频带独立排名 | 每个 `(rule_version, band_hz)` 仅以本频带台账拟合校准并在本频带内做最大值平移 softmax；高/低频混报不得改变其他频带的校准值与排位 |
| 共模阻抗偏移不换榜 | 全体阻抗同加一亿（或任意常量）后，标准化校准与候选排位不变，仅余输入浮点解析噪声（相对误差 `< 1e-8`） |
| 检修/空槽/填充零贡献 | 混入任意数量非活跃项后，逐频带校准、排位与有效权重和不变 |
| 出榜门控可解释 | 仅满足 `min_active_samples`、`min_weight_sum`、`min_distinct_walls` 的频带可先出榜；未满足返回 `409` 并在 `reasons` 中给出依据 |
| 并发与重启复现 | 并发上报经协调锁与 `BEGIN IMMEDIATE` 串行化，重复 `batch_key` 幂等；进程重启后由 `band_ledger` 重放，校准、榜单、步数完全复现 |
| 流式内存上限 | 批处理峰值内存随单批规模线性可控，不保留无界历史明细（候选明细仅存 SQLite，进程内仅保留逐频带充分统计） |

## 3. SQLite WAL 表结构

- `acoustic_rules`：存储规则版本参数及唯一 `is_active = 1` 标记。
- `band_commits`：以 `batch_key` 为主键实现幂等提交去重，记录 `status`（`COMMITTED` / `RETRACTED`）、活跃/掩码/撤回计数、水位与归约摘要。
- `band_ledger`：逐候选的持久化台账，与对应 `band_commits` 在同一 `BEGIN IMMEDIATE` 事务内原子写入；以 `(batch_key, ledger_id)` 为主键、带全局单调 `seq` 与 `status`（`ACTIVE` / `RETRACTED`），是重启重放与逐频带闭式校准的唯一事实来源。
- `wedge_checkpoints`：记录版本、步数、权重向量、归约摘要与隔离壁面清单。

所有写事务均采用 `BEGIN IMMEDIATE`，避免并发读写锁升级冲突；协调器另持进程内可重入锁，将并发上报串行化。

## 4. CLI 与 HTTP 契约

- CLI 子命令：`demo`、`bench`、`fault-replay`、`serve`。
- HTTP 前缀：`/api/v1/acoustic/`，外加 `/healthz` 与 `/routes`；未注册路径返回 HTTP `404` JSON 错误；乐观锁版本冲突返回 HTTP `409`。
- 逐频带出榜接口：`GET /api/v1/acoustic/bands` 列出全部频带榜单与门控策略，`GET /api/v1/acoustic/bands/{band_hz}` 发布单个频带校准与排名；频带未满足出榜门控且未带 `include_draft=1` 时返回 HTTP `409`，响应体内 `readiness.reasons` 说明具体依据。

## 5. 二期演进兼容约定

二期引入动态微批打包、双版本影子回滚与增量对账快照时，应保持以下兼容边界：

- `AcousticRuleVersion` 新增字段必须提供向后兼容默认值；
- `band_commits.batch_key` 幂等主键语义与 `BEGIN IMMEDIATE` 事务隔离级别保持不变；
- 新增统计扩展字段不改变 `GET /healthz`、`GET /routes` 与 `/api/v1/acoustic/*` 现有响应字段名与类型。
