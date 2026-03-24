# 分阶段实验执行计划（小团队/有限GPU）

目标：在尽量少的计算成本下，最快形成“是否值得继续”的判断，再逐步扩展到论文级完整结果。

## 推荐执行顺序

1. Phase 1 主结果（先 fast-check，再 full）
2. Phase 2 消融（先关键 A/C/E，再完整 A-F）
3. Phase 3 鲁棒性（先一个 sweep，再完整三类 sweep）
4. Phase 4 机制分析（先 UP-ADMM-lite 单点，再扩展对照方法）
5. Phase 5 效率分析（依赖主结果 summary）
6. Phase 6 汇总导出（统一 parse/table/plot/export）

推荐 gate：
- Gate-1（Phase 1 fast-check 后）：`up_admm_lite` 在 `mosi+iid` 上不弱于 `fedavg`。
- Gate-2（Phase 2 fast-check 后）：A（全模型）相对 E（替换为 rel-weighted FedAvg）不应明显退化。
- 任一 gate 未过时，优先排查实现/配置，再决定是否继续 full sweep。

## 每阶段依赖与最小检查点

| Phase | 前置依赖 | 最小实验检查点（先跑） | 继续 full 的条件 |
|---|---|---|---|
| Phase 1 主结果 | 数据完整性检查（`check_dataset_integrity.py`） | `methods={fedavg,reliability_weighted_fedavg,up_admm_lite}` × `dataset=mosi` × `partition=iid` × `seed=1111` × `num_rounds=10` | Gate-1 通过 |
| Phase 2 消融 | Phase 1 至少得到一个可用主结果结论 | `ablation={A,C,E}` × `dataset=mosi` × `partition=iid` × `seed=1111` × `num_rounds=10` | Gate-2 通过 |
| Phase 3 鲁棒性 | 建议在 Phase 1/2 确认方法有效后进行 | `sweep=missing_rate`，`methods={fedavg,up_admm_lite}`，`dataset=mosi`，`seed=1111` | 曲线趋势合理且无异常崩溃点 |
| Phase 4 机制分析 | 需至少一个稳定 run（建议来自 Phase 1 的 UP-ADMM-lite） | `method=up_admm_lite`，`dataset=mosi`，`seed=1111`，开启 `analysis.enabled=true` | 能生成 `reliability_vs_quality/rho/admm_residuals` 等核心文件 |
| Phase 5 效率分析 | 需要主结果 `summary_rows.csv` + run 目录 | 先用 Phase 1 fast-check 的 summary 跑一次 `aggregate_efficiency.py` | 可解释的性能-成本 tradeoff |
| Phase 6 汇总导出 | 建议至少完成 Phase 1~3；Phase 4/5可增益 | `export_paper_assets.py --scan-roots <本轮输出根目录>` | 表/图/总结草稿可直接进入论文迭代 |

## 串行与并行建议

必须串行：
- 阶段级 gate：`Phase1 fast-check -> Gate-1 -> Phase1 full/Phase2`
- `Phase2 fast-check -> Gate-2 -> Phase2 full/Phase3`
- `Phase6` 最终导出需在需要的上游阶段完成后执行

可并行：
- Phase 1 full 内部：方法/seed/partition 可并行（建议每 GPU 1 worker）
- Phase 2 full 内部：ablation profile/seed 可并行（同上）
- Phase 3 sweep 内部：理论可并行；当前 `robustness_sweep.py` 默认串行执行任务
- Phase 4 多方法机制分析可并行（每个方法独立 run）

小团队 1~2 GPU 建议：
- 默认串行跑 fast-check（避免资源争抢）
- full 阶段最多并行到 GPU 数（例如 2 卡 => 2 worker）
- 优先并行 seed，而不是同时扩 dataset+partition+ablation 全展开

## 总控脚本

新增脚本：`scripts/run_phased_pipeline.sh`

典型用法：

```bash
# 只跑 Phase1（含 fast-check + gate + full）
PHASE=phase1 bash scripts/run_phased_pipeline.sh

# 全流程（默认先 fast-check，再 full）
PHASE=all bash scripts/run_phased_pipeline.sh

# 仅做快判，不跑 full
PHASE=all FAST_CHECK=1 FAST_CHECK_ONLY=1 bash scripts/run_phased_pipeline.sh

# 有多卡时启用 Phase1 并行（每卡一个 worker）
PHASE=phase1 ENABLE_PARALLEL_MAIN=1 GPU_IDS="0 1" bash scripts/run_phased_pipeline.sh
```

常用可调参数：
- `BASE_ROOT`：本轮实验总输出根目录
- `FAST_MAIN_ROUNDS` / `FAST_ABLATION_ROUNDS`：快判轮数
- `MAIN_SEEDS` / `ABLATION_SEEDS` / `ROBUST_SEEDS`：种子数量
- `FORCE_CONTINUE=1`：gate 未通过也继续（不推荐默认开启）

## 避免盲跑的执行策略

1. 先固定 `dataset=mosi`、`seed=1111`、`partition=iid` 做快判。
2. gate 通过后再扩展到多 seed，再扩 partition，最后扩 dataset。
3. 对鲁棒性优先跑最关键 sweep（`missing_rate`），确认趋势后再加 noisy/label skew。
4. 每个阶段结束立刻聚合一次（表/图/summary），避免“全部跑完才发现方向错误”。
