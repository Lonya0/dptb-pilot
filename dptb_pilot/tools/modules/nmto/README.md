# NMTO 工具包

根据 `12.15nmto` 中的 `agent.zip`、`nmto-new.tar.gz`、
`AlOx-NMTO-SNS-20261111.tar.gz` 和 `NMTO-47.1c.tar.gz` 接入。
归档指纹见 [SOURCE_ARCHIVES.json](SOURCE_ARCHIVES.json)，所复用数值源码及改动见
[PROVENANCE.json](PROVENANCE.json)。大体积输入、原生二进制和第三方 Fortran 源码仍由原归档提供。

## 支持的流程

| 流程 | 工具 |
|---|---|
| 环境、源码布局检查 | `nmto_environment_check`、`nmto_validate_inputs` |
| 编译 legacy 或 SNS 原生程序 | `nmto_build` |
| 准备独立周期计算目录 | `nmto_prepare_case` |
| 周期自洽：lmctl → 可选 lmes → lmctl → lmhart → nm | `nmto_run_scf` |
| 能带、DOS、费米面及 GNU 文本导出 | `nmto_run_postprocess` |
| z-dumphk / nmrs 或 nmbnd 导出，完整校验 | `nmto_export_kmat`、`nmto_validate_kmat` |
| KMAT → FT → 表面 GF → 自能 → S/T/DOS | `nmto_run_negf` |
| 复制 HCP/FCC/OT 准备好的开放边界输入与独立 bulk-Al | `nmto_prepare_sns_case` |
| NMTOIES 开放边界 SCF | `nmto_run_open_scf` |
| NMTOTRANS 五能量算子 → 均匀网格 → 自适应网格 | `nmto_run_transport` |
| full / firstorder / frozen CPR | `nmto_run_supercurrent` |
| CPR 分拆、采样临界电流 | `nmto_split_cpr` |
| 以 JSON 顺序执行任意上述阶段 | `nmto_run_pipeline` |

共 15 个工具。实现、数值引用、示例、环境说明和新增测试均位于本目录。
两个 Full 插件共用 `full_codex_plugin/dptb-pilot-full/runtime/registry.py`；
该固定注册表是自动接入所需的唯一目录外改动。**目前未应用**；候选改动保存于
[integration.patch](integration.patch)，待允许这一项目录外接入后应用。
没有更改其他工具实现、依赖清单或插件通信协议。
旧 MCP 服务的固定导入列表未改动；本次支持范围是 Codex Full、DSH Full 和本包独立入口。

## 两条物理路线不能混用

* **周期/KMAT 路线**：`O = dK/dE`、`H = E O - K`，能量单位 Ry，
  零点是 NMTO ENU 标度。clean-wire 工具是一个原胞一个主层、横向 Gamma 的参考模型，
  并非任意异质器件；显著跨越最近主层的 hopping 会被拒绝。
* **SNS 路线**：沿用参考的 `Q=H-E S`、正常态 `Q+Sigma` 约定。
  五能量点是相对 EF 的 `[-0.0018,-0.0002,0,0.0002,0.0018] eV`，不是 Ry。
  full 用低频五点复延拓与高频线性尾部；firstorder 用线性 pencil；
  frozen 单独读取同一输运目录中的 S.dat，使用参考归一化约定。

HCP/FCC/OT 工具复用的是归档中已准备好的、非磁、标量相对论 AlOx 几何。
`periodic_source` 可替换匹配的 `CTRL`、原子文件和 `ATOMIC_POTENTIALS`，
随后由 NMTOIES 校验几何、能量参考和输入约定。
**stock 周期 POT 不等于 ATOMIC_POTENTIALS**：本包不会把任意 POT 自动当作开放边界输入，
也不会把新 VASP 结构强行套进既有模板。新几何的径向势转换、势对齐及几何准备需要匹配的
原生准备流程；可直接提供完整的已准备 case。VASP 弛豫不属于本工具包。

## 使用

先在新工作目录解压需要的归档。推荐在 Linux 解压，以保留 Fortran 源码树的链接；
legacy 编译工具另在 `NMTO-47.1c-work/pilot-build` 中复制干净源码构建，
不复用归档中的 `.o`、`.mod` 或二进制。

应用注册补丁后的 Codex Full：

```powershell
& $PLUGIN_ROOT/scripts/dptb.ps1 tool schema nmto_run_pipeline
& $PLUGIN_ROOT/scripts/dptb.ps1 tool call nmto_environment_check
# 在现有 Full 工作流审批/执行机制中使用上述工具。
# 已批准参数后，单工具调用例如：
& $PLUGIN_ROOT/scripts/dptb.ps1 tool call nmto_run_pipeline --input-file pipeline-args.json --confirmed
```

`pipeline-args.json`：

```json
{"workspace":"/path/to/isolated/workspace", "config_file":"nmto.json"}
```

将 [examples/periodic.json](examples/periodic.json) 或 [examples/sns.json](examples/sns.json)
复制为工作目录中的 `nmto.json`，调整相对目录、可执行文件路径及数值参数。
先用 `tool schema` 检查实际接口。Full 插件的 `task submit` 和 DAG 工作流也能调用每个阶段；
远程任务推荐将完整自包含工作目录交给 `nmto_run_pipeline`，避免分阶段重复上传大文件。
`Path` 参数会使用现有远程 staging；可执行文件字符串指向计算节点已安装程序。
不要把本地输入路径写成服务器安装路径来绕过 staging。

应用同一注册补丁后的 DSH Full 使用相同 15 个原生工具和输入 schema。
`dptb_task_submit` 通过现有 profile 选择 Slurm/Bohrium，后台继续与产物回收沿用现有机制。
计算类工具需要已有审批机制确认；三个只读检查工具不需要本地计算确认。
所有 NMTO 工具标为不宜共享目录并发，变更同一 case 时还有独占锁。

不依赖插件的开发/安装检查入口：

```bash
python -m dptb_pilot.tools.modules.nmto list
python -m dptb_pilot.tools.modules.nmto nmto_environment_check
python -m dptb_pilot.tools.modules.nmto nmto_run_pipeline --workspace /work/nmto --file pipeline-args.json
```

## 结果与失败语义

* 新结果目录拒绝覆盖；原计算的输出文件移到该 case 的 `.nmto-history` 后才运行。
* 每次 SCF 必须看到新输出中的 `Jolly good show!`；只有明确 IDXDN/RESTART 才重试。
  旧成功标记不计作本次收敛。NMTOIES 也必须实际 `converged=true`。
* KMAT v1.0/v1.1 检查准确文件长度、记录次序、数值、Hermiticity；
  输运额外检查完整均匀网格。ENU 外推被拒绝。
* 输运串行准备共享算子后，再执行完整网格；自适应前先补齐 nk16/nk32（必要时 nk48）。
  缓存输入指纹变化时拒绝复用。round limit 不当作网格收敛。
* CPR 的权重必须归一化，k/-k partner 必须一致，自 partner 不重复加权。
  `limit` 会标记 `partial`，流水线随即停止，不交付为完整结果。
* 缺失 S.dat 默认报错。仅显式允许时，对 `T<=0.0015` 使用小 T 近似并记入报告。
  S 文件只能从所指定输运目录解析；检查其幺正性及 T 与数据集的一致性。
* `nmto-pipeline.json` 记录每步状态和错误；失败立即停止，不自动重跑有费用的作业。
  重跑请明确选择剩余步骤、检查已有目录。输出含完整日志与可回收的 Path 产物。

full/firstorder 的相位曲线保留参考三谐波重建，不等于逐相位完整积分。
临界电流报告为给定相位网格的绝对峰值，不假定其位于 pi/2。
生产使用仍需针对目标体系收敛 k 网格、频率积分阶数、ENU 和主层范围。

## 验证

运行环境参见 [REMOTE_ENVIRONMENT.md](REMOTE_ENVIRONMENT.md)。本地验收报告、`node_acceptance/` 中的计算输出和可视化不纳入版本控制；测试代码和输入示例保留在仓库中。

```bash
python -m pytest dptb_pilot/tools/modules/nmto/tests -q
node --test dptb_pilot/tools/modules/nmto/tests/test_dsh_native.mjs
```

新增测试放在本目录，需显式运行上述路径（仓库默认 testpaths 仍为 tests，未改动）。
插件集成测试使用真实 Full runtime 的临时副本，在副本中应用候选注册变更；
不修改现有插件目录，也不把未启用的默认插件描述为已启用。
原生 Fortran/服务器执行测试与本地契约/小模型测试分别记载，不能互相替代。
