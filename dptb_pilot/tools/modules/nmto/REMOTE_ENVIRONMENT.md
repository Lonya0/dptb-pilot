# 远程运行环境

2026-12-15 已在用户指定的 Bohrium SSH 节点完成周期硅案例原生构建、SCF 和能带验收；
安装目录、版本与证据记录在本地 `NODE_ACCEPTANCE.md`（不纳入版本控制）。
后续已安装并编译完整 SNS 软件环境，已执行与未完成的检查详见
本地 `FULL_IMAGE_READINESS.md`（不纳入版本控制）。实际调度器及大型完整物理流程仍未验收。

| 组件 | 要求 | 用途 |
|---|---|---|
| OS | Linux，建议 x86_64 | 原生 Fortran `.so`、参考 fork 和源码构建 |
| Python | >=3.11 | 与 Full 插件 remote worker 保持一致 |
| Python 数值包 | numpy；SNS 工具链准备 scipy、matplotlib | 解析、输运/超流、参考测试 |
| legacy 编译器 | 历史使用 gfortran 8.3.0；本节点使用 11.4 加 `-fallow-argument-mismatch -finit-local-zero -std=legacy` | 本节点已完成构建与硅案例；不代表历史物理结果等价 |
| SNS 编译器 | GNU Fortran >=10，优先参考使用的 10.2 | `-fallow-argument-mismatch`、NMTOIES/NMTOTRANS |
| 构建工具 | make、bash | 原生构建 |
| 数学库 | BLAS/LAPACK；SNS 使用 OpenBLAS | 链接、线性代数 |
| 动态运行库 | 与二进制一致的 libgfortran、libgomp、OpenBLAS/LAPACK | 加入 LD_LIBRARY_PATH，或编译写入 rpath |
| Pilot 远程依赖 | 既有 dptb-pilot / bohr-agent-sdk / dispatcher 环境 | 沿用已有 Full profile，无需新 MCP 服务 |
| 调度 | 已有 Slurm 或 Bohrium profile | 本包不硬编码分区、帐号、密码、节点 |

MPI 不是当前 KMAT 导出或 Python CPR 的必需依赖；KMAT 导出限定单 MPI rank。
CPU 核数用于指定 Python workers，BLAS/OMP 默认每进程一线程以防嵌套超额占用。

## 安装示例（请由服务器管理员按站点配置执行）

Python 环境可使用 [environment.yml](environment.yml)。不改变仓库全局依赖：

```bash
conda env create -f dptb_pilot/tools/modules/nmto/environment.yml
conda activate nmto-pilot
```

Debian/Ubuntu 上数学库及构建工具参考：

```bash
sudo apt-get install make bash libopenblas-dev liblapack-dev
```

复现历史结果时，应使用相同编译器和库版本。当前镜像使用经本次构建验证的 11.4 加兼容参数；
其 legacy 编译器包装器为 `/opt/nmto-pilot/bin/gfortran-legacy`。
其他环境可通过站点 module 或独立编译器前缀提供历史 8.3 和 10.2，分开构建两个原生软件栈。
`nmto_build(layout="legacy", fortran_compiler="/path/gcc-8.3/bin/gfortran")`
返回 `pilot-build/MAIN/` 下程序路径；把它们加入对应 profile 的 PATH。

SNS 布局应保留 `AlOx-NMTO-SNS-20261111/NMTO/{NMTOIES,NMTOTRANS,...}`。
编译前设置 `OPENBLAS_PREFIX`，确保 **$OPENBLAS_PREFIX/lib** 真正包含 OpenBLAS 库，
因为归档中的 `build_server.py` 使用这个路径。Ubuntu 多架构库目录可能需要独立安装前缀。
再使用 `nmto_build(layout="sns")`。已有二进制不要跨 Linux/macOS 或不同 Fortran ABI 混用。

本包为每个子进程设置 `NMTO_PROJECT_ROOT`、Python 搜索路径、单线程 BLAS 与 Agg 绘图后端，
不会修改全局 shell 环境或其他工具。动态库路径与 compiler module 仍由远程 profile 提供。

## 服务器验收（尚未执行）

1. 使用 `nmto_environment_check` 获取实际 Python、可执行文件、库文件指纹。
2. 在独立副本构建两套源码。保存 `gfortran --version`、构建日志、实际 `.so` SHA256。
3. 按原归档 `env.sh` 配置环境，运行 `tools/verify_server.py`。
   该脚本还会准备示例 case，应在独立安装副本运行。
4. 选择小的周期 CTRL：初始化 → SCF 收敛 → bands/DOS → nmrs 导出；
   校验真实 KMAT；确认窗口和网格后做 NEGF，不只检查进程退出码。
5. 对一个独立 AlOx case，完成 cold SCF → 五能量算子 → 小均匀网格 →
   自适应至收敛。`limit=1` 可检查 CPR 软件链路，但不得称为全 BZ 结果。
6. full/firstorder/frozen 使用同一目录、同一权重、同一势；检查正常引线 T=N、
   自能/幺正性、网格/积分收敛及输出单位。归档中的历史 HCP Ic 不作为未验证库版本的保证值。
7. 分别从 Codex Full 和 DSH Full 提交小案例，核对状态、日志、返回产物及 continuation；
   对比直接运行同一输入的原脚本输出。
8. 两个插件分别取消正在执行的任务并触发一次超时，检查 Linux 上所有原生子进程均已退出，
   没有遗留计算进程。信号转发契约已在本地模拟验证，真实进程组行为需要本项确认。

归档说明记录过 `cu_curerad` 版本引起的 HCP 物理差异。程序可运行不等于该差异已消除；
服务器验收必须保存真实库指纹并选择已认可的工具链版本。
