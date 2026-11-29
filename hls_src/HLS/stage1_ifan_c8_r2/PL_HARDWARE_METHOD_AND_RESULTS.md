# IFAN-Edge B0 的 PL 硬件链路、映射方法与证据

论文定位与独立 IP 实验更新：2026-11-28；集成 hierarchy 报告仍为 2026-11-20 快照，未新增整链 RTL 或板级结果。模型：冻结 PHAT-only B0，C8，pre-readout FeatureMABA · Checkpoint SHA-256：00dfc38d64feb4c4a425da74978a58659905de7dd129b592edfdcede14a38c13 · 目标器件：ZU7EV xczu7ev-ffvc1156-2-e，综合目标周期 5 ns

本文给出当前论文硬件设计的主叙事：利用 IcoConv 几何结构生成紧凑地址，在 R1 分辨率顺序复用主干算子，并将 MABA 递推映射到位置并行的定点数据通路。它汇总已有数学、RTL、CSim 与层次综合证据，同时把尚未闭合的系统项标出。**本文不把候选架构或工具估算描述为上板结果。**

## 0. 论文定位与内部对照口径（2026-11-28）

论文按两个算法贡献与一个服务于 FPGA 部署的硬件映射贡献组织。算法侧通过模型消融及与其他模型的任务指标对照说明收益；硬件侧固定已选模型和权重，研究等价算子重构、数值表示、存储组织与计算复用的实现效果。“0.5 个创新点”是论文组织上的定位，不是由资源降幅自动证明的新颖性。

硬件贡献可表述为：**面向 IcoConv 与有状态时序模块的结构感知 FPGA 映射及资源协同优化**。几何地址生成、窗口权重复用、Temporal MAC 折叠及 MABA 状态/精度契约构成一条实现方法，需用等价推导、受控消融与功能验证共同支撑；不把单个 pragma 或已有定点方法本身作为独立创新。

当前硬件研究范围为 PL 的 HLS/RTL 仿真与综合评价，不以 PS 软件、DMA、实体板卡或超过 GTX 1650/RTX 6000 作为验收条件。历史 GPU 计时与功耗扫描保留为辅助记录，不再决定硬件章节是否成立。本文后续 PS/DDR 框图保留接口背景，不表示本阶段需要完成 PS 工作。

主对照是同一个模型的正确初始映射与优化映射。每组固定 checkpoint、张量形状、有效帧/reset 语义、目标 part、工具版本和时钟约束；比较结构优化时还固定数值格式。量化实验单列格式与误差，不能把改变精度和改变结构的联合收益归给其中一个因素。无效的历史实现或未生成完整综合报告的运行不能作为零资源基线。

| 内部对照 | 希望证明的效果 | 现有证据与缺口 |
|---|---|---|
| 通用展开索引 → 几何直接寻址 | 索引表示、地址通路及参数访问开销下降 | 11/28 新增同 ZU7EV、同格式的 runtime 索引基线：20 次 CSim 与几何版输出逐字节一致；HLS 周期 4,864,528 → 1,864,720，LUT 81,606 → 81,403，DSP/BRAM不变。331,776 → 54 bytes 只证明表示容量变化，不能称为 BRAM 节省 |
| 几何 ConvIco 无缓存 P1 → 窗口缓存 P1 → 窗口缓存 P2 | 分离权重复用与输出通道并行的周期/资源取舍 | 三版 HLS 与 fusion0 两窗 RTL 证据已具备；P2 更快但增加部分资源，不能写成所有资源均下降 |
| 未折叠 Temporal/LN → corrected folded O1 → O2 | 计算复用降低资源，适度并行恢复吞吐 | 三版有 CSim/CSynth；11/28 O2 双窗 RTL通过，min/avg/max 612,382 / 616,265 / 620,148 cycles；O1已有双窗RTL，未折叠参考尚无RTL。HLS与RTL分列比较 |
| MABA FP32 常驻 → 定点常驻；位置 lane 对照 | 数值误差约束下的状态/权重存储与并行度选择 | 11/28 补齐同 ZU7EV、同四 lane 定点引擎及 epsilon 语义的驻留格式对照：四个103帧场景输出逐字节一致，BRAM18K 65 → 43、LUT 102,514 → 97,372；原生控制测试通过。该FP32驻留基线仍采用定点计算；旧VC707结果只作历史记录 |
| 相同 PL 边界的初始 top → 优化 top | 验证局部收益在集成后仍成立 | 当前只有优化候选的层次综合；历史 BD 的 BRAM/缓存/源码版本不同，不能直接当作受控整链消融。需固定边界重建初始 top，或将论文结论限定于已验证单 IP |

主指标为 LUT、FF、DSP、BRAM、HLS 周期、RTL 事务周期及数值误差；分别标注 HLS 估计、RTL 仿真和 Vivado 层次综合。资源降幅按 `(baseline - optimized) / baseline` 计算，周期改善只在同一测量层级内计算；资源类型不直接相加成一个“总资源节省率”。若两版时钟不同，周期比只说明周期变化，时间收益需另给相同时钟假设或实现时钟。功耗估计可作补充，不列为本阶段必要结果。

完整自对照表、来源与待补实验见 [硬件结果与内部消融](THESIS_HARDWARE_RESULTS.md)。

2026-11-28 实验设计、源码/输入身份、primary XML、RTL报告与机器可读汇总见 [本轮补充实验](feature_maba/accelerator/artifacts/thesis_supplement_20261128/RESULTS.md)。ConvIco 四级消融已用同一计算源码重新完成20次CSim及综合，输出逐字节一致；P1/P2综合资源和周期复现旧结果。图表见 [内部消融图](feature_maba/accelerator/artifacts/thesis_supplement_20261128/figures/pl_internal_ablations.svg)。

本轮cached P2 + corrected Temporal O1 + MABA4的227帧/39窗数值回归也已完成：输出全部finite、valid=0与4/1帧尾窗检查及三录音reset重放通过；39份MABA输出与11/20无缓存参考逐字节一致，离线冻结readout的DOA最大坐标误差为1.0243058e-4。录音之间独立reset后分进程运行，同一录音内部保持严格串行；这是软件CSim提速，不计作PL性能收益。

## 1. 网络边界与 PL 主架构

冻结模型从预计算 PHAT 特征开始，经过 R2 learned frontend 与 PoolIco 进入 R1 主干。R1 包含四个 fusion block 和一个 final block；随后是 pre-readout FeatureMABA，最后经 readout 输出 DOA。

本论文硬件主视图采用：

    PS / DDR
      PHAT 特征准备、R2 frontend、R2→R1 PoolIco
            │ R1 feature window [T=6,C=8,R=6,charts=5,H=2,W=4]
            ▼
    ZU7EV PL 候选
      ConvIco P2 → causal Temporal MAC + LayerNorm
           └──── 按 block 0…4 顺序重复调用 ────┘
            → MABA（4 个位置 lane）
            │ [T=6,C=8,P=240] refined feature
            ▼
    PS / DDR
      channel projection → region max → CleanVertices → SoftArgMax → DOA

每帧空间位置数为

$$P=R\times charts\times H\times W=6\times5\times2\times4=240.$$

五层顺序复用一套 ConvIco IP 和一套 Temporal/LN IP，不共享模型参数：每一层保留自己的 ConvIco/Temporal 权重、LayerNorm 参数和因果历史。ZU7EV Temporal IP 以 block_index 选择五组静态 history bank；MABA wrapper 的 state、causal-convolution history 和量化权重也由 PL 静态存储跨窗口保留，weights 在 reset 窗口装载。录音开始时 reset；同一录音的窗口间延续有效状态；valid_frames 标识尾窗有效帧。

当前 hierarchy 含一个 ConvIco P2 IP、一个 Temporal/LN O1 IP 和一个 MABA4 IP。AXI feature SmartConnect 与 256 KiB BRAM scratch 已进入 synthesis；feature IP 访问 slot 的地址序列仍需 PS runtime 提交。现有 AXI sequencer 只按外部 AXIS descriptor 执行寄存器写入和状态轮询，本身不会自动生成五层调度。状态存储已在 Temporal/MABA HLS IP 中声明为静态存储，独立 IP 报告包含其资源；split-chain 已验证软件状态延续，但**多 IP 整链 RTL co-sim、PS/DDR shell、hold 修复及布局布线均未完成**。

![IFAN-Edge PL 系统级数据通路](ifan_edge_pl_system_architecture.svg)

## 2. 算子映射与数学论证

### 2.1 IcoConv：从展开核索引到几何地址生成

IcoConv 的模型定义保留六个方向、球面七邻域和原有 PadIco/极点/顶点规则。展开实现通过索引张量查询输入方向和核 tap；C8/R6 的通用索引形状为

$$[C_{out}=8,R_{out}=6,C_{in}=8,R_{in}=6,9,4].$$

原始生成关系使这些索引不必作为独立大表存储。对输出通道 co、输出方向 ro、输入通道 ci、输入方向 ri、位置 p，可把核计算写成

$$
Y[co,ro,p]=b[co]+
\sum_{ci}\sum_{ri}\sum_{k\in\mathcal K_7}
W[co,ci,(ri-ro)\bmod 6,\pi(ro,k)]\,
\operatorname{Pad}(X)[ci,ri,p+\Delta_k].
$$

其中，方向循环移位来自原来的方向变换；π(ro,k) 是由 ro 和 tap k 决定的核重排；Δk 是原 3×3 邻域的位置偏移；\(\mathcal K_7\) 是七个有效 tap。将原展开表中每项代入这些生成关系，得到相同的权重地址与输入坐标。因此在**实数算术下**这是索引表示和地址调度的等价重写，之后仍执行原 PadIco、极点平滑和输出顶点处理。

对该模型，展开 int32 索引含 82,944 个整数，占 331,776 bytes；几何方向表只需 6×9 个 int8，即 54 bytes，并可由地址算术得到方向循环置换。这个 6,144 倍是**索引表示容量比**，不是实测 BRAM/LUT 节省比。七个 tap 相比显式九 tap 少两个乘加项；若 HLS 原实现已消除零 tap，则不能据此再推断周期加速。

P2 在窗口调用开始时读取/缓存卷积权重，之后在输出位置遍历中复用。它不是录音级常驻权重：当前接口仍在每次调用通过 AXI 参数端口读入权重。量化改变了舍入与饱和行为，所以几何恒等式不自动保证逐位相同；验收仍依赖真实 B0 golden、C/RTL 对齐。

### 2.2 Temporal/LN：因果历史与折叠 MAC

给定 ConvIco 后、经 ReLU 的特征 \(x_{ci,p,t}\)，五抽头因果 Temporal 卷积为

$$
v_{co,p,t}=b_{co}+
\sum_{ci=0}^{7}\sum_{k=0}^{4}w_{co,ci,k}\,
x_{ci,p,t-4+k},
$$

其中 \(t-4+k<0\) 的样本来自该 block 自己保留的四帧历史。实现按输入通道和 tap 顺序复用 MAC，再做原网络定义的 LayerNorm 与可选 ReLU；fusion block 启用 ReLU，final block 关闭。

折叠前后实数函数相同，但资源和 latency 不同。审计发现工作区曾有一版将累加器初始化放在时间循环之外，导致同一窗口内不同帧串行累加，完整 T=6 CSim 失败；现已把 bias 初始化放回每个有效帧，并用五个 block × 四窗回归。修正版 OC=1 的 CSim 最大误差 2.23875e-4，fusion0 两窗 RTL co-sim 通过。修正版 O1 相对未折叠参考：LUT 从 124,082 降到 25,496（约 −79.5%），DSP 从 151 降到 34（约 −77.5%），worst-case cycles 从 458,201 增至 859,549（约 +87.6%），因此是资源收敛选择而非加速结论。OC=2 修正版全 block T=6 CSim 通过，CSynth 为 592,669 cycles、28,667 LUT、37 DSP、134 BRAM18K、3.650 ns estimated period；11/28 fusion0 双窗 RTL co-sim 通过，latency min/avg/max 为 612,382 / 616,265 / 620,148 cycles，max node error 1.00136e-4。O2 尚未进入集成 hierarchy。

此 R1 IP 的 AXI feature/weight 输入和 feature 输出仍为 `float data_t`。ConvIco MAC 内部将样本、权重和累加分别量化到 18/4、20/4、40/18。Temporal folded MAC 从 float feature 直接转入 40/18 accumulator，权重为 20/4；时间历史以 24/8 `act_t` 保存。R1 LayerNorm 的均值/方差和使用 40/18 `acc_t` 累加，方差随后转回 float，再以 float 加入模型 epsilon `1e-5` 并执行倒平方根与 affine 运算。因而不能把该 R1 hierarchy 描述成全链定点设计；MABA 则使用独立的 42/16、36/12 方差/倒平方根工作格式。

### 2.3 MABA：收缩递推与有限窗口定点误差

按训练模型的符号，令 \(\beta_t=\operatorname{sigmoid}(-g_t)\)。单位置、单状态通道的更新为

$$
h_t=(1-\beta_t)h_{t-1}+\beta_tq_t
   =h_{t-1}+\beta_t(q_t-h_{t-1}).
$$

第二种写法是代数恒等式，将两次加权状态乘法化为候选差值的一次门控乘法。对实数 \(\beta_t\in[0,1]\)，更新是 \(h_{t-1}\) 与 \(q_t\) 的凸组合；若候选值有界，精确状态保留在初值与候选值的凸包中。

记定点候选、门控和状态为 \(\hat q_t,\hat\beta_t,\hat h_t\)，并令 \(\eta_t\) 覆盖最终更新舍入，则三角不等式给出逐分量误差递推：

$$
E_t\le(1-\beta_t)E_{t-1}
+\beta_t|q_t-\hat q_t|
+|\beta_t-\hat\beta_t|\,|\hat q_t-\hat h_{t-1}|
+\eta_t,\quad E_t=|h_t-\hat h_t|.
$$

令右侧后三项之和为 \(\delta_t\)，逐步代入得到有限窗显式界

$$
E_T\le E_0\prod_{i=1}^{T}(1-\beta_i)
+\sum_{j=1}^{T}\delta_j\prod_{i=j+1}^{T}(1-\beta_i).
$$

空乘积取 1。这个界只使用 \(0\le\beta_i\le1\)，不要求门控远离零。若另外能证明整个被讨论的输入域上 \(1-\beta_t\le\rho<1\)，且每步新增误差项 \(\delta_t\le\bar\delta\)，才可进一步写成

$$
E_t\le \rho^t E_0+\bar\delta\frac{1-\rho^t}{1-\rho}.
$$

这表示固定误差注入下的有界状态跟踪，不代表网络训练收敛。冻结 B0 的已导出场景 gate logits 落在 \([-2.314,2.308]\)，由此可在**该已测场景**得 \(\beta_{\min}\approx0.0905\)、\(\rho\approx0.9095\)；不能把这个观测范围外推成任意输入的统一证明。

sigmoid 用 \([-8,8]\) 内 257 点线性插值表，间距 \(h=1/16\)，表函数为 \(\operatorname{sigmoid}(-g)\)。理想实数表的线性插值误差满足

$$
\epsilon_{interp}\le\frac{h^2}{8}\max|f''|<4.70\times10^{-5},\qquad \max|\operatorname{sigmoid}''|=\frac{\sqrt3}{18}.
$$

这只是连续函数的插值误差，不包含 gate-logit 上游误差、表节点量化、位置小数截断和输出量化。实现中 gate logit 先进入 20/7 `act_t`，插值位置使用无符号 20/9（乘 16 后截断），表节点和输出使用 18/1 `gate_t`。在无饱和且输入落在查表区间内时，可以将额外实现误差保守界为：表节点量化不超过 \(2^{-18}\)，位置截断对应的 logit 误差小于 \(2^{-15}\)，输出舍入不超过 \(2^{-18}\)；再加上输入 logit 误差通过 sigmoid 导数上界 \(1/4\) 传播。四场景冻结数据的 gate logits 未触发区间外分支。区间外查表钳位相对精确 sigmoid 的误差上界约 \(3.36\times10^{-4}\)，该界仅说明查表截断，不覆盖上游 logit 误差。

MABA 16 维 LayerNorm 令 \(u=Px\)（P 为去均值投影）、\(s=\sqrt{\|u\|_2^2/16+\epsilon}\)，其中 \(\epsilon=10^{-5}\)。归一化映射的 Jacobian 范数至多 \(1/s\)，含仿射缩放的保守 Lipschitz 上界为 \(\|\gamma\|_\infty/\sqrt{\epsilon}\)。数值误差预算还需加入方差累加、epsilon/r-sqrt、gamma/beta 量化及上游投影误差。

为保留 epsilon，方差通路拓宽为 signed 42/16 方差累加、unsigned 36/12 的方差工作与 rsqrt 输入；倒标准差存回 unsigned 24/10。36/12 有 24 个小数位，可表示 1e-5；若直接以 24/10 加 epsilon，小数位只有 14 位，量化步长 \(2^{-14}\approx6.10\times10^{-5}\)，epsilon 会被舍入为零。已声明输入范围 \(|mixed_i|\le43.84\) 下，中心化平方和满足

$$
\sum_{i=1}^{16}(mixed_i-\bar{mixed})^2\le\sum_{i=1}^{16}mixed_i^2\le16(43.84)^2\approx30{,}752<2^{15}.
$$

所以 signed 42/16 累加器在该声明范围内留有余量；population variance 不超过 \(43.84^2<4096\)，能放入 unsigned 36/12 工作格式。这项范围论证依赖输入/权重界以及每次舍入前不发生饱和。

### 2.4 贡献边界

| 设计内容 | 可支撑的论文表述 | 不应声称 |
|---|---|---|
| IcoConv 几何索引解析化 | 将既有 IcoConv 的方向循环置换与七邻域规则落实为紧凑地址生成，并与局部存储/调度结合 | 发明 IcoConv/球面 CNN，或无测量地宣称等变性与 7/9 周期 |
| Causal Temporal MAC 折叠 | 在算子语义不变下做时间复用，以 latency 换 DSP/LUT | 同时更省资源又更快 |
| 五 block 顺序复用 | 同一算子硬件按不同参数集执行五个 block，保留独立历史 | 权重共享或已完成五层集成 RTL |
| MABA 差分递推与 epsilon-preserving 定点 | 给出恒等式、有限窗误差递推、门控表与 LayerNorm 数值边界 | 无条件收敛，或任意输入不饱和 |
| 网络结构与任务 | 使用冻结 PHAT-only B0、既有 IcoConv、causal backbone 与 pre-MABA 模块 | 将既有网络层次或注意力模块本身归为本硬件工作新发明 |

IcoConv 的球面核与邻接结构来源见 [Icosahedral CNN 论文](https://arxiv.org/abs/1902.04615) 和仓库 [icoCNN 实现](../../../icoCNN-master/icoCNN/icoCNN.py)。冻结 B0 的双分支、共享注意力和 fusion head 可在本地 [`placeholders.py`](../../../IFAN_Edge/ifan_edge/models/placeholders.py) 与 checkpoint 中追溯；该模型文件使用 paper-faithful 描述，但硬件资料没有保存与这份 B0 结构一一对应的原论文引文。因此这里将这些结构明确视作沿用的模型设计，论文作者应在模型来源章节引用实际生成该 checkpoint 的原始工作，不把注意力方法归作本硬件工作的创新。当前 `FeatureMABATemporalRefiner` 的实现可在 [`map_maba.py`](../../../IFAN_Edge/ifan_edge/models/map_maba.py) 查到；它使用本文列出的轻量门控递推，不等同于原始 Mamba 的 selective scan。Mamba 论文只作为 SSM 背景：[Mamba](https://arxiv.org/abs/2312.00752)。本工作要论证的是既有算子的专用实现方式、数值契约和系统调度，而不是重新定义模型来源。

### 2.5 既有 backbone HLS 工作与本轮关系

Layer0、Layer1、Layer2–5 是此前开展的 backbone HLS 工作线。它们说明了设计从层级 IP、部分循环流水到 IcoConv 主干映射的演进；器件、通道规模、kernel 和验证范围与当前 ZU7EV B0 不完全相同，所以只作为历史映射证据，不能累加进当前 PL 资源预算。

| 既有工作 | 已有证据 | 与当前 B0 PL 链路的关系 |
|---|---|---|
| Layer0 历史 IP | XC7K325T；3.692M cycles、3.981 ns、212 BRAM18K、147 DSP、31,363 FF、33,114 LUT | 独立历史层级 IP，不是当前 PHAT-only B0 R1 chain |
| Layer1 历史 IP | 有 native 验证和 partial loop report；未得到完整 top CSynth summary。日志中 partial loop II=1，合并 loop II=4，局部 timing 5.896 ns | 不作完整 IP 的周期/资源结果 |
| Layer2–5 C32/T52 | XC7K325T；261.687M cycles、4.209 ns、64 BRAM18K、72 DSP、43,639 FF、69,382 LUT | 旧形状的 IcoConv kernel，提供主干硬件起点，不能直接代表 C8/T6 |
| Layer2–5 C8/T6 smoke | 参数化 synthetic native/CSim/CSynth 路径 | 仅验证参数化构建，不是 B0 权重与场景精度证据 |
| 当前 B0 R1 五个 block | 五个同型 R1 block 按序调用 ConvIco 与 Temporal/LN 两类 IP；每块权重、norm 与 history 独立；之后接 MABA | 当前 C8/T6 几何映射、P2、folded Temporal 与四 lane MABA 的目标链路；证据见下表 |

当前可论证的方法增量位于“既有 IcoConv/causal backbone 的几何地址化、MAC 资源复用、跨窗状态数值契约与目标器件数据路径”的结合。Layer0/1 历史结果不改变这个新颖性边界。

![ConvIco、Temporal/LN 与 MABA 的算子内部数据通路](ifan_edge_pl_operator_datapath.svg)

## 3. 当前实现证据

各资源数字只在同一 part、top 和配置内解读。独立 IP 资源不可直接相加替代 hierarchy 资源。

| 设计/证据 | 器件与配置 | 结果 | 证据边界 |
|---|---|---|---|
| ConvIco 原实现 | ZU7EV，5 ns | HLS 1,864,720 cycles/window；RTL 两次事务 2,349,743 / 2,349,858 cycles | 单 IP fusion0；非整链；[CSynth 摘要](feature_maba/accelerator/artifacts/r1_convico_task1/CSYNTH_RESULTS.md) · [RTL 结果](feature_maba/accelerator/artifacts/r1_convico_task1/rtl_cosim_two_windows/RESULTS.md) |
| ConvIco P2 | ZU7EV，输入18/4、权重20/4、输出24/8、OC并行2 | HLS 464,457；RTL 467,660 cycles/window；3.650 ns估计；98,826 LUT / 45,626 FF / 96 DSP / 114 BRAM18K | HLS 约 4.015× 对原始 HLS cycles；RTL约 5.02× 对原始RTL transaction。RTL仅两个连续 fusion0 窗口；[HLS/RTL 与 hierarchy 结果](feature_maba/accelerator/artifacts/integrated_zu7ev_p2_pingpong_bram_synth_20261119/RESULTS.md) |
| Temporal/LN folded v1（归档） | ZU7EV，5 ns，OC factor 1 | 823,069 HLS cycles；3.650 ns估计；25,439 LUT / 11,243 FF / 34 DSP / 133 BRAM18K | 独立归档 IP；[v1 CSynth](feature_maba/accelerator/artifacts/r1_temporal_norm_task1/folded_synth/CSYNTH_RESULTS.md) · [v1 双窗 RTL](feature_maba/accelerator/artifacts/r1_temporal_norm_task1/rtl_cosim_two_windows/RESULTS.md) |
| Temporal/LN folded O1（当前修正版） | ZU7EV，FP32 feature boundary、20/4 weight、40/18 accumulator、history 24/8、OC factor 1 | 859,549 HLS cycles；RTL 双窗 latency min/avg/max 863,902 / 867,785 / 871,668 cycles；3.650 ns estimated；25,496 LUT / 11,209 FF / 34 DSP / 133 BRAM18K | 五 block × 四窗 T=6 CSim max error 2.23875e-4；fusion0 双窗 RTL max error 1.00136e-4；[本轮复跑记录](feature_maba/accelerator/artifacts/r1_temporal_norm_task1/folded_afterfix_20261120/RESULTS.md) |
| Temporal/LN folded O2（修正版候选） | 同一 ZU7EV fixed-point contract、OC factor 2 | 592,669 HLS cycles；3.650 ns estimated；28,667 LUT / 12,010 FF / 37 DSP / 134 BRAM18K | 五 block × 四窗 T=6 CSim max error 2.23875e-4；11/28 fusion0 双窗 RTL pass，latency 612,382 / 616,265 / 620,148 min/avg/max；未进入 P2 hierarchy；[新RTL报告](feature_maba/accelerator/artifacts/thesis_supplement_20261128/temporal_o2_rtl/cosim.rpt) |
| MABA 4-lane | ZU7EV，ACT20/7、W16/3、ACC40/14、state18/6、gate18/1、方差42/16、work36/12、rsqrt存储24/10 | 466,408 HLS cycles；3.650 ns估计；97,372 LUT / 53,179 FF / 230 DSP / 43 BRAM18K | 独立 MABA top；[CSynth XML](feature_maba/accelerator/artifacts/zynq_maba_candidate_synth/zu7ev_ffvc1156_2e_l4/csynth.xml)、[四场景 CSim](feature_maba/accelerator/artifacts/zynq_maba_candidate_synth/zu7ev_ffvc1156_2e_l4/CSIM_RESULTS.md) 与 scene1 双窗 RTL co-sim；四场景 max feature error 1.1771e-3 |
| 五个 R1 block + MABA split-chain（11/20归档） | 冻结 checkpoint；227 帧、39 窗；OC=2 ConvIco（该次未启用窗口权重缓存宏）、corrected Temporal O1 + 4-lane MABA | HLS CSim 39/39 窗通过；DOA max coordinate error 1.0243058e-4、RMSE 2.0267e-5；MABA feature max error 2.6321e-3；valid=0 不推进状态、尾窗无效帧为零、reset replay bit-exact | 全录音software CSim；该次未启用cache，不替代下行的最终缓存配置回归；[旧运行](feature_maba/accelerator/artifacts/shared_split_csim_227_o1_afterfix_20261120/RESULTS.md) |
| cached P2 + corrected Temporal O1 + MABA4（11/28新增） | 同一checkpoint与数值格式，开启IFAN_R1_CACHE_CONV_WEIGHT=1；三录音227帧/39窗 | 全部输出finite、尾窗为零、valid=0检查及reset重放通过；39份输出与无缓存参考逐字节一致；DOA max coord 1.0243058e-4、RMSE 2.0266835e-5 | 软件CSim及同一可执行程序的独立录音重放；不是整链RTL/集成事务时延；[结果](feature_maba/accelerator/artifacts/thesis_supplement_20261128/cached_chain_o1_parallel/doa_report.json) |
| P2 feature-BRAM hierarchy + corrected Temporal O1 | ZU7EV，Conv P2 + Temporal O1 + MABA4 + SmartConnect/sequencer + 256 KiB scratch | 133,521 LUT / 111,284 FF / 366 DSP / 175 BRAM tiles；57.95% / 24.15% / 21.18% / 56.09% | Vivado 2024.2 synthesis。setup WNS +1.309 ns；hold WHS −0.269 ns，14,713 failing endpoints；导出 IOB 530/360 (147.22%)。AXI 地址事务未 co-sim；[当前 O1 hierarchy 归档](feature_maba/accelerator/artifacts/integrated_zu7ev_p2_temporal_o1_synth_20261120/RESULTS.md) |
| P2 feature-BRAM hierarchy v1 snapshot | 11/19 archived Temporal v1 package | 133,530 LUT / 111,303 FF / 366 DSP / 175 BRAM tiles；57.96% / 24.15% / 21.18% / 56.09% | 历史综合与功耗结果仍保留作对照；不得与 O1 周期或功耗交叉组合；[v1 hierarchy](feature_maba/accelerator/artifacts/integrated_zu7ev_p2_pingpong_bram_synth_20261119/RESULTS.md) |

MABA 的 466,408-cycle 数来自 ZU7EV 4-lane HLS report，文件 SHA-256 为 92a5af4b48f331f0b2bf4234f56da634e711bea8026bd8c9c4f1f801eb94d0ba，配置为 ACT20/7、W16/3、ACC40/14、方差累加42/16、work/rsqrt输入36/12、倒标准差24/10。当前 O1 hierarchy 中 MABA IP 包 SHA-256 为 1ecdcf22250453332e8e44f88defd656dc1fa56076a6ba0bae0e9443b1fb7a4c。Temporal v1 的归档 source hash 是 a12301c80695a5b8012de08346ceab7149ec407f236a9e6f214eae9c2dafedb0；当前修正版源 hash 是 be644681eb472e62acaaebbd3f17c4bd228d70a037585cf84de61789980b319a。VC707 range-guarded 4-lane 的 569,932 cycles 是另一器件、另一 HLS 目标的历史结果，不替代这里的 ZU7EV latency。

当前 O1 P2 hierarchy 尚无 PS/DDR board shell、placement/routing、hold closure 或 multi-IP RTL co-simulation。3.650 ns 是单 IP HLS estimated period，5 ns 是 hierarchy 目标约束；都不是板上 achieved clock。

### 周期拼接估算的用途与限制

五个 ConvIco P2、五个 folded Temporal/LN 和一个 MABA4，按独立 IP worst-case、39 个完整六帧窗口拼接：

$$
39\,[5(464457+859549)+466408]\times5\,\mathrm{ns}
=276371082\ \mathrm{cycles}\times5\,\mathrm{ns}
\approx1.3819\,\mathrm{s}.
$$

这只是 standalone HLS latency 的 PL 周期预算，尾窗仍按完整六帧算，未建模 DMA/DDR 仲裁、控制气泡或实际集成事务。它不是可部署系统 latency，也不能与 GPU 结果相除形成 speedup。若用 O2 的 592,669 cycles 替换 O1，standalone 拼接预算约 1.1216 s/227帧；该 O2 候选已有独立双窗 RTL，但尚未进入 hierarchy。

| 预算阶段 | 每窗口拼接 cycles | 占 PL 计算预算 |
|---|---:|---:|
| 5× ConvIco P2 | 2,322,285 | 32.77% |
| 5× folded Temporal/LN O1 | 4,297,745 | 60.65% |
| MABA 4-lane | 466,408 | 6.58% |
| 总计 | 7,086,438 | 100% |

这个 standalone 预算将 Temporal/LN 显示为最大周期项；OC=2 的 standalone HLS 预算约 1.1216 s/227帧，11/28独立双窗RTL已通过，但未进入任何 hierarchy。若后续采用 O2，应重建相应集成候选并测集成事务周期。两个数字都是目标时钟下的预算，不证明可达到 GPU 实时性能。

## 4. 历史跨平台与功耗记录（辅助材料）

2026-11-28 起，下列数据不作为硬件主对照或验收门槛；本阶段的主评价采用第 0 节的 PL 内部对照。

RTX 6000 的整网基线为 227 帧约 52.423 ms，边界是“预计算特征输入→DOA”，含 H2D、完整 B0 forward 和同步 D2H。另一次 RTX 6000 子链结果为 21.395 ms/227帧，边界是“PoolIco R1 feature→五个 R1 block→MABA feature”。子链没有 R2 与 readout；两项不能直接相减、相除或作为同一个吞吐任务比较。精确计时信息见 [GPU 子链测量归档](feature_maba/accelerator/artifacts/rtx6000_nodes_pl_energy_20261120/RESULTS.md)。

当前 corrected O1 hierarchy 的 Vivado vectorless power scan 为 3.675/3.688/3.712 W。这是综合网表在不同外部输入 toggle 假设下的片上估计；没有 workload SAIF、实现时钟树或目标板，不是 PL 实测平均功率，也不等于每次推理能量。RTX 6000 NVML 功率积分与累计能量计的诊断差异约 18–20%，能耗质量检查未通过。GTX 1650 与 FPGA 板级功耗尚无有效测量。详见 [本轮 PL 功耗假设扫描](feature_maba/accelerator/artifacts/pl_energy_assessment_20261120/RESULTS.md)、[GPU/PL 比较口径](PL_GPU_COMPARISON_METHOD.md)。

因此当前可报告的是算子等价推导、定点误差分析、单 IP 资源/周期、split-chain 软件 CSim 结果及 hierarchy synthesis 资源。**当前没有已验证的 ZU7EV/GPU 加速比或 FPGA/GPU 能效比。**

## 5. 当前收尾任务与结论范围

1. ConvIco几何/缓存/并行与MABA驻留表示的同器件受控基线已补齐，见本轮归档；Temporal已有资源取舍与O1/O2双窗RTL。继续按实际证据限定HLS、单IP RTL与集成结果，不将独立IP资源相加。
2. 最终cached P2 + corrected Temporal O1 + MABA4的227帧/39窗数值回归已通过，补齐旧运行未开启缓存的配置缺口；39份输出与旧参考逐字节一致。若再改数值格式、状态语义或Temporal候选，须重新验证相应配置。
3. 根据最终资源/周期取舍选定 O1 或 O2；O2已补独立双窗RTL，但若替换集成O1，仍须补同配置整链数值回归和集成报告。验证连续窗口、reset、valid=0、4/1帧尾窗及误差门限。
4. 若论文主张完整 PL 链路，使用仿真存储与命令激励验证 feature scratch、AXI 事务、五层调度及状态保持，并对同边界初始/优化 top 取得综合与事务结果。该工作不依赖实际 PS 软件或上板；若仅完成单 IP 证据，结论限定为算子级优化。
5. 分开报告综合与实现时序。当前 hold 未闭合、wrapper IOB 超限仍如实保留；若补 place/route，先使用适合 PL 实现的封装处理外露总线，不把完成 PS shell 作为当前论文仿真工作的前置条件。无实现结果时不宣称 achieved Fmax、完整部署或板级性能。

## 证据与复现索引

- [R1 主干方法与新颖性边界](BACKBONE_METHOD_POSITION.md)
- [MABA 误差界、定点格式和范围](feature_maba/accelerator/OPERATOR_METHOD.md)
- [单节点与 GPU 比较](PL_NODE_BENCHMARK_RESULTS.md)
- [ZU7EV corrected O1 P2 hierarchy 报告](feature_maba/accelerator/artifacts/integrated_zu7ev_p2_temporal_o1_synth_20261120/RESULTS.md)
- [227 帧 4-lane split-chain CSim](feature_maba/accelerator/artifacts/shared_split_csim_227_l4/RESULTS.md)
- [完整硬件证据页](HARDWARE_EVIDENCE.md)
