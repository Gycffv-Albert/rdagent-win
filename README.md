# RD-Agent-Win

一个受 Microsoft [RD-Agent](https://github.com/microsoft/RD-Agent) 启发的 **Windows 原生自动因子研究 MVP**。

目标不是完整复刻 RD-Agent，而是保留它最核心的研究闭环，并去掉 WSL、Docker、Qlib 和 Linux 依赖：

```text
提出因子假设 -> 生成候选因子 -> 计算因子值 -> 样本内/验证集评估
             -> 根据反馈选择下一批候选 -> 保存实验记录和知识库
```

## 特点

- **Windows 原生**：纯 Python，无需 WSL、Docker、Qlib 或 Linux。
- **安全因子模板**：不执行 LLM 生成的任意代码，只组合预定义、可审计的价量因子。
- **离线可跑**：内置合成 OHLCV 数据，几分钟内可以完成一次完整演示。
- **支持真实数据**：CSV / Parquet 面板数据。
- **研究闭环**：每轮根据历史得分调整下一轮候选家族和参数。
- **完整输出**：因子排行榜、实验轨迹、知识库、最佳因子值和中文报告。
- **可选 LLM**：通过 OpenAI 兼容接口生成候选，失败时自动回退到确定性策略。

## 快速开始

在当前仓库中直接运行：

在文件资源管理器中双击 `run_demo.cmd`，或者在终端执行：

```powershell
cd "C:\Users\唐瑞廷\Desktop\垦禾私募实习\rdagent-win"
.\run_demo.cmd
```

也可以指定轮数和每轮候选数：

```powershell
.\run_demo.cmd -Rounds 6 -BatchSize 8
```

`run.ps1` 会自动优先使用同级目录的 `.venv-qmt` 环境；如果不存在，则使用系统 `python`。

## 可视化界面

双击：

```text
run_ui.cmd
```

或执行：

```powershell
.\run.cmd ui --open
```

浏览器会打开：

```text
http://127.0.0.1:8765
```

界面支持：

- 查看历史运行记录；
- 查看候选因子、通过数量和最佳因子；
- Top 因子得分柱状图；
- 训练/验证/测试 Rank IC 对比；
- 最佳因子多头累计收益曲线；
- 搜索和浏览完整因子排行榜；
- 查看研究简报；
- 在网页内直接启动合成数据演示或真实数据挖掘；
- 可选 DeepSeek / OpenAI 兼容 LLM；勾选后可直接在网页输入 API Key，仅用于本次运行，不写入磁盘。

![Dashboard](docs/screenshots/dashboard.png)

默认只监听本机 `127.0.0.1`，不会把服务暴露到局域网。
## 使用真实数据

### 数据格式

CSV 或 Parquet，至少包含：

```text
date,instrument,close
```

推荐包含：

```text
date,instrument,open,high,low,close,volume,amount
```

使用规模、换手率和中性化因子时，还需要：

```text
float_mv      流通市值，建议单位为万元
turnover      换手率
amount        成交额
```

示例：

```csv
date,instrument,open,high,low,close,volume,amount
2024-01-02,000001.SZ,10.1,10.3,10.0,10.2,1000000,10200000
2024-01-02,600000.SH,7.1,7.2,7.0,7.15,800000,5720000
```

要求：

- `date`：交易日；
- `instrument`：证券代码或标的名称；
- 截面因子评估至少需要 2 个标的；
- 建议至少 120 个交易日，完整演示默认约 520 个交易日；
- 缺失 `open/high/low` 时会用 `close` 补齐；
- 缺失 `volume` 时交易量类因子会退化；
- 缺失 `amount` 时使用 `close * volume`。

### 运行

```powershell
.\run.ps1 mine --data "C:\path\to\your_panel.csv" --rounds 6 --batch-size 8
```

Parquet 同样支持：

```powershell
.\run.ps1 mine --data "C:\path\to\your_panel.parquet"
```

## 常用命令

```powershell
# 生成一份合成数据
.\run.ps1 generate-data --output data\demo_ohlcv.csv

# 运行内置演示
.\run.ps1 demo --rounds 6 --batch-size 8

# 在真实数据上挖掘
.\run.ps1 mine --data data\your_panel.csv --rounds 10 --batch-size 8

# 指定输出目录
.\run.ps1 mine --data data\your_panel.csv --output runs\my_factor_research
```

## 开放式安全 DSL（默认）

当前版本不再局限于固定因子数量。默认生成器 `dsl` 会使用安全表达式空间，通过种子、自动变异和公式交叉持续生成新因子：

```powershell
.\run.cmd mine `
  --data data\your_panel.csv `
  --rounds 10 `
  --batch-size 10 `
  --generator dsl
```

如需只使用原来的固定模板库：

```powershell
.\run.cmd mine --data data\your_panel.csv --generator template
```

### 支持的表达式

DSL 允许变量：

```text
open, high, low, close, volume, amount,
turnover, float_mv, market_cap_rank, pb, ret
```

支持算子包括：

- 时间序列：`shift`、`delta`、`ts_mean`、`ts_std`、`ts_sum`、`ts_min`、`ts_max`
- 时序统计：`ts_rank`、`ts_skew`、`ts_kurt`、`ts_corr`、`ts_cov`、`decay_linear`
- 截面处理：`cs_rank`、`cs_zscore`、`cs_demean`、`neutralize`
- 数学处理：`abs`、`sign`、`log`、`sqrt`、`exp`、`clip`、`where`、`min`、`max`

示例：

```text
-1 * ts_std(ret, 10)

cs_rank(-1 * amount / ts_mean(amount, 20))

neutralize(-1 * ts_rank(volume / ts_mean(volume, 40), 5))

ts_corr(ret, delta(volume, 1) / shift(volume, 1), 10)
```

DSL 不执行任意 Python 代码，禁止导入、属性访问、下标、Lambda、推导式、赋值和未知函数。

### 自动变异

每一轮结束后，系统会从表现较好的公式出发自动执行：

- 窗口替换；
- 算子替换；
- 变量替换；
- 外层函数包装；
- 因子公式交叉；
- 符号翻转。

例如：

```text
-1 * ts_std(ret, 10)
→ cs_rank(-1 * ts_std(ret, 10))
→ -1 * ts_rank(ret / ts_mean(ret, 20), 5)
```

### 因子去重

默认相关性阈值为 `0.95`。如果新因子与已有因子的绝对相关系数达到阈值，会被标记为重复并淘汰：

```powershell
.\run.cmd mine `
  --data data\your_panel.csv `
  --generator dsl `
  --dedup-threshold 0.95
```

结果文件中会包含：

```text
duplicate_of
max_correlation
```

### LLM 公式生成

勾选“使用 LLM 提议”并选择 `dsl` 生成器后，LLM 会直接提出新的 DSL 表达式。表达式仍必须通过白名单校验，不能执行任意代码。

如果 LLM 不可用或返回无效公式，系统会自动回退到本地变异生成器。
## 可选 LLM 模式

默认不需要任何 API。LLM 只负责从允许的因子家族和参数窗口中选择候选，不能注入或执行任意代码。

### 在可视化界面中输入

启动 `run_ui.cmd` 后，在左侧“新建实验”中：

1. 勾选“使用 LLM 提议”；
2. 服务商选择 `DeepSeek`；
3. 在“API Key（仅本次运行）”中粘贴 Key；
4. 点击“启动实验”。

界面输入的 Key 只通过本机 `127.0.0.1` 发送给本地服务，不写入配置文件，也不会提交到 Git。提交后输入框会自动清空。

### DeepSeek API（命令行）

推荐显式使用 DeepSeek：

```powershell
$env:DEEPSEEK_API_KEY = "sk-your-deepseek-key"
.\run.cmd mine --data data\your_panel.csv --llm --provider deepseek
```

默认配置：

```text
API Base: https://api.deepseek.com/v1
Model:    deepseek-chat
```

也可以指定推理模型：

```powershell
.\run.cmd mine --data data\your_panel.csv --llm --provider deepseek --model deepseek-reasoner
```

或者使用自定义兼容地址：

```powershell
.\run.cmd mine --data data\your_panel.csv --llm `
  --provider deepseek `
  --api-base "https://api.deepseek.com/v1" `
  --model "deepseek-chat"
```

### OpenAI 或其他兼容服务

```powershell
$env:RDAGENT_WIN_API_KEY = "your-key"
$env:RDAGENT_WIN_API_BASE = "https://api.openai.com/v1"
$env:RDAGENT_WIN_MODEL = "gpt-4o-mini"
.\run.cmd mine --data data\your_panel.csv --llm --provider openai
```

也兼容以下变量：

```text
RDAGENT_WIN_API_KEY
RDAGENT_WIN_API_BASE
RDAGENT_WIN_MODEL
OPENAI_API_KEY
OPENAI_API_BASE
CHAT_MODEL
DEEPSEEK_API_KEY
```

`--provider auto` 是默认值。只设置 `DEEPSEEK_API_KEY` 时，系统会自动选择 DeepSeek、`deepseek-chat` 和官方 API 地址。

## 因子家族

当前内置 21 个原始因子家族：

- Log market cap：对数流通市值
- Market-cap rank：截面市值分位
- PB low：低市净率因子
- PB rank：低 PB 截面排名
- PB relative：PB 相对自身历史均值
- PB change：PB 窗口变化
- Turnover：平均换手率
- Turnover volatility：换手率波动
- Amount liquidity：成交额流动性
- Momentum：价格动量/反转
- Volatility：已实现波动率
- Volume shock：异常成交量
- Moving-average gap：均线偏离
- Intraday range：日内振幅
- Close location：收盘价在日内区间中的位置
- Overnight gap：隔夜跳空
- Intraday return：日内收益
- Amihud illiquidity：简化非流动性
- Volume momentum：成交量变化
- Price-volume correlation：价量相关性
- High-low breakout：阶段高低点突破


PB 因子在计算前只保留 `pb > 0` 的样本，负 PB 和零 PB 会转为缺失值。内置定义如下：

```text
pblow_w = rolling_mean(-log(pb), w)
pbrank_w = rolling_mean(cs_rank(-pb), w)
pbrel_w = -(pb / rolling_mean(pb, w) - 1)
pbchg_w = pb / pb.shift(w) - 1
```

每个家族会测试 `3/5/10/20/40` 日窗口，共 105 个原始候选。

## 市值/流动性中性化

使用 `--neutralize` 后，程序会为非规模因子额外生成中性化版本：

```text
factor_residual = factor - beta_size * log(float_mv)
                       - beta_liquidity * log1p(amount)
```

回归按每个交易日分别做横截面估计，只使用当日已知的流通市值和成交额，不引入未来数据。

```powershell
.\run.cmd mine --data data\your_panel.csv --rounds 10 --batch-size 10 --neutralize
```

网页界面也可以勾选“市值 / 流动性中性化”。启用后候选数量从 105 增加到 185，其中 80 个是原始价量及估值因子的中性化版本。

规模、市值分位、换手率和成交额流动性本身不再重复做中性化。

## 交易手续费

默认单边手续费率为：

```text
0.0001（万分之一）
```

当前策略只做多：

```text
信号日：收盘后计算因子
买入：下一交易日开盘
卖出：再下一交易日开盘或收盘
组合：做多因子排名最高的 20%，等权持有
```

手续费按每次买入和卖出分别计费：

```text
首次建仓费用 = 手续费率 × 1
后续调仓费用 = 手续费率 × (买入成交比例 + 卖出成交比例)
净收益 = 毛收益 - 交易费用
```

可通过命令行调整：

```powershell
.\run.cmd mine --data data\your_panel.csv --fee-rate 0.0001
```

网页界面中也可以直接填写“单边手续费率”。

结果中会分别输出：

```text
gross long-only return
transaction cost
net long-only return
turnover
```

注意：当前只统一计入每次买卖的手续费，未额外区分印花税、滑点和冲击成本。
## 评估方法

默认按时间切分：

- 训练集：60%
- 验证集：20%
- 测试集：20%

主要指标：

- Rank IC：每日横截面 Spearman 相关；
- ICIR：IC 均值 / IC 标准差，报告年化版本；
- IC 胜率；
- Top 20% 等权多头收益；
- 多头组合换手；
- 因子覆盖率；
- 综合得分。

筛选仅使用训练集和验证集。测试集结果写入报告，但不参与候选排序；LLM 反馈和因子去重也只使用训练/验证期数据。

## 输出文件

每次运行会在 `runs\<timestamp>\` 下生成：

| 文件 | 说明 |
|---|---|
| `results.csv` | 全部候选因子的指标排行榜 |
| `trace.jsonl` | 每轮候选和反馈轨迹 |
| `knowledge.json` | 入选因子知识库 |
| `summary.md` | 中文研究报告 |
| `best_factor.csv` | 最佳因子的时间序列和对齐后的执行收益 |
| `config.json` | 运行参数和数据概况 |
| `demo_ohlcv.csv` | 仅演示模式生成的数据 |

## 安装为包

如果希望使用 `rdagent-win` 命令：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
rdagent-win demo
```

## 与完整 RD-Agent 的差异

这个版本刻意缩小了范围：

| 能力 | RD-Agent | RD-Agent-Win |
|---|---|---|
| 运行平台 | Linux | Windows / Linux |
| Docker/WSL | 需要 | 不需要 |
| Qlib | 原生集成 | 未集成 |
| 因子代码 | LLM 自动生成并执行 | 安全模板组合 |
| 模型研发 | 支持 | 暂不支持 |
| 论文复现 | 支持 | 暂不支持 |
| LLM | 核心 | 可选 |
| 实盘交易 | 否 | 否 |

## 风险提示

这是研究原型，不是可交易策略生成器。正式使用前必须补充：

- 交易成本、滑点和冲击成本；
- 行业中性化和更严格的风格中性化；
- 数据泄漏与未来函数检查；
- 多重检验和过拟合控制；
- 不同市场阶段的稳健性检验；
- 样本外滚动验证；
- 容量、风控和合规约束。
