# prism-infer 前端与桌面端设计规范（DESIGN.md）

> **适用范围**：`apps/web` 与 `apps/desktop`（Web 与 Tauri 桌面共享界面）  
> **视觉基线**：**纯黑白单色系（Pure Monochrome B&W）· 零彩色 · 高对比精密仪器美学**  
> **唯一真源**：本文档为 `prism-infer` 唯一视觉规范真源；Wave 0B 负责将其精确落盘至 `apps/web/src/shared/styles/tokens.css`，所有界面组件一律引用语义 CSS 变量。

---

## 1. 视觉原则与纯黑白纪律

1. **零彩色（Zero Chromatic Color）**：全界面严格保持纯黑白与中性灰度（Light / Dark 均不使用任何色相或低饱和染色），仅通过**明度阶梯、边框线型（实线 / 虚线 / 双线）、反色填充与图形形态**建立信息层级与状态区分。
2. **极简高对比**：以极致清晰的轮廓线、明确的正负空间与反色主操作取代阴影堆砌与装饰性渐变。
3. **数值优先可读性**：面向推理延迟（TTFT / TPOT）、吞吐量与显存/内存水位（VRAM / RAM / NVMe）场景，数字统一启用等宽对齐（`tabular-nums`），确保实时刷新不抖动。
4. **明暗独立校准**：Light 模式以纯白画布与 `#0A0A0A` 深黑墨字保持锐利印刷感；Dark 模式以纯黑画布 `#000000` 配合 `#0D0D0D` / `#141414` 阶梯灰面与 `#FAFAFA` 高亮前景。

---

## 2. 语义色彩 Token（Light / Dark 纯黑白双模式）

### 2.1 画布、前景、边框与交互主色

| 语义 Token | Light Mode | Dark Mode | 语义用途 |
| :--- | :--- | :--- | :--- |
| `--surface-canvas` | `#FFFFFF` | `#000000` | 应用主画布与工作区底层背景 |
| `--surface-subtle` | `#F7F7F7` | `#0D0D0D` | 侧栏、次级面板、表格斑马纹与内嵌底槽 |
| `--surface-elevated` | `#FFFFFF` | `#141414` | 卡片、浮层、抽屉、模态框与输入容器 |
| `--surface-inverse` | `#0A0A0A` | `#FAFAFA` | 反色徽标、高对比提示条、强强调容器底色 |
| `--fg-primary` | `#0A0A0A` | `#FAFAFA` | 主标题、正文、关键指标数值与核心图标 |
| `--fg-secondary` | `#404040` | `#D4D4D4` | 次级说明、标签文字、非激活态导航 |
| `--fg-muted` | `#737373` | `#8A8A8A` | 占位符、时间戳、单位后缀与辅助元数据 |
| `--fg-inverse` | `#FFFFFF` | `#000000` | `--surface-inverse` / `--accent-primary` 之上的反色文本与图标 |
| `--border-subtle` | `#E5E5E5` | `#242424` | 列表行分割线、弱结构边界 |
| `--border-default` | `#D4D4D4` | `#333333` | 标准卡片描边、输入框常态边框、次级按钮边框 |
| `--border-strong` | `#0A0A0A` | `#FAFAFA` | 聚焦态边框、激活项强轮廓、高对比分割线 |
| `--accent-primary` | `#0A0A0A` | `#FFFFFF` | 唯一主 CTA 填充底、选中态核心滑块与强调开关 |
| `--accent-hover` | `#262626` | `#E5E5E5` | `--accent-primary` 的悬停/按压反馈态 |
| `--accent-fg` | `#FFFFFF` | `#000000` | `--accent-primary` 表面上的文字与图标前景色 |

### 2.2 纯黑白状态语义 Token（零彩色高对比区分）

所有状态禁止依赖红/绿/黄/蓝等彩色编码，统一通过**形状、线型、图案底纹与反色对比**表达（天然满足色觉无障碍）：

| 状态 Token | 视觉编码规范 | CSS 语义变量建议 |
| :--- | :--- | :--- |
| `--status-ready` | **实心主色圆点（6px 实心 `--fg-primary`） / 反色实心标签**（`--surface-inverse` 底 + `--fg-inverse` 字） | `--status-ready-bg: var(--surface-inverse); --status-ready-fg: var(--fg-inverse); --status-ready-border: var(--border-strong);` |
| `--status-pending` | **脉冲空心环（1.5px `--fg-primary` 环 + 温和透明度呼吸） / 灰度虚线框**（`1px dashed var(--border-default)`） | `--status-pending-bg: var(--surface-subtle); --status-pending-fg: var(--fg-primary); --status-pending-border: var(--border-default);` |
| `--status-warning` | **双线框（`3px double var(--border-strong)`） / 斜纹灰度底**（`repeating-linear-gradient(-45deg, ...)` 中性灰斜纹） | `--status-warning-bg: var(--surface-subtle); --status-warning-fg: var(--fg-primary); --status-warning-border: var(--border-strong);` |
| `--status-error` | **高对比反色警示框 + 粗实线左边框（`4px solid var(--border-strong)`）**（`--surface-inverse` 底 + `--fg-inverse` 字，或高反差反色徽标） | `--status-error-bg: var(--surface-inverse); --status-error-fg: var(--fg-inverse); --status-error-border: var(--border-strong);` |
| `--status-muted` | **低对比虚线框（`1px dashed var(--border-subtle)`） + `--fg-muted` 文本**，表示离线、停用或已归档 | `--status-muted-bg: transparent; --status-muted-fg: var(--fg-muted); --status-muted-border: var(--border-subtle);` |

---

## 3. 排版、字阶与几何尺度

### 3.1 字体栈

- **系统界面字体（`--font-sans`）**：  
  `-apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif`
- **等宽与数值字体（`--font-mono`）**：  
  `"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace`
- **数字排版铁律**：TTFT、TPOT、Tokens/s、VRAM/RAM 水位、请求 ID、版本号及表格数字列一律设置 `font-variant-numeric: tabular-nums;`，使用 `--font-mono`。

### 3.2 字阶（Type Scale）

| 层级 | 字号 | 行高 | 字重 | 典型场景 |
| :--- | :--- | :--- | :--- | :--- |
| `display` | `24px` (`1.5rem`) | `1.25` | `600` | 监控总览核心吞吐/显存大数字、空状态主标题 |
| `title` | `18px` (`1.125rem`) | `1.35` | `600` | 页面级标题、抽屉头部标题 |
| `section` | `15px` (`0.9375rem`) | `1.45` | `600` | 面板标题、分组卡片标题 |
| `body` | `14px` (`0.875rem`) | `1.6` | `400` | 正文、对话流文本、表单标签 |
| `caption` | `12px` (`0.75rem`) | `1.5` | `400` / `500` | 表格辅助列、时间戳、状态胶囊、参数说明 |
| `micro` | `11px` (`0.6875rem`) | `1.35` | `500` | 快捷键提示、紧凑徽标（全界面下限，不得更小） |

### 3.3 克制圆角与间距比例

- **圆角体系（严格克制，禁大圆角药丸堆砌）**：
  - `--radius-xs: 2px`（紧凑徽标、代码行内标记、进度条槽）
  - `--radius-sm: 4px`（按钮、输入框、下拉菜单、状态标签）
  - `--radius-md: 6px`（卡片、监控面板、模态框、抽屉容器）
- **4px 基准间距比例**：`4px` / `8px` / `12px` / `16px` / `24px` / `32px` / `48px`
  - 紧凑控件内边距：`4px 8px` 或 `6px 12px`
  - 卡片内边距：`16px`（紧凑监控卡） / `24px`（表单与设置卡）
  - 栅格间隙：`12px` / `16px`

---

## 4. 六态交互视觉规范（6-State Spec）

每个数据面板、模型列表、监控指标区与对话工作区必须完整覆盖以下六态，严禁只写正常态：

| 状态 | 纯黑白视觉规范 | 交互要求 |
| :--- | :--- | :--- |
| **1. Skeleton（加载骨架）** | 使用 `--surface-subtle` 占位块 + `--border-subtle` 细描边与轻量灰度扫光（禁用彩色骨架），轮廓需与真实排版高度对齐 | 支持 `prefers-reduced-motion`（静态灰块） |
| **2. Empty（空状态）** | `1px dashed var(--border-default)` 居中边界框，线框单色图标（`--fg-muted`）+ 简明说明 + 单个 `--accent-primary` 引导按钮 | 给出明确下一步动作（如加载模型/新建会话） |
| **3. Populated（正常数据态）** | `--surface-elevated` 容器 + `1px solid var(--border-default)`，表头与数值使用 `tabular-nums`，选中行用 `--border-strong` 轮廓或 `--surface-subtle` 区分 | 鼠标悬停、键盘焦点（`2px solid var(--border-strong)` `outline-offset: 2px`）清晰可见 |
| **4. Error + Retry（错误与重试）** | 适用 `--status-error`：反色提示区（`--surface-inverse` 底、`--fg-inverse` 字）或高对比白/黑框配 `4px solid var(--border-strong)` 左边框，清晰展示错误码与原因 | 必须提供可点击的「重试」主/次按钮，禁止吞错 |
| **5. Forbidden（受限 / 未授权）** | 适用 `--status-muted` / `--status-warning`：双线框或虚线锁定标识（单色锁图标）+ 明确权限/只读原因说明 | 禁用不可用操作并保留原因提示 |
| **6. Pending（排队 / 装载中）** | 适用 `--status-pending`：脉冲空心环 + 灰度虚线框，展示当前排队序号或权重装载进度百分比（`tabular-nums`） | 长耗时操作支持取消（Cancel / Abort）入口 |

---

## 5. 硬禁令（PR 与 UI 审查红线）

1. **禁彩色**：禁止使用任何彩色 Hex / RGB / HSL（包括但不限于红、绿、黄、蓝、紫、青）作为品牌色、状态色、图表色或焦点框。
2. **禁渐变发光**：禁止使用 `linear-gradient` 彩色渐变、霓虹外发光（`box-shadow` 彩色光晕）、毛玻璃重度模糊或拟物阴影。
3. **禁业务组件裸写 Hex**：组件、页面与样式模块中严禁直接出现 `#000000`、`#FFFFFF`、`rgb(...)` 等字面量，必须统一消费 `apps/web/src/shared/styles/tokens.css` 语义变量。
4. **禁 Emoji 图标**：UI 界面统一使用等宽线性单色 SVG 图标，禁止使用 Emoji 替代状态或功能图标。
5. **禁静默吞错与缺失态**：禁止任何异步视图缺失 Skeleton / Empty / Error+Retry 状态，或用空 `catch` 掩盖后端异常。
