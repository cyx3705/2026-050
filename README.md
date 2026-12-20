# NomosData

> Nomos 项目的离线 GIS 数据采集、历史疆界编译、全球场构建与数据校验仓库。

项目编号：`2026-050`。继承模板：`0000-001-AIReady`。

本项目从 `2026-047-Nomos` 拆分独立而来，专门承担重体量的上游原始资料归档（`b-Data/源数据/`）、Python 离线构图/编译管线（`b-Code/`）以及编译后的本地运行数据包（`b-Data/`）。地图引擎与共享地图服务由 `2026-052-NomosCore` 提供，历史制图和地形超分由 `2026-051-NomosStudio` 提供，对战推演与导播由 `2026-053-NomosBattle` 提供。运行时由 NomosCore 读场库，Studio 与 Battle 经 Core 访问场。服务启动、查询、渲染和缓存失效均不得依赖 NomosData 的 Python。

事件场史料图的来源、馆藏链接、图注和文件摘要记录在 [historical-event-illustrations.json](b-Code/historical-event-illustrations.json)。首次配置或补图运行 `python -B -X utf8 b-Code north_america.build_westward_events --fetch-illustrations`，从馆藏站点补齐缺失的 JPEG 并构建事件场。随后可离线构建和检查。

## 目录结构

| 入口 | 用途 |
| --- | --- |
| [`AGENTS.md`](./AGENTS.md) | AI 读取顺序、真值规则与工作边界 |
| [`project.manifest.json`](./project.manifest.json) | 项目身份、活动目录与全量离线构建/验证命令 |
| [`b-Office/现行约定.md`](./b-Office/现行约定.md) | 数据工厂职责边界、路径约定与存量规格入口 |
| `b-Code/` | Python GIS 数据构建、历史疆界编译与数据验证脚本 |
| `b-Data/` | 本地数据区（不入 Git）：根目录直接存放 `catalog.sqlite` 和十一个场包，上游原件单独归档 |
| `b-Backup/` | 本机备份与第三方归档，按需存放，不入 Git，不参与项目文档检查 |

## Python 工具（DATA-058）

在仓库根目录通过 `b-Code` 运行。命令以清单为准，也可指定包和模块。所有命令仅在离线工作流执行。

```powershell
python -B -X utf8 b-Code --list
python -B -X utf8 b-Code testPythonLayout
python -B -X utf8 b-Code storage.field_store check
```

| `b-Code/` 下的目录 | 用途 |
| --- | --- |
| `storage` | 场包、索引、数据源路径、区域增量存储和可选缓存 |
| `terrain`、`water`、`transport` | 高程、地表、水系、道路 |
| `demographics`、`regions` | 人口、民族、城市、现代行政区与边界 |
| `history`、`north_america` | 历史疆界与城市、北美专题及事件 |
| `media` | 配乐采集、太阳衍射表生成 |
| `checks` | 独立测试，构建器自带的 `--check` 仍和构建器放在一起 |

`buildMajorCities` 从 Natural Earth 原件生成全球与欧洲主要城市。`buildEuropeLandscape` 与 `prepareEconomy` 生成全球场构建所需的欧洲区域网格。`prepareSolarDiffraction --output <目标文件>` 离线生成图引擎需要的光学表。生成器不会自动修改 Core。

## 建筑场（DATA-065）

`building` 是 2026-11-16 OSM 已绘建筑的占地比例，按约 100 米原格的整格球面面积归一到 0–1，按面积加权生成公共格概览。与人口场共用场包目录、原格浮点分块、多级显示分块和地图主着色器。值为零也可能源于漏绘。用 `map.fields.building.evaluate(lon, lat, undefined, 'native')` 查原格占地率，`map.fields.building.integral(window)` 求公共网格窗口内的占地平方公里数。交互地图在“图层与显示”中开启“建筑场”。离线构建、资源要求和验证见 [现行约定](b-Office/现行约定.md)。

## 统一场存储（DATA-057、DATA-059）

十八个场共用 `b-Data/catalog.sqlite`，各场分别使用同目录下的 `高度场.pack`、`分水岭场.pack`、`海岸场.pack`、`内水场.pack`、`边界场.pack`、`交通场.pack` 等文件。目录库记录空间索引、版本、河名关系及块地址。各包独立保存按 SHA-256 去重的原生字节。备份时停写并保留同一代目录库与各场包。NomosCore 直接读取逻辑对象，运行时无需旧场目录、硬链接和外部缓存。保留原生投影、数值精度和瓦片边界。离线 Python 构建和验收使用相邻 NomosCore 提供的 nomos_fields 绑定。

离线构建完成后执行 `python -B -X utf8 b-Code storage.field_store sync`，再执行同一命令的 `check` 模式。验收用 `testFieldStore` 和 `testFieldGenerators`。本机完整的寻址、备份与恢复规则见 `b-Data/数据存储规范.md`。仓库内另见[现行约定](b-Office/现行约定.md)。

## 全球显示缓存（DATA-053）

通过 `--cache-root` 或当前进程的 `NOMOS_GRID_CACHE` 指定 F 盘绝对目录。运行 `python -B -X utf8 b-Code storage.display_cache` 从高度、景观、海岸、经济和内水五个原生场生成独立缓存。加 `--check --compare` 只读复算，比对缓存、已知版本的原包与河流摘要。缓存按输入摘要分目录，详见[现行约定](b-Office/现行约定.md)。

配套 NomosCore 的 NOMOS-MAP-FIELD-003 直接读取五个原生场。启动宿主时可用 `NOMOS_GRID_CACHE` 指向同一 F 盘缓存根目录。未配置或缓存失效时按需从原生场计算。运行中的缓存可移走或补回。DATA-054 已将全球显示和战线场生成统一到 NomosCore。数据根无需 `共享显示`。运行 `python -B -X utf8 b-Code storage.display_cache --native-only` 可在无缓存条件下复算全量摘要。

## 历史政权场存储（DATA-052）

区域历史索引及 NMHR 二进制对象按逻辑名读取。历史版本的有序几何引用在共享目录库中，压缩字节存入政权场包。候选通过验收后再同步发布。

`python -B -X utf8 b-Code storage.maintain_region_storage plan` 只列出可回收的旧文件。维护步骤、校验与清理范围见[现行约定](b-Office/现行约定.md)。

## 共享配乐

启用配乐时，Studio 与 Battle 可共用本机的独立曲库，默认查找 `b-Data/BGM/`。保留曲库内的相对路径，国家音乐元数据在 `国家音乐/index.json`。运行 `python -B -X utf8 b-Code media.fetch_country_bgm` 可更新国家音乐。环境变量 `NOMOS_BGM_DIR` 直接指定曲库，优先于 `NOMOS_DATA_DIR` 下的 `BGM`。

## 验证

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\b-Code\Test-ProjectContract.ps1 -Instantiation
```

## 保留内容

### logo与作者

- 作者：pinavia
- ![logo](./Logo.png)

### 学习许可与权利保留

- 本项目允许个人、学校和研究者进行非商业性的学习、研究和引用。
- 未经著作权人书面许可，不得将项目内容用于商业开发、产品制造、商业服务、商业宣传、投标交付、毕业设计成品交付或再授权。
- 不得删除作者、来源、版本历史和第三方许可证声明，不得将本项目或其衍生成果宣称为与作者无关的原创项目。
- 软件源码适用 [PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/)；机械模型、PCB、原理图、图片、文档、Unity 工程和其他非软件资料适用 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)。
- 第三方数据、组件、模型和工具仍受其原始许可证约束；本声明不扩大作者对第三方内容的权利。

商业使用、产品化、公司内部长期使用、转让或排他性授权需另行取得著作权人的书面许可。
