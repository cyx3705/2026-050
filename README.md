# NomosData

> Nomos 项目的离线 GIS 数据采集、历史疆界编译、全球场构建与数据校验仓库。

项目编号：`2026-050`。继承模板：`0000-001-AIReady`。

本项目从 `2026-047-Nomos` 拆分独立而来，专门承担重体量的上游原始资料归档（`b-Data/源数据/`）、Python 离线构图/编译管线（`b-Code/`）以及编译后的本地运行数据包（`b-Data/`）。地图引擎与共享地图服务由 `2026-052-NomosCore` 提供，历史制图和地形超分由 `2026-051-NomosStudio` 提供，对战推演与导播由 `2026-053-NomosBattle` 提供。各运行项目只读访问本项目产出的 `b-Data/`。

## 目录结构

| 入口 | 用途 |
| --- | --- |
| [`AGENTS.md`](./AGENTS.md) | AI 读取顺序、真值规则与工作边界 |
| [`project.manifest.json`](./project.manifest.json) | 项目身份、活动目录与全量离线构建/验证命令 |
| [`b-Office/现行约定.md`](./b-Office/现行约定.md) | 数据工厂职责边界、路径约定与存量规格入口 |
| `b-Code/` | Python GIS 数据构建、历史疆界编译与数据验证脚本 |
| `b-Data/` | 本地数据区（不入 Git）：上游原件 `源数据/` 与各场运行二进制包 |

## 共享配乐

Studio 与 Battle 共用本机的 `b-Data/BGM/`。保留曲库内的相对路径，国家音乐元数据在 `国家音乐/index.json`。运行 `python b-Code/Fetch-CountryBGM.py` 可更新国家音乐。环境变量 `NOMOS_BGM_DIR` 直接指定曲库，优先于 `NOMOS_DATA_DIR` 下的 `BGM`。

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
