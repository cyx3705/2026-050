# DATA-094-C　1900–2000 年峰值面积至少 100 平方公里的政权空洞

以两轮海岛清洗后的正式库 `c6abd270c7405f23` 为输入。三组 Luna 分别核查第 1–29、30–58、59–87 处，复核后按图集的生效日期补录。下表只列各处原先缺失政权的年份，首尾年份均包含。同处不同分区的缺失时段可能不同，已有归属全部保留。

## 正式库与回滚

任务 `modern-gaps-03` 已切换到正式库 `1f3974e4c6d6b1bb`。后续并行迁移启用 `3580720f5e9a671c`，已在该版本逐一比对本批所有逻辑对象摘要，并重新回放 71 个时段和统计空洞。结果一致。

收尾时按要求删除了 `b-Backup/point-names-c6abd270c7405f23`。删除前核对了原目录库版本及两份归属场包的文件标识、长度和修改时间。共删除 3 个文件，计 227,357,019 字节，已无法从该备份直接回退。

编译前清理两轮删岛任务已结束的 22 个编译中间文件，共 26,393,683,440 字节。保留正式场包、已发布缓存、晋升凭据和本轮使用的海岸拓扑。

## 范围和结果

- 按共同陆边合并曾同时缺失归属的陆地分区，取每处 71 个时段中的最大缺失面积。筛选前不对面积取整。87 处的峰值合计 12,973.751 平方公里，单处为 100.243 至 220.167 平方公里。各处峰值不一定在同一年。
- 涉及 173 个原始分区。补录 5,611 次当期连通面归属，对应 7,753 次原始分区缺失，政权点净增 227 条，省份点二进制文件不变。全量检查未改动其他政权、任何省份组或边界。空洞从 30,793 处降至 30,706 处，余下各处峰值与原榜第 88 名以后逐项相同，最大 97.461 平方公里。
- 直接从源点用离线算子及独立 CPU 实现重放，核对 71 个时段。投影采用上版正式库使用的 052 算子库版本 `df18646` 的 `jurisdictionLines` 与已核对摘要的 `point_arcs`，新版 GPU 整图提取中断，未使用其中间输出。对投影面按空洞、时段、政权取样，4,072 次全部命中。
- 额外逐分区内点检查 7,753 次，原始双精度点直接命中 7,687 次。余下 66 次均为第 46 处挪威沿海 76030 号碎片，面积约 1.25 平方厘米。着色面使用单精度坐标，该内点距面约 0.101 投影米，按显示精度取整后落在边界上。碎片本身在着色面上无法保留原面积，源数据的政权编号正确。未逐年目视核验。
- 区域编号可跨越殖民地与独立时期，表内沿用图集口径。琉球和奄美按日本分期编号，未单列战后美方施政。第 73、76 处反映战时占领，因 1937 年至 1939 年之间没有独立的 1938 年快照，南澳从 1939 年的首个快照起变色。岛屿归属按原有分区近似，不代表对争议主权的裁定。
- 第 81 处根据[南极地名录的坐标](https://edits.nationalmap.gov/apps/gaz-antarctica/public/gaz-record/2814930)确认为南桑威奇群岛蒙塔古岛。依据[1908 年制诰](https://laws.gov.gs/wp-content/uploads/2022/03/1908.pdf#page=108)分期，之前使用无主权判定的群岛地理标识。南极条约范围内其他空白沿用南极洲地理单元。

## 逐项依据

| 排名 | 地区及资料 | 峰值 km² | 本次补录年份及图集归属 | 备注 |
|---:|---|---:|---|---|
| 1 | [阿留申群岛阿加图岛](https://oceanexplorer.noaa.gov/expedition-feature/24attu-battlefield-features-pre-war-attu/) | 220.167 | 1901–1919 美国 | 阿拉斯加1867年由俄国割让美国，阿加图岛1901至1919年的空白期用美国编号。 |
| 2 | [婆罗洲西北岸](https://history.state.gov/countries/indonesia) | 219.703 | 1900–1919 印度尼西亚（荷属时期） | 邻接加里曼丹西北岸。荷兰殖民统治后于1949年移交主权，沿用图集印度尼西亚地区编号，海岸边缘为近似。 |
| 3 | [南极东部沿岸](https://www.ats.aq/e/antarctictreaty.html) | 219.430 | 1900–1999 南极洲 | 沿用南极洲地理单元，南极条约不改变各方既有声索立场。 |
| 4 | [九州西北岸](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 215.132 | 1900–1945 大日本帝国 / 1946–2000 日本 | 日本本土，1945年战败并接受盟军占领，图集于1946年切换日本编号。 |
| 5 | [巴哈马新普罗维登斯岛](https://www.legislation.gov.uk/ukpga/1973/27/2009-10-31/data.html) | 213.471 | 1900 英属巴哈马 / 1901–2000 巴哈马 | 巴哈马为英国殖民地，1973年独立，沿用图集巴哈马地区编号及其分期。 |
| 6 | [凯尔盖朗群岛](https://taaf.fr/collectivites/presentation-des-territoires/les-iles-australes/) | 208.807 | 1900–1919 法兰西第三共和国 | 法国1893年重申对群岛的权利，采用法兰西第三共和国编号表示法国属地。 |
| 7 | [科摩罗莫埃利岛附近](https://visitcomoros.org/en/history/) | 205.606 | 1900–1912 法兰西第三共和国 | 莫埃利1886年成为法国保护地，1912年科摩罗诸岛并入法国殖民体系。所涉空白期沿用法国编号，岛岸位置为近似。 |
| 8 | [南极半岛西岸](https://www.ats.aq/e/antarctictreaty.html) | 205.254 | 1900–1999 南极洲 | 南极洲地理单元，南极条约保留各方既有声索立场。 |
| 9 | [葡萄牙阿连特茹西岸](https://www.visitportugal.com/en) | 203.212 | 1900–2000 葡萄牙 | 葡萄牙大陆西南沿岸，全期沿用葡萄牙编号。 |
| 10 | [冈比亚河沿岸](https://cdn.nationalarchives.gov.uk/documents/migratedarchives-2.guidance.pdf#page=37) | 203.175 | 1900–1919 冈比亚（英属时期） | 英国管理冈比亚殖民地及保护地，1965年独立。沿用图集冈比亚地区编号。 |
| 11 | [大开曼岛附近](https://www.legislation.gov.uk/ukpga/Eliz2/6-7/13/pdfs/ukpga_19580013_en.pdf) | 195.750 | 1901–1919 英国 | 开曼群岛长期由英国经牙买加管理，1962年牙买加独立后成为单独的英国属地。1901年起以英国编号表示，图集2000年单列开曼群岛。 |
| 12 | [冲绳岛北部](https://history.state.gov/historicaldocuments/frus1969-76v31/d5) | 195.066 | 1900–1919 大日本帝国 | 琉球1879年设冲绳县。战后美国施政，1972年归还日本，图集于1946年切换日本编号。 |
| 13 | [布基纳法索西南部边境](https://library.law.fsu.edu/Digital-Collections/LimitsinSeas/pdf/ibs138.pdf#page=4) | 194.557 | 1904 法属西非 | 黑沃尔特河边境法属一侧，1904年沿用法属西非编号。英法1903年议定划界，1905年确认，河界位置按图集片区近似。 |
| 14 | [日本骏河湾沿岸](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 190.517 | 1900–1945 大日本帝国 / 1946–2000 日本 | 骏河湾沿岸属日本本土，1945年战败后按图集1946年切换日本编号。 |
| 15 | [奄美群岛](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 187.529 | 1900–1945 大日本帝国 / 1946–2000 日本 | 奄美群岛属日本，战后由美国施政，1953年归还日本。图集于1946年切换日本编号。 |
| 16 | [挪威罗弗敦群岛附近](https://www.regjeringen.no/en/the-government/previous-governments/regjeringer-siden-1814/historiske-regjeringer/ministries-1905---1940/christian-michelsens-government-1905---1/id507098/) | 186.620 | 1900–1904 瑞典—挪威联合王国 | 挪威与瑞典共主联合于1905年解体，随后为独立挪威。 |
| 17 | [南极半岛西岸南段](https://www.ats.aq/e/antarctictreaty.html) | 185.333 | 1900–1999 南极洲 | 南极洲地理单元，南极条约保留各方既有声索立场。 |
| 18 | [吕宋岛马尼拉湾附近](https://history.state.gov/milestones/1899-1913/war) | 182.392 | 1900–1919 菲律宾（美属时期） | 菲律宾1898年由西班牙割让美国，1946年独立，二战期间曾被日本占领。按邻区沿用图集菲律宾编号。 |
| 19 | [新赫布里底群岛马洛岛附近](https://www.gov.vu/index.php/about/about-vanuatu) | 182.286 | 1900–1905 新赫布里底群岛（英法联合海军委员会） / 1906–1919 新赫布里底群岛（英法共管） | 英法自19世纪末通过海军委员会处理事务，1906年建立共管，1980年瓦努阿图独立。沿用图集新赫布里底编号。 |
| 20 | [萨莫色雷斯岛](https://www.samothracemuseum.gr/en/timeline-of-samothrace/) | 179.824 | 1900–1912 奥斯曼帝国 / 1913–2000 希腊 | 奥斯曼帝国统治，希腊舰队于1912年10月占领该岛，按次年年度切换希腊编号。 |
| 21 | [挪威卑尔根沿岸](https://www.regjeringen.no/en/the-government/previous-governments/regjeringer-siden-1814/historiske-regjeringer/ministries-1905---1940/christian-michelsens-government-1905---1/id507098/) | 174.985 | 1900–1904 瑞典—挪威联合王国 / 1920–2000 挪威 | 挪威与瑞典的共主联合于1905年解体，西岸沿用挪威归属。 |
| 22 | [北海道西南岸](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 172.929 | 1900–1945 大日本帝国 / 1946–2000 日本 | 北海道属日本本土，战后按图集1946年切换日本编号。 |
| 23 | [亚速尔群岛法亚尔岛附近](https://sustainable.azores.gov.pt/en/azores-2/) | 172.919 | 1900–1999 葡萄牙 / 2000 葡属亚速尔群岛 | 亚速尔属葡萄牙，图集2000年单列葡属亚速尔群岛。 |
| 24 | [社会群岛赖阿特阿岛附近](https://press-files.anu.edu.au/downloads/press/p241101/html/CH01.xhtml) | 171.489 | 1900–1902 法兰西第三共和国 | 法国1880年兼并塔希提，社会群岛随后纳入法国管治。图集1903年起使用法属波利尼西亚编号。 |
| 25 | [南极半岛北部岛屿](https://www.ats.aq/e/antarctictreaty.html) | 169.795 | 1900–1999 南极洲 | 南极洲及邻近岛屿按地理单元处理，南极条约保留各方既有声索立场。 |
| 26 | [日本远州滩沿岸](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 165.271 | 1920–1945 大日本帝国 / 1946–2000 日本 | 本州日本沿岸，1945年战败后按图集1946年切换日本编号。 |
| 27 | [福州盆地南部](https://asia-archive.si.edu/learn/for-educators/teaching-china-with-the-smithsonian/explore-by-dynasty/modern-china/) | 163.236 | 1900–1911 清朝 / 1912–1919 中华民国 | 清朝、中华民国、中华人民共和国按图集年度切换，2000年使用图集中国编号。 |
| 28 | [阿内蒂乌姆岛附近](https://www.gov.vu/index.php/about/about-vanuatu) | 160.778 | 1900–1905 新赫布里底群岛（英法联合海军委员会） / 1906–1919 新赫布里底群岛（英法共管） | 新赫布里底1906年建立英法共管，1980年独立为瓦努阿图，岛岸沿用群岛编号。 |
| 29 | [阿尔及利亚东北岸](https://history.state.gov/historicaldocuments/frus1969-76ve05p2/d15) | 160.576 | 1900–2000 阿尔及利亚 | 阿尔及利亚此前处于法国殖民统治，1962年独立。沿用邻区图集阿尔及利亚编号表示全期地理归属。 |
| 30 | [瓜德罗普玛丽加朗特岛](https://guides.loc.gov/francophone-caribbean-collections-library-of-congress/guadeloupe) | 159.722 | 1900 法属瓜德罗普 / 1901–1999 瓜德罗普 / 2000 法属瓜德罗普 | 法国殖民地，1946年成为法国海外省。按图集切换瓜德罗普编号。 |
| 31 | [琉球宫古岛](https://www.archives.pref.okinawa.jp/wp-content/uploads/%E7%90%89%E6%94%BF%E3%81%A0%E3%82%88%E3%82%8A_15.pdf) | 159.227 | 1900–1945 大日本帝国 / 1946–2000 日本 | 琉球于1879年被日本并入。战后宫古由美国行政管理，1972年归还日本行政权。图集未单列美方军政，沿用日本编号。 |
| 32 | [小豆岛](https://www.pref.kagawa.lg.jp/) | 158.797 | 1920–1945 大日本帝国 / 1946–2000 日本 | 小豆岛属日本香川县，沿用日本图集分期。 |
| 33 | [南极大陆西部](https://www.ats.aq/e/antarctictreaty.html) | 158.711 | 1900–1999 南极洲 | 南极地理单元，声索不作为排他主权归属。 |
| 34 | [日本房总半岛](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 157.737 | 1900–1945 大日本帝国 / 1946–2000 日本 | 房总半岛属日本本州，沿用战后日本编号。 |
| 35 | [土耳其黑海沿岸](https://www.cambridge.org/core/journals/international-review-of-social-history/article/ottoman-and-republican-turkish-labour-history-an-introduction/FF49B396C4C1B9A465020A94C5330A7D) | 156.814 | 1900–1922 奥斯曼帝国 / 1923–2000 土耳其 | 奥斯曼帝国解体后，1923年土耳其共和国成立。 |
| 36 | [塞舌尔马埃岛附近](https://seychellesnationalmuseums.org/history/) | 155.873 | 1900–1902 毛里求斯（英属） / 1903–1919 英国 | 塞舌尔原由英属毛里求斯管理，1903年成为独立英属殖民地，1976年独立。殖民地时期使用英国编号。 |
| 37 | [南设得兰群岛](https://www.ats.aq/e/antarctictreaty.html) | 153.632 | 1900–1999 南极洲 | 南纬60度以南岛屿沿用南极地理单元，不将声索等同排他主权。 |
| 38 | [加拿大新不伦瑞克海岸](https://geonames.nrcan.gc.ca/search-place-names/unique?id=0c80d5b4849c20c35871a0681f98bc58) | 151.339 | 1901–1919 加拿大 | 代表点位于加拿大新不伦瑞克附近，按加拿大图集编号补齐。 |
| 39 | [南极半岛附近岛屿](https://www.ats.aq/e/antarctictreaty.html) | 149.294 | 1900–1999 南极洲 | 南纬60度以南，使用南极地理单元，保留各国声索区别。 |
| 40 | [克罗泽群岛](https://taaf.fr/actualite/crozet-et-kerguelen-250-ans-dhistoire-et-de-decouvertes/) | 148.685 | 1900–1919 法兰西第三共和国 | 克罗泽群岛按法国南方岛屿归属补至1919年。法国1931年再次确认其主权主张。 |
| 41 | [挪威塞尼亚岛附近](https://www.regjeringen.no/en/the-government/previous-governments/regjeringer-siden-1814/historiske-regjeringer/ministries-1905---1940/christian-michelsens-government-1905---1/id507098/) | 147.539 | 1900–1904 瑞典—挪威联合王国 / 1905–2000 挪威 | 挪威与瑞典的联合于1905年解体。 |
| 42 | [南设得兰群岛](https://www.ats.aq/e/antarctictreaty.html) | 146.482 | 1900–1999 南极洲 | 南纬60度以南岛屿沿用南极地理单元。 |
| 43 | [巴西圣保罗海岸](https://www.ibge.gov.br/en/geosciences/atlas-en/national/18279-national-atlas-of-brazil.html) | 142.935 | 1900–1919 巴西 | 圣保罗沿海陆地属巴西，按同区巴西编号补齐。 |
| 44 | [日本本州鸟取附近](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 139.967 | 1900–1919 大日本帝国 | 日本本土，沿用战后日本编号。 |
| 45 | [普林西比岛](https://turismo.gov.st/en/pourquoi-sao-tome-et-principe/culture-et-patrimoine/journey-through-ages) | 139.482 | 1900–1919 葡萄牙 | 普林西比属葡萄牙殖民地圣多美和普林西比，1975年独立。 |
| 46 | [挪威中部海岸](https://www.regjeringen.no/en/the-government/previous-governments/regjeringer-siden-1814/historiske-regjeringer/ministries-1905---1940/christian-michelsens-government-1905---1/id507098/) | 138.425 | 1900–1904 瑞典—挪威联合王国 / 1905–2000 挪威 | 挪威与瑞典的联合于1905年解体。 |
| 47 | [日本仙台沿岸](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 138.167 | 1900–1945 大日本帝国 / 1946–2000 日本 | 日本本州东北沿岸，沿用战后日本编号。 |
| 48 | [南极半岛沿岸](https://www.ats.aq/e/antarctictreaty.html) | 138.110 | 1900–1999 南极洲 | 南纬60度以南，沿用南极地理单元。 |
| 49 | [挪威北部海岸](https://www.regjeringen.no/en/the-government/previous-governments/regjeringer-siden-1814/historiske-regjeringer/ministries-1905---1940/christian-michelsens-government-1905---1/id507098/) | 137.737 | 1900–1904 瑞典—挪威联合王国 / 1905–2000 挪威 | 挪威与瑞典的联合于1905年解体。 |
| 50 | [南设得兰群岛](https://www.ats.aq/e/antarctictreaty.html) | 137.262 | 1900–1999 南极洲 | 南纬60度以南，沿用南极地理单元。 |
| 51 | [智利奇洛埃群岛南部海域](https://www.memoriachilena.gob.cl/602/w3-article-642.html) | 136.964 | 1900–2000 智利 | 该处为智利南部沿海岛屿，按图集智利归属。 |
| 52 | [美属萨摩亚](https://www.archives.gov/research/census/nonpopulation/american-samoa.html) | 136.775 | 1900–1919 美国 | 美国于1900年取得图图伊拉等岛的管辖权，按图集现代编号单列美属萨摩亚。 |
| 53 | [印度洋圣诞岛](https://www.nlb.gov.sg/main/article-detail?cmsuuid=33f573ac-f510-4d09-9bad-1cdeff6292aa) | 136.383 | 1900–1919 海峡殖民地 | 圣诞岛曾由新加坡管理，1958年移交澳大利亚。 |
| 54 | [缅甸若开邦海岸](https://www.ebsco.com/research-starters/history/britain-separates-burma-india/) | 135.025 | 1900–1919 英属印度 | 1937年前缅甸由英属印度管辖，本项空白仅在1900至1919年。 |
| 55 | [日本本州下北半岛](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 134.792 | 1900–1945 大日本帝国 / 1946–2000 日本 | 本州青森县下北半岛，沿用日本图集编号。 |
| 56 | [南极维多利亚地](https://www.ats.aq/e/antarctictreaty.html) | 134.539 | 1900–1999 南极洲 | 南纬60度以南，沿用南极地理单元。 |
| 57 | [日本壹岐岛](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 134.263 | 1900–1945 大日本帝国 / 1946–2000 日本 | 壹岐岛属日本长崎县，沿用日本图集分期。 |
| 58 | [法属波利尼西亚莫雷阿岛](https://press-files.anu.edu.au/downloads/press/p241101/html/CH01.xhtml) | 133.022 | 1900–1902 法兰西第三共和国 | 按社会群岛法国管治，1900至1902年补法兰西第三共和国。 |
| 59 | [南设得兰群岛西部](https://www.ats.aq/e/antarctictreaty.html) | 132.150 | 1900–1999 南极洲 | 南极洲地理单元，南极条约冻结既有声索，未裁定主权。 |
| 60 | [日本四国南岸](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 126.755 | 1900–1945 大日本帝国 / 1946–2000 日本 | 四国为日本本土，按图集切换战后日本编号。 |
| 61 | [法属克罗泽群岛](https://institut-polaire.fr/en/subantarctic-islands/subantarctic-islands/) | 125.381 | 1900–1919 法兰西第三共和国 | 克罗泽群岛由法国占有，空缺期用法兰西第三共和国。 |
| 62 | [圣赫勒拿岛](https://www.sainthelena.gov.sh/government/about-st-helena/) | 123.174 | 1900–1919 英国 | 圣赫勒拿为英国殖民地，空缺期归英国。 |
| 63 | [福克兰群岛西北部](https://lordslibrary.parliament.uk/sovereignty-since-the-ceasefire-the-falklands-40-years-on/) | 122.873 | 1900–1919 英国 | 英国自1833年设常设行政机构，阿根廷亦声索主权。1982年曾短期由阿方占领，按图集年度处理。 |
| 64 | [麦夸里岛](https://www.parliament.tas.gov.au/__data/assets/pdf_file/0016/22192/1890pp85.pdf#page=4) | 122.478 | 1900 塔斯马尼亚 | 1900年尚未成立澳大利亚联邦，依塔斯马尼亚殖民地的附属岛屿归属。 |
| 65 | [南设得兰群岛](https://www.ats.aq/e/antarctictreaty.html) | 121.361 | 1900–1999 南极洲 | 南极洲地理单元，南极条约冻结既有声索，未裁定主权。 |
| 66 | [苏格兰比特岛](https://www.nrscotland.gov.uk/) | 120.778 | 1900–2000 英国 | 比特岛位于苏格兰克莱德湾，全期属英国。 |
| 67 | [日本本州东北岸](https://history.state.gov/milestones/1945-1952/japan-reconstruction) | 119.841 | 1900–1919 大日本帝国 | 本州东北岸为日本本土，按图集切换战后日本编号。 |
| 68 | [塞班岛](https://repository.library.noaa.gov/view/noaa/66434/noaa_66434_DS1.pdf) | 119.395 | 1900–1913 德意志帝国 / 1914–1919 大日本帝国 | 北马里亚纳群岛1899年由西班牙售予德国，1914年日本占领。1944年美方取得控制，空缺限于1919年底以前。 |
| 69 | [巴西巴拉那州沿海](https://www.ibge.gov.br/en/geosciences/atlas-en/national/18279-national-atlas-of-brazil.html) | 117.426 | 1900–1919 巴西 | 巴拉那州大西洋沿岸，空缺期属巴西。 |
| 70 | [南设得兰群岛东北部](https://www.ats.aq/e/antarctictreaty.html) | 115.467 | 1900–1999 南极洲 | 南极洲地理单元，南极条约冻结既有声索，未裁定主权。 |
| 71 | [阿尔达布拉环礁](https://www.sif.sc/aldabra) | 112.617 | 1900–1919 英国 | 阿尔达布拉原由英属毛里求斯管理，1903年划入英属塞舌尔。1965年划入英属印度洋领地，1976年归独立的塞舌尔。空缺止于1919年。 |
| 72 | [意大利撒丁岛西南圣安蒂奥科岛](https://www.sardegnaturismo.it/en/explore/santantioco) | 110.690 | 1900–1945 意大利王国 / 1946–2000 意大利 | 撒丁岛为意大利领土，战后采用图集意大利编号。 |
| 73 | [浙江岱山附近](https://dfz.zj.gov.cn/zlyz/ossfs/h5/ZS-Z-330902-2007-001-0101/files/basic-html/page85.html) | 110.467 | 1900–1911 清朝 / 1912–1938 中华民国 / 1939–1945 大日本帝国 / 1946–1949 中华民国 / 1950–2000 中华人民共和国 | 岱山所在舟山群岛1939年遭日军占领，1945年抗战胜利，1950年舟山易手。日占期以图集日本编号近似表示。 |
| 74 | [福克兰群岛北部](https://lordslibrary.parliament.uk/sovereignty-since-the-ceasefire-the-falklands-40-years-on/) | 110.317 | 1900–1919 英国 | 英国自1833年设常设行政机构，阿根廷亦声索主权。1982年曾短期由阿方占领，按图集年度处理。 |
| 75 | [科斯雷岛](https://www.nps.gov/articles/upload/02-Essay-2-A-Sea-of-Islands.pdf) | 110.083 | 1900–1913 德属新几内亚 / 1914–1919 大日本帝国 | 德国1899年购得加罗林群岛，1914年日本占领。图集以德属新几内亚表示德国在该区域的殖民管理，空缺止于1919年。 |
| 76 | [广东南澳岛](https://daj.shantou.gov.cn/daj/kzda/201506/28b4677965d94dab9ffcd9ee380321d0.shtml) | 108.592 | 1900–1911 清朝 / 1912–1938 中华民国 / 1939–1945 大日本帝国 / 1946–1949 中华民国 / 1950–2000 中华人民共和国 | 南澳岛1938年遭日军占领，期间曾短暂收复，1945年日本投降。按年度及图集分期近似表示。 |
| 77 | [希腊伊奥斯岛](https://www.visitgreece.gr/islands/cyclades/ios/) | 108.552 | 1900–2000 希腊 | 伊奥斯岛属于希腊基克拉泽斯群岛。 |
| 78 | [南极半岛西岸](https://www.ats.aq/e/antarctictreaty.html) | 107.159 | 1900–1999 南极洲 | 南极洲地理单元，南极条约冻结既有声索，未裁定主权。 |
| 79 | [挪威罗弗敦附近](https://www.regjeringen.no/en/the-government/previous-governments/regjeringer-siden-1814/historiske-regjeringer/ministries-1905---1940/christian-michelsens-government-1905---1/id507098/) | 106.806 | 1900–1904 瑞典—挪威联合王国 / 1905–2000 挪威 | 挪威与瑞典的王朝联合于1905年解体。 |
| 80 | [马克萨斯群岛乌阿普岛](https://ehrafworldcultures.yale.edu/cultures/ox06/summary) | 105.397 | 1900–1902 法兰西第三共和国 / 1903–2000 法属波利尼西亚 | 马克萨斯群岛归法国管治，1903年起采用图集法属波利尼西亚地区编号。 |
| 81 | [南桑威奇群岛蒙塔古岛](https://laws.gov.gs/wp-content/uploads/2022/03/1908.pdf#page=108) | 104.800 | 1900–1907 南桑威奇群岛（未定属） / 1908–1919 英国 | 1908年英方制诰将南桑威奇群岛列入福克兰属地管理，之前沿用该群岛地理编号标为未定属。仅补至1919年。 |
| 82 | [巴西亚马孙河口东部沿岸](https://www.ibge.gov.br/en/geosciences/atlas-en/national/18279-national-atlas-of-brazil.html) | 102.862 | 1900–2000 巴西 | 该处位于巴西北部海岸，沿用邻近陆地的巴西归属。 |
| 83 | [天宁岛](https://repository.library.noaa.gov/view/noaa/66434/noaa_66434_DS1.pdf) | 101.766 | 1900–1913 德意志帝国 / 1914–1919 大日本帝国 | 北马里亚纳群岛1899年由西班牙售予德国，1914年日本占领。1944年美方取得控制，空缺限于1919年底以前。 |
| 84 | [挪威罗弗敦群岛](https://www.regjeringen.no/en/the-government/previous-governments/regjeringer-siden-1814/historiske-regjeringer/ministries-1905---1940/christian-michelsens-government-1905---1/id507098/) | 101.655 | 1900–1904 瑞典—挪威联合王国 / 1905–2000 挪威 | 挪威与瑞典的王朝联合于1905年解体。 |
| 85 | [挪威西部海岸](https://www.regjeringen.no/en/the-government/previous-governments/regjeringer-siden-1814/historiske-regjeringer/ministries-1905---1940/christian-michelsens-government-1905---1/id507098/) | 100.763 | 1900–1904 瑞典—挪威联合王国 / 1905–2000 挪威 | 挪威与瑞典的王朝联合于1905年解体。 |
| 86 | [吉尔伯特群岛奥诺托阿岛](https://www.kiribati.gov.ki/know-kiribati/history) | 100.395 | 1900–1919 英国 | 英国1892年宣布吉尔伯特群岛保护地，1979年基里巴斯独立。空缺止于1919年。 |
| 87 | [北地群岛克鲁普斯卡娅岛](https://history.state.gov/historicaldocuments/frus1923v01/d166) | 100.243 | 1900–1915 北地群岛（未定属） / 1916–1917 俄罗斯帝国 / 1918–1919 苏维埃俄国 | 北地群岛西部，1913年俄国考察队发现，按现有分区规则以1916年通告及1918年图集标识分期。发现前单列未定属。 |
