"""DATA-038. Build historical events and the independent DATA-034 parcel catalogue."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse

from shapely.geometry import shape, Point
from shapely.geometry.polygon import orient
from pyproj import Geod
from historical_land_places import PLACES, NATIONS, STATES
from historical_land_readings import DATES, SPECIAL, ACTORS, ACTIONS
from historical_land_early import NOTES as EARLY
from historical_land_middle import NOTES as MIDDLE
from historical_land_late import NOTES as LATE
from historical_us_cities import SEATS, SEAT_TOWNS, SEAT_SOURCES

GEOD = Geod(ellps="WGS84")

DATA = Path(__file__).resolve().parents[1] / "b-Data"
FIELD = DATA / "事件场/historical-events.json"
PARCEL_FIELD = DATA / "区域场/westward-parcels.json"
ATLAS = DATA / "区域场/north-america-history.json"
PREFIX = "westward-"
# Coordinates indicate a handover site or the affected North American region.
# Duration is a display interval in calendar days only.
TERRITORY = [
    ("st-croix", "1798-10-25", [-67.781, 45.946], 180, "英美确认圣克罗伊河源头",
     "英美委员依据《杰伊条约》确认了圣克罗伊河及其源头。从这里向正北划线，应该在哪一列高地转向西南，两国仍各执一词。两条主张线之间的森林和河谷成为争夺焦点。",
     "https://www.internationalboundarycommission.org/uploads/sectional-reports/Source%20St%20Croix%20River%20to%20Atlantic%20Ocean%201934.pdf#page=25"),
    ("oregon-london", "1824-06-29", [-117.98, 48.98], 180, "英美在伦敦商议俄勒冈边界",
     "美国代表拉什在这轮谈判中主张，美国领土从北纬42度至少延伸到51度。英方提出从北纬49度转沿哥伦比亚河水系入海，拉什愿以49度线折中，双方未能达成协议。",
     "https://history.state.gov/historicaldocuments/frus1872p2v5/d123"),
    ("oregon-renewal", "1827-08-06", [-123.82, 46.19], 180, "英美续订俄勒冈开放协定",
     "英美在伦敦签约，无限期延续俄勒冈地区向两国居民开放的安排。自次年十月二十日以后，任何一方都可提前十二个月通知对方终止协定。两国仍保留各自的领土主张。",
     "https://www.presidency.ucsb.edu/documents/first-annual-message-6"),
    ("aroostook", "1839-02-27", [-67.95, 46.77], 180, "阿鲁斯图克争端引发对峙",
     "缅因州派人前往阿鲁斯图克河谷制止伐木，州土地官员遭英属新不伦瑞克方面扣押。缅因动员民兵后，英美代表在华盛顿签署备忘录，寻求撤兵并暂缓行使排他管辖权。",
     "https://www.presidency.ucsb.edu/documents/special-message-3312"),
    ("oregon-basin", "1844-09-20", [-119.27, 46.26], 180, "美国主张哥伦比亚河流域",
     "美国国务卿卡尔霍恩向英国代表申明，美国对哥伦比亚河整个流域享有权利。他又援引西班牙转让的权利，提出对流域以外地区的要求。英国坚持两国有共同占用的权利。",
     "https://history.state.gov/historicaldocuments/frus1872p2v5/d123"),
    ("oregon-polk", "1845-03-04", [-122.61, 45.66], 180, "波尔克宣示俄勒冈主权",
     "波尔克总统在就职演说中宣称美国对俄勒冈地区拥有明确的权利。当地仍按英美协定向两国居民开放。英国哈得孙湾公司经营温哥华堡，威拉米特河谷的移民也建立了临时政府。",
     "https://www.presidency.ucsb.edu/documents/inaugural-address-30"),
    ("oregon-offer", "1845-07-12", [-122.67, 49], 180, "美国再提北纬49度方案",
     "美国国务卿布坎南向英方提议，从落基山沿北纬49度直达太平洋，并向英国开放温哥华岛在这条纬线以南的港口。英方拒绝了这项方案，双方仍未划定国界。",
     "https://history.state.gov/historicaldocuments/frus1872p2v5/d35"),
    ("oregon-withdrawal", "1845-08-30", [-123.09, 48.88], 180, "美方撤回俄勒冈妥协方案",
     "布坎南正式撤回七月提出的划界方案。他在照会中重申，美国对北纬42度至54度40分之间的整个俄勒冈地区拥有权利。两国居民仍然可以按原有协定在当地活动。",
     "https://history.state.gov/historicaldocuments/frus1872p2v5/d123"),
    ("san-juan-channels", "1857-10-28", [-122.75, 48.57], 180, "英美各执一条海峡界线",
     "英国勘界委员普雷沃斯提出，边界应通过圣胡安群岛以东的罗萨里奥海峡。美国主张走群岛以西的哈罗海峡。两条水道都通向南方，选哪一条决定了其间各岛的归属。",
     "https://history.state.gov/historicaldocuments/frus1872p2v5/d115"),
    ("pig-war", "1859-06-15", [-123.022, 48.461], 180, "圣胡安岛爆发猪战争危机",
     "美国移民卡特勒打死了一头闯进菜园的猪。猪属于英国哈得孙湾公司，英方威胁逮捕卡特勒。岛上的美国移民求援，围绕谁能在岛上执法的纠纷很快引来两国军队。",
     "https://www.nps.gov/sajh/learn/historyculture/the-pig-war.htm"),
    ("san-juan-camps", "1860-03-23", [-123.151, 48.584], 180, "英美在圣胡安岛分驻两营",
     "英国皇家海军陆战队在圣胡安岛西北部登陆，美军已驻扎在岛的南端。双方同意在水道边界确定之前共同驻守这座岛。两处营地分居岛的两端，岛上没有划出国界。",
     "https://www.nps.gov/places/english-camp.htm"),
    ("washington-arbitration", "1871-05-08", [-123.15, 48.65], 180, "英美同意交付德皇仲裁",
     "英美签订《华盛顿条约》。第三十四条请德国皇帝在哈罗海峡与罗萨里奥海峡之间作出选择，判定哪条水道更符合1846年《俄勒冈条约》的原意。双方同意接受最终裁决。",
     "https://history.state.gov/historicaldocuments/frus1872p2v5/d138"),
    ("lynn-canal", "1899-10-20", [-135.2392, 59.6969], 180, "英美约定林恩湾临时边界",
     "英美就阿拉斯加与加拿大之间的林恩湾北端争界交换照会，约定在两条淘金通道上以奇尔库特山口和怀特山口的顶端为临时分界。双方还在道尔顿小道一带另定临时管辖线。",
     "https://history.state.gov/historicaldocuments/frus1899/d297"),
    ("adams-onis-signing", "1819-02-22", [-77.04,38.9], 450, "美西签署《亚当斯—奥尼斯条约》",
     "两国在华盛顿约定，西班牙把佛罗里达让给美国。双方还划定了从萨宾河延伸至太平洋的边界。条约仍待批准。",
     "https://tile.loc.gov/storage-services/service/ll/lltreaties/lltreaties-ustbv011/lltreaties-ustbv011.pdf#page=553"),
    ("guadalupe-hidalgo", "1848-02-02", [-99.12,19.48], 112, "美墨签署和平条约",
     "两国在瓜达卢佩·伊达尔戈签约，约定结束美墨战争。墨西哥放弃对得克萨斯的主张，承认格兰德河为边界。",
     "https://www.archives.gov/milestone-documents/treaty-of-guadalupe-hidalgo"),
    ("gadsden-signing", "1853-12-30", [-99.13,19.43], 177, "美墨签订加兹登购地条约",
     "美国为修建南线铁路寻求通道。两国签下初约后，美国参议院缩小了购地范围，并降低了购买金额。",
     "https://history.state.gov/milestones/1830-1860/gadsden-purchase"),
    ("oklahoma-organic-act", "1890-05-02", [-97.42,35.88], 240, "美国设立俄克拉何马领地",
     "国会通过组织法，在原印第安领地的西部设立领地政府。多处原住民族保留地也被划入新领地。",
     "https://www.okhistory.org/publications/enc/entry?entry=OR004"),
    ("cherokee-outlet", "1893-08-19", [-97.88,36.43], 200, "克利夫兰公布切罗基出口地开放令",
     "美国总统宣布将在九月开放切罗基出口地供移民登记定居。公告划定开放范围，也规定了申请土地的条件。",
     "https://www.govinfo.gov/content/pkg/STATUTE-28/pdf/STATUTE-28-Pg1222.pdf"),
    ("paris-west", "1783-09-03", [-90.2,38.62], 500, "《巴黎条约》划定美国西界",
     "英美约定美国西界大体沿密西西比河。此处标出受条约影响的河段，英军撤离各据点及原住民族土地交涉另有进程。",
     "https://www.archives.gov/milestone-documents/treaty-of-paris"),
    ("vermont", "1791-03-04", [-72.58,44.22], 450, "佛蒙特加入美国",
     "佛蒙特共和国作为第十四州加入联邦。",
     "https://www.senate.gov/states/VT/timeline.shtml"),
    ("natchez", "1798-03-30", [-91.4,31.56], 440, "西班牙撤出纳奇兹",
     "西班牙撤离纳奇兹，美方接管当地据点。1795 年条约划界与当地交接相隔数年。",
     "https://irma.nps.gov/DataStore/FileSource/Get/2203146?filename=AnnBehaAssoc._1997_NatchezNationalHistoricalParkNatchezMississippiHistoricResourceStudy.pdf#page=33"),
    ("louisiana-purchase", "1803-04-30", [-94.3,40.3], 690, "美国向法国购买路易斯安那",
     "美法购地条约署期为 4 月 30 日。图标位于购地范围内，南北两部分稍后分别交接。",
     "https://www.archives.gov/milestone-documents/louisiana-purchase-treaty"),
    ("lower-louisiana", "1803-12-20", [-90.064,29.958], 435, "美国接收下路易斯安那",
     "法国在新奥尔良向美国移交下路易斯安那。",
     "https://www.nps.gov/articles/000/louisiana-territory-officially-transferred.htm"),
    ("upper-louisiana", "1804-03-10", [-90.186,38.626], 480, "美国接收上路易斯安那",
     "圣路易斯先由西班牙交给法国，次日法方向美国移交上路易斯安那。",
     "https://www.nps.gov/articles/u-s-takes-possession-of-louisiana.htm"),
    ("baton-rouge", "1810-12-10", [-91.19,30.45], 480, "美国接管巴吞鲁日",
     "美方接管西佛罗里达共和国的巴吞鲁日。西班牙此时仍控制莫比尔和彭萨科拉。",
     "https://www.westfelicianamuseum.org/westflorida"),
    ("mobile", "1813-04-15", [-88.04,30.69], 480, "美国接管莫比尔",
     "西班牙驻军交出莫比尔，美方接管西佛罗里达的莫比尔地区。",
     "https://tile.loc.gov/storage-services/public/gdcmassbookdig/westfloridaitsre00cham/westfloridaitsre00cham_bw.pdf#page=62"),
    ("red-river", "1818-10-20", [-97.24,48.86], 680, "英美沿北纬49度划界",
     "英美签订协定，以北纬49度划定伍兹湖以西至落基山脉一段的边界。西北海岸另行约定共同使用。",
     "https://avalon.law.yale.edu/19th_century/conv1818.asp"),
    ("adams-onis", "1821-02-22", [-93.67,31.42], 496, "美西边界条约生效",
     "美西交换《亚当斯—奥尼斯条约》批准书，确定路易斯安那购地的西界等边界，佛罗里达于当年7月分区交接。",
     "https://tile.loc.gov/storage-services/service/ll/llscd/llsp005/llsp005.pdf#page=137"),
    ("east-florida", "1821-07-10", [-81.31,29.89], 500, "美国接收东佛罗里达",
     "西班牙在圣奥古斯丁向美国交接东佛罗里达。",
     "https://staughs.com/act-of-transfer-to-east-florida-july-10-1821/"),
    ("west-florida", "1821-07-17", [-87.215,30.41], 500, "西班牙移交彭萨科拉",
     "美方在彭萨科拉接收西班牙尚辖的西佛罗里达地区。",
     "https://npgallery.nps.gov/GetAsset/25abcc48-adda-4c81-afc7-eb2b1a2bc880/#page=3"),
    ("maine", "1842-08-09", [-68.69,46.77], 540, "英美划定缅因东北界",
     "《韦伯斯特—阿什伯顿条约》划分缅因与新不伦瑞克之间的争议土地。",
     "https://history.state.gov/milestones/1830-1860/webster-treaty"),
    ("texas", "1845-12-29", [-97.74,30.27], 650, "美国兼并得克萨斯",
     "得克萨斯共和国以州的身份加入美国。共和国声索的西南边界仍有争议。",
     "https://www.tsl.texas.gov/ref/abouttx/annexation/timeline.html"),
    ("oregon", "1846-06-15", [-122.3,47.64], 680, "英美签订《俄勒冈条约》",
     "双方约定从落基山脉向西大体沿北纬49度划界，再经海峡通向太平洋。温哥华岛仍归英方。",
     "https://tile.loc.gov/storage-services/service/ll/lltreaties/lltreaties-ustbv012/lltreaties-ustbv012.pdf#page=107"),
    ("mexican-cession", "1848-05-30", [-119.5,36.6], 720, "墨西哥向美国割让加州等地",
     "2 月 2 日签署的《瓜达卢佩·伊达尔戈条约》在克雷塔罗交换批准书。图标标在割让范围内的上加利福尼亚。",
     "https://www.archives.gov/milestone-documents/treaty-of-guadalupe-hidalgo"),
    ("gadsden", "1854-06-30", [-110.98,31.94], 720, "加兹登购地生效",
     "美墨交换修订后的条约批准书，美国购得今亚利桑那州南部和新墨西哥州西南部的土地。",
     "https://www.govinfo.gov/content/pkg/STATUTE-18/pdf/STATUTE-18-PgT503.pdf#page=1"),
    ("alaska-sale", "1867-03-30", [-151.4,64.9], 200, "美俄签订阿拉斯加购地条约",
     "美俄在华盛顿签约，约定以720万美元转让俄属北美。图标标在购地范围内。",
     "https://history.state.gov/milestones/1866-1898/alaska-purchase"),
    ("alaska-transfer", "1867-10-18", [-135.34,57.05], 720, "美国正式接收阿拉斯加",
     "俄美两国在锡特卡举行交接仪式，俄属北美正式移交美国。",
     "https://home.nps.gov/places/american-flag-raising-site.htm"),
    ("san-juan", "1872-10-21", [-123.05,48.54], 550, "圣胡安群岛裁归美国",
     "英美将海峡边界争议交付仲裁。裁决采用哈罗海峡一线，圣胡安群岛归美。",
     "https://www.nps.gov/sajh/learn/historyculture/the-pig-war.htm"),
    ("puerto-rico-occupation", "1898-10-18", [-66.116,18.466], 175, "美军接管波多黎各",
     "西班牙撤出波多黎各，美军在圣胡安接管。美西领土转让条约尚未生效。",
     "https://tile.loc.gov/storage-services/service/ll/usrep/usrep182/usrep182001/usrep182001.pdf#page=2"),
    ("puerto-rico-cession", "1899-04-11", [-66.49,18.24], 600, "西班牙将波多黎各割让美国",
     "美西交换1898年《巴黎条约》批准书，西班牙将波多黎各割让给美国。",
     "https://tile.loc.gov/storage-services/service/ll/lltreaties/lltreaties-ustbv011/lltreaties-ustbv011.pdf#page=633"),
]

# Select one representative parcel for each instrument. For approvals use the
# atlas's documented point. A shared date alone is not a grouping rule.
LAND = [
    ("R1", "1784-10-22", "美方与六族代表签订斯坦威克斯堡条约",
     "条约要求六族放弃规定界线以西的土地要求，签约代表的授权与条款受到质疑。",
     "https://home.nps.gov/articles/000/treaty-and-land-transaction-of-1784.htm"),
    ("R7", "1790-08-07", "《纽约条约》划定穆斯科吉土地边界",
     "美国与穆斯科吉代表约定佐治亚一带的边界，涉及奥科尼河沿岸土地。",
     "https://americanindian.si.edu/static/nationtonation/pdf/muscogee-treaty-1790.pdf#page=3"),
    ("R11", "1795-08-03", "《格林维尔条约》划分俄亥俄土地",
     "美国与多个原住民族代表约定新边界，美方取得今俄亥俄州大片土地及若干分散地块。",
     "https://www.nps.gov/articles/000/american-revolution-in-the-ohio-country.htm"),
    ("R50", "1804-11-03", "索克与福克斯代表签署割地条约",
     "圣路易斯条约涉及密西西比河以东大片土地。签约代表是否有权让出这些土地，后来引发争议。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7.pdf#page=98"),
    ("R67", "1808-11-10", "奥塞奇代表在克拉克堡签约割地",
     "大奥塞奇和小奥塞奇代表签约，美国取得今密苏里和阿肯色一带的部分土地。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7.pdf#page=121"),
    ("R75", "1814-08-09", "《杰克逊堡条约》迫使穆斯科吉割地",
     "战争结束后，美国要求穆斯科吉交出今阿拉巴马、佐治亚两州的大量土地，包括曾与美方结盟者的土地。",
     "https://www.nps.gov/articles/treaty-of-fort-jackson.htm"),
    ("R100", "1818-10-19", "奇克索割让田纳西河以西土地",
     "奇克索代表签约，向美国让出田纳西河与密西西比河之间的部分土地。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg192.pdf#page=1"),
    ("R118", "1823-09-18", "佛罗里达原住民族被限居半岛内陆",
     "穆尔特里溪条约要求原住民族放弃对佛罗里达大部分土地的权利，并划定内陆保留地。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg224.pdf#page=1"),
    ("R123", "1825-06-02", "奥塞奇割让大平原部分土地",
     "条约划出奥塞奇保留地，并规定向美国让出的土地范围。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg240.pdf#page=1"),
    ("R156", "1830-09-27", "乔克托被迫割让密西西比河以东故土",
     "《舞兔溪条约》规定向美国割让东部土地，大批乔克托人随后被迫西迁。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg333.pdf#page=1"),
    ("R203", "1835-12-29", "少数切罗基代表签署《新埃科塔条约》",
     "签约者未获切罗基民族政府授权。美方随后以这份割让东部土地的条约为依据强制迁徙。",
     "https://www.nps.gov/articles/000/cherokee-resistance-and-relocation.htm"),
    ("R205", "1836-03-28", "奥达瓦与奥吉布瓦割让密歇根土地",
     "条约涉及密歇根上、下半岛的部分土地，另列保留地及使用权条款。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg490.pdf#page=2"),
    ("R261", "1842-10-04", "奥吉布瓦割让苏必利尔湖南岸土地",
     "拉普安特条约将湖岸大片土地划给美国，同时列有狩猎等使用权条款。",
     "https://www.archives.gov/research/native-americans/treaties/catalog-links"),
    ("R262", "1842-10-11", "索克与福克斯割让艾奥瓦土地",
     "条约将两族在艾奥瓦领地内的土地让给美国，并分阶段规定迁离期限。",
     "https://www.govinfo.gov/content/pkg/STATUTE-7/pdf/STATUTE-7-Pg596.pdf#page=1"),
    ("R289", "1851-07-23", "达科他代表签署明尼苏达割地条约",
     "西塞顿和瓦佩顿两个达科他群体在特拉弗斯德苏签约。该年另有一份涉及其他达科他群体的割地条约。",
     "https://www.mnhs.org/traversedessioux/learn"),
    ("R332", "1854-09-30", "奥吉布瓦割让苏必利尔湖西北土地",
     "美国与奥吉布瓦代表在拉普安特签约，约定割让范围并划出多处保留地。",
     "https://www.govinfo.gov/content/pkg/STATUTE-10/pdf/STATUTE-10-Pg1109.pdf#page=1"),
    ("R364", "1855-06-09", "雅卡马等族签约割让西北土地",
     "条约规定雅卡马等族让出的土地与保留地范围，同时保留部分传统捕鱼等权利。",
     "https://www.govinfo.gov/content/pkg/STATUTE-12/pdf/STATUTE-12-Pg951.pdf#page=1"),
    ("R408", "1857-09-24", "波尼割让内布拉斯加大片土地",
     "波尼代表在泰布尔溪签订条约，美国取得条约所列土地，另划定保留地。",
     "https://www.govinfo.gov/content/pkg/STATUTE-11/pdf/STATUTE-11-Pg729.pdf#page=1"),
    ("R410", "1858-04-19", "扬克顿达科他代表签约割地",
     "扬克顿代表签约，条约划定让出的土地和密苏里河沿岸保留地。",
     "https://ujs.sd.gov/media/mubfrjd2/31007_state_v_winckler_briefs_compressed-1.pdf#page=79"),
    ("R426", "1861-02-18", "部分夏延和阿拉帕霍代表签约割地",
     "《怀斯堡条约》缩小了美方承认的土地范围。签名代表并未取得所有群体的同意。",
     "https://www.govinfo.gov/content/pkg/STATUTE-12/pdf/STATUTE-12-Pg1163.pdf#page=1"),
    ("R441", "1863-06-09", "内兹珀斯保留地大幅缩小",
     "部分内兹珀斯代表签署新条约，多个群体拒绝承认签约者有权处置自己的土地。",
     "https://www.nps.gov/nepe/learn/historyculture/treaty-of-1863.htm"),
    ("R511", "1867-10-21", "基奥瓦与科曼奇签署梅迪辛洛奇条约",
     "条约规定新的保留地范围，同时附有保留地以外狩猎等条款。",
     "https://www.govinfo.gov/content/pkg/STATUTE-15/pdf/STATUTE-15-Pg581.pdf#page=1"),
    ("R517", "1868-05-07", "克罗族条约划定新保留地",
     "克罗族代表与美国签约，条约重新划定保留地，并规定保留地以外土地的使用条件。",
     "https://www.govinfo.gov/content/pkg/STATUTE-15/pdf/STATUTE-15-Pg649.pdf#page=1"),
    ("R597", "1877-02-28", "美国以法令强占黑山地区",
     "美国国会通过法令，强制取得黑山等地。此处区分1876年协议和1877年法令。",
     "https://www.govinfo.gov/app/details/STATUTE-19/STATUTE-19-Pg254"),
    ("R616", "1880-03-06", "犹特代表签署科罗拉多割地协议",
     "协议规定让出科罗拉多州内的大片土地，后续尚有国会立法和部族确认程序。",
     "https://www.govinfo.gov/content/pkg/SERIALSET-01885_00_00-016-0114-0000/pdf/SERIALSET-01885_00_00-016-0114-0000.pdf#page=1"),
    ("S3991", "1888-05-01", "国会批准蒙大拿北部割地协议",
     "法案批准涉及黑脚等多个原住民族的协议，缩小保留地范围。",
     "https://www.govinfo.gov/content/pkg/STATUTE-25/pdf/STATUTE-25-Pg113.pdf#page=1"),
    ("R699", "1889-03-02", "国会通过拆分大苏族保留地法案",
     "法案要求划分多个保留地，并就其余土地的让出规定同意条件。土地开放发生在其后。",
     "https://www.govinfo.gov/content/pkg/STATUTE-25/pdf/STATUTE-25-Pg888.pdf#page=1"),
    ("R717", "1892-07-01", "国会立法收回科尔维尔保留地北部",
     "法案涉及华盛顿州科尔维尔保留地北半部，对拨地与后续开放另作规定。",
     "https://www.govinfo.gov/content/pkg/STATUTE-27/pdf/STATUTE-27-Pg62.pdf#page=1"),
    ("ratification-b0743a68c4b4", "1896-06-10", "国会批准黑脚族割地协议",
     "黑脚族代表于1895年签约。此处标示协议涉及的地区，测界与开放土地另有程序。",
     ""),
    ("ratification-ec4db229cb42", "1896-06-10", "国会批准贝尔克纳普堡割地协议",
     "协议涉及小落基山脉一带，国会批准日期与实际测量、开放日期有别。",
     ""),
    ("ratification-c85f33c87be8", "1897-06-07", "国会有条件批准温泉购地协议",
     "东肖松尼与北阿拉帕霍的协议经修订后获国会批准，仍须部族接受修订条件。接受日期待核。",
     ""),
    ("ratification-193179724ad4", "1900-06-06", "国会批准霍尔堡割地协议",
     "美国国会批准涉及肖松尼与班诺克的1898年协议，标点对应霍尔堡一带。",
     ""),
]

# DATA-038: keep a small set of well-documented Indigenous land events in the
# global timeline. The full 420 parcel explanations remain searchable in the
# dedicated parcel index.
FEATURED = {
    "R1": "westward-treaty-fort-stanwix",
    "R7": "westward-treaty-new-york",
    "R11": "westward-treaty-greenville",
    "R50": "westward-treaty-st-louis",
    "R67": "westward-treaty-fort-clark",
    "R75": "westward-treaty-fort-jackson",
    "R100": "westward-treaty-chickasaw-cession",
    "R118": "westward-treaty-moultrie-creek",
    "R156": "westward-treaty-dancing-rabbit-creek",
    "R203": "westward-treaty-new-echota",
    "R205": "westward-treaty-washington-1836",
    "R261": "westward-treaty-la-pointe-1842",
    "R262": "westward-treaty-sauk-fox-iowa",
    "R289": "westward-treaty-traverse-des-sioux",
    "R332": "westward-treaty-la-pointe-1854",
    "R364": "westward-treaty-yakama",
    "R408": "westward-treaty-pawnee",
    "R441": "westward-treaty-nez-perce-1863",
    "R598": "westward-act-black-hills",
    "R511": "westward-treaty-medicine-lodge",
    "R699": "westward-act-great-sioux-reservation",
}
APPROVAL_IDS = {
    "ratification-b0743a68c4b4": "westward-act-blackfeet-cession-approval",
    "ratification-ec4db229cb42": "westward-act-fort-belknap-cession-approval",
    "ratification-c85f33c87be8": "westward-act-wind-river-cession-approval",
    "ratification-193179724ad4": "westward-act-fort-hall-cession-approval",
}
EVENT_COPY = {
    "westward-treaty-fort-stanwix": ("《斯坦威克斯堡条约》", "六族代表同美国签约，放弃条约划界线以西的土地权利主张。签约代表的授权受到质疑，边境冲突并未止息。"),
    "westward-treaty-new-york": ("《纽约条约》", "美国与穆斯科吉代表重划佐治亚西部边界，奥科尼河以东土地转归美国，双方此后仍持续争执边界。"),
    "westward-treaty-greenville": ("签订《格林维尔条约》", "怀恩多特、肖尼等族与美国议和，西北印第安战争结束。美方取得界线东南的大片土地和沿途多处据点。"),
    "westward-treaty-st-louis": ("《圣路易斯条约》", "索克与福克斯代表签约让出密西西比河以东大片土地。签约权限受到质疑，土地争端成为后来黑鹰战争的起因之一。"),
    "westward-treaty-fort-clark": ("克拉克堡奥塞奇割地条约", "奥塞奇代表向美国让出密苏里与阿肯色部分土地，联邦借此扩大密西西比河以西的管辖范围。"),
    "westward-treaty-fort-jackson": ("《杰克逊堡条约》", "战败后的穆斯科吉被迫割让大批土地，连曾与美军结盟者的家园也被纳入，佐治亚与阿拉巴马扩张加速。"),
    "westward-treaty-chickasaw-cession": ("奇克索割让田纳西河以西土地", "奇克索依约让出田纳西河与密西西比河之间土地，美国由此连通南部边境并推进向西移民。"),
    "westward-treaty-moultrie-creek": ("《穆尔特里溪条约》", "条约迫使佛罗里达原住民族放弃半岛大部土地并迁入内陆保留地，殖民者与种植园向佛州推进。"),
    "westward-treaty-dancing-rabbit-creek": ("《舞兔溪条约》", "乔克托被迫割让密西西比河以东故土并迁往印第安领地，成为美国强制迁移政策的重要先例。"),
    "westward-treaty-new-echota": ("《新埃科塔条约》", "少数未获切罗基民族政府授权的代表签约。美国据此主张取得东部土地，并为1838年强制迁徙提供依据。"),
    "westward-treaty-washington-1836": ("《华盛顿条约》重划奥达瓦与奥吉布瓦土地", "奥达瓦与奥吉布瓦让出密歇根大片土地，同时保留若干居住地与使用权，密歇根定居区随之扩展。"),
    "westward-treaty-la-pointe-1842": ("《拉普安特条约》割让苏必利尔湖南岸", "奥吉布瓦让出苏必利尔湖南岸矿林地，同时保留狩猎等权利。条约引发后续资源开发与权利争端。"),
    "westward-treaty-sauk-fox-iowa": ("索克与福克斯割让艾奥瓦土地", "两族约定分期迁离并让出艾奥瓦土地，为联邦将密西西比河西岸土地开放给移民铺路。"),
    "westward-treaty-traverse-des-sioux": ("《特拉弗斯德苏条约》", "西塞顿与瓦佩顿达科他代表让出明尼苏达大片土地。条约安排的款项与保留地制度造成长期冲突。"),
    "westward-treaty-la-pointe-1854": ("《拉普安特条约》重划奥吉布瓦保留地", "奥吉布瓦让出苏必利尔湖西北大片土地并保留多处保留地，矿业与移民定居由此向内陆扩张。"),
    "westward-treaty-yakama": ("《雅卡马条约》", "雅卡马等族让出华盛顿东部大片土地，保留地之外仍保有部分捕鱼等权利，后续冲突持续多年。"),
    "westward-treaty-pawnee": ("《泰布尔溪条约》", "波尼让出内布拉斯加大部并迁入较小保留地，定居移民与铁路建设进一步挤压其生计空间。"),
    "westward-treaty-nez-perce-1863": ("《内兹珀斯条约》缩小保留地", "部分内兹珀斯代表签署新约，大幅缩小联邦承认的保留地。拒绝签约的群体保留原乡并持续抵抗。"),
    "westward-act-black-hills": ("1877年法令强占黑山", "国会以法令单方面取得黑山等地，绕过条约要求的部族同意。最高法院后来确认其构成征收。"),
    "westward-treaty-medicine-lodge": ("《梅迪辛洛奇条约》", "基奥瓦、科曼奇等族被要求迁入新保留地并放弃区外居住权，条约仍保留有条件的狩猎权。"),
    "westward-act-great-sioux-reservation": ("1889年法案拆分大苏族保留地", "国会将大苏族保留地拆分为数块，并以签署同意作为其余土地让出的条件。后续开放土地引发持续争议。"),
    "westward-act-blackfeet-cession-approval": ("国会批准黑脚族割地协议", "黑脚族代表于1895年签约，国会批准协议。实际测界与土地开放另有程序，不能视作同日完成移交。"),
    "westward-act-fort-belknap-cession-approval": ("国会批准贝尔克纳普堡割地协议", "国会批准涉及小落基山脉一带的协议。测量与开放土地另有程序，批准日不等于迁离或交地日。"),
    "westward-act-wind-river-cession-approval": ("国会有条件批准温泉购地协议", "东肖松尼与北阿拉帕霍协议经修订后获批，部族接受条件与后续交地仍须另行完成。"),
    "westward-act-fort-hall-cession-approval": ("国会批准霍尔堡割地协议", "国会批准肖松尼与班诺克的协议，涉及霍尔堡周边土地。批准日与测界、开放日期不同。"),
}
EVENT_COPY.update({
    "westward-vermont": ("佛蒙特加入美国", "佛蒙特共和国经谈判解决与纽约州的边界争端后加入联邦，成为第十四州并扩大美国东北部疆域。"),
    "westward-natchez": ("美国接管纳奇兹", "西班牙撤离纳奇兹后，美方接收密西西比河沿岸据点。交接落实了此前美西划界安排。"),
    "westward-louisiana-purchase": ("美国签约购买路易斯安那", "美法签约转让密西西比河以西的路易斯安那，购地使美国疆域近乎倍增，具体边界仍待协商。"),
    "westward-lower-louisiana": ("美国接收下路易斯安那", "法国在新奥尔良正式移交下路易斯安那，美国取得密西西比河口与重要港口，购地开始实际交接。"),
    "westward-upper-louisiana": ("美国接收上路易斯安那", "圣路易斯先由西班牙交法国，再由法国移交美国。密西西比河上游据点纳入美国管辖。"),
    "westward-baton-rouge": ("美国接管巴吞鲁日", "美国以路易斯安那购地为依据接管巴吞鲁日。西班牙仍控制莫比尔与彭萨科拉，西佛罗里达归属未定。"),
    "westward-mobile": ("美国接管莫比尔", "西班牙驻军交出莫比尔，美方控制墨西哥湾沿岸港口，西佛罗里达其余地区仍待解决。"),
    "westward-red-river": ("英美签约划定北纬49度边界", "英美约定北纬49度界线延伸至落基山脉，并暂定西北海岸共同使用，减少了边境冲突风险。"),
    "westward-adams-onis": ("《亚当斯—奥尼斯条约》生效", "美西交换批准书并确定路易斯安那西界与佛罗里达归属，为美国南部和西部疆界提供条约依据。"),
    "westward-east-florida": ("美国接收东佛罗里达", "西班牙在圣奥古斯丁向美国交接东佛罗里达，完成条约规定的领土移交。"),
    "westward-west-florida": ("美国接收彭萨科拉", "美国在彭萨科拉接收西班牙仍控制的西佛罗里达地区，落实沿墨西哥湾的边界安排。"),
    "westward-maine": ("英美划定缅因东北界", "《韦伯斯特—阿什伯顿条约》解决缅因与新不伦瑞克长期争界，划定边界并降低美英冲突风险。"),
    "westward-texas": ("得克萨斯加入美国", "得克萨斯共和国以州身份加入联邦。其声索的格兰德河边界仍与墨西哥相争，随后引发战争。"),
    "westward-oregon": ("英美签订《俄勒冈条约》", "英美以北纬49度大体划分俄勒冈地区，温哥华岛留归英国，避免双方继续争夺太平洋西北地区。"),
    "westward-mexican-cession": ("《瓜达卢佩·伊达尔戈条约》生效", "墨西哥割让加利福尼亚与新墨西哥等地，美国取得太平洋西岸，边界南移并引发大规模迁徙。"),
    "westward-gadsden": ("加兹登购地生效", "美墨批准书交换后，美国取得今亚利桑那南部与新墨西哥西南部，确立南方铁路走廊边界。"),
    "westward-alaska-sale": ("美俄签署阿拉斯加购地条约", "美俄约定以720万美元转让俄属北美，美国取得北太平洋战略据点与广阔资源区。"),
    "westward-alaska-transfer": ("美国正式接收阿拉斯加", "俄美在锡特卡举行交接，俄属北美正式移交美国，阿拉斯加由军事接管进入美国治理。"),
    "westward-san-juan": ("圣胡安群岛裁归美国", "仲裁采用哈罗海峡作为英美边界，圣胡安群岛归美国，结束了两国的猪战争争端。"),
    "westward-puerto-rico-occupation": ("美军接管波多黎各", "西班牙撤军后美军进入圣胡安。此时巴黎条约尚未生效，岛屿仍处于军事占领阶段。"),
    "westward-puerto-rico-cession": ("西班牙割让波多黎各", "美西交换《巴黎条约》批准书，波多黎各正式转归美国，西班牙在加勒比的殖民统治结束。"),
})



# Keep the exact prior generated wording for safe migrations only.
FRONTIER_COPY = {
    "westward-red-river": ("英美划定伍兹湖以西边界", "两国约定从伍兹湖最西北端向南接上北纬49度线，再沿纬线向西划到落基山。山脉以西的西北海岸向两国船只和居民开放十年，双方保留各自的领土主张。"),
    "westward-maine": ("英美划分缅因北部争议地", "英美签订《韦伯斯特—阿什伯顿条约》。缅因与英属新不伦瑞克之间的争议土地中，美国分得7015平方英里，英国分得5012平方英里。双方还议定了五大湖至伍兹湖一带的未决界段。"),
    "westward-oregon": ("英美签订《俄勒冈条约》", "条约将北纬49度边界从落基山向西延至大陆与温哥华岛之间的水道，再折向南，经胡安·德富卡海峡入海。温哥华岛全归英国，条文却没有指明应从圣胡安群岛哪一侧通过。"),
    "westward-san-juan": ("圣胡安群岛裁归美国", "德国皇帝威廉一世依据《华盛顿条约》作出裁决，认定美国主张的哈罗海峡界线更符合《俄勒冈条约》的原意。圣胡安群岛归美国，英军到十一月二十五日才撤离。"),
}


def event(key, day, location, days, title, description, source):
    start = date.fromisoformat(day)
    return dict(id=PREFIX+key, date=day, title=title, description=description,
                coordinates=location, source=source, until=(start+timedelta(days=days)).isoformat())


def legacy():
    features = {f["id"]: f for f in json.loads(ATLAS.read_bytes())["features"]}
    for key, day, location, days, title, description, source in TERRITORY:
        if key == "paris-west":
            continue
        yield event(key, day, location, days, title, description, source)
    for key, day, title, description, source in LAND:
        row = features[key]
        if row["kind"] == "ratification":
            assert day == row["start"] and row["geometry"]["type"] == "Point"
            coords = row["geometry"]["coordinates"]
            source = row["source"]
        else:
            assert row["kind"] == "us"
            assert any(e["date"] == day and e["kind"] in ("cession", "taking") for e in row["events"]), key
            land = shape(row["geometry"])
            point = land.representative_point()
            coords = [round(point.x, 6), round(point.y, 6)]
            assert land.contains(Point(*coords)), key
        yield event("land-"+key.lower(), day, coords, 440, title, description, source)


def parcel_records():
    rows = {f["id"]:f for f in json.loads(ATLAS.read_bytes())["features"]}
    records = {k:(f,e) for k,f in rows.items() if f["kind"]=="us" for e in f["events"]
               if e["kind"] in ("cession","taking")}
    assert set(records)==set(PLACES) and len(records)==420
    details = {**EARLY, **MIDDLE, **LATE, **SPECIAL}
    assert details.keys() <= records.keys(), details.keys()-records.keys()
    assert len(details)==sum(map(len,(EARLY,MIDDLE,LATE,SPECIAL)))
    assert records.keys() <= (details.keys() | {row[0] for row in LAND})
    assert sum(1 for f in rows.values() if f["kind"]=="us" for e in f["events"]
               if e["kind"] in ("cession","taking"))==len(records)
    groups = {}
    for key, (_, entry) in records.items():
        groups.setdefault(DATES.get(key,entry["date"]), []).append(key)
    group_titles = {
        "1795-08-03":"格林维尔条约", "1817-09-29":"迈阿密急流条约",
        "1819-02-27":"切罗基土地调整", "1826-01-24":"穆斯科吉土地调整",
        "1834-10-23":"迈阿密旧保留地", "1837-01-14":"萨吉诺奥吉布瓦让地",
        "1864-05-07":"奥吉布瓦保留地", "1886-10-01":"原有疆域记录",
    }
    for day, keys in sorted(groups.items()):
        for key in sorted(keys):
            feature,entry = records[key]
            old = next((row for row in LAND if row[0]==key),None)
            location,detail,url = details.get(key, ("","",""))
            if key not in ACTORS:
                actor = NATIONS[entry["nation"]]
            else:
                actor = ACTORS[key]
            states,county,leaf = PLACES[key]
            provinces = [STATES[code] for code in states.split(",")]
            tract = shape(feature["geometry"])
            point = tract.representative_point()
            coords = [round(point.x,6),round(point.y,6)]
            assert tract.contains(Point(*coords)), key
            parts = list(tract.geoms) if tract.geom_type=="MultiPolygon" else [tract]
            area = sum(abs(GEOD.geometry_area_perimeter(orient(part))[0]) for part in parts)/1e6
            assert area>0
            area_text = f"{area:,.1f}" if area<10 else f"{area:,.0f}"
            short = actor.split("（")[0].split("、")[0]
            if "、" in actor:
                short += "等"
            action = ACTIONS.get(key)
            if key=="R597":
                headline="美国强行取得保留地外围权利"
            elif key=="R598":
                headline="美国以法令强占黑山地区"
            elif old and not action:
                headline = old[2]
            elif action:
                headline = f"{short} · {action}"
            else:
                label = location.split("（")[0]
                if len(label)>17 and label.startswith(provinces[0]):
                    label = label[len(provinces[0]):]
                headline = f"{short} · {label}" if len(label)<=18 else f"{short} · {county}县一带"
            if not detail:
                detail = old[3] if old else entry.get("note","")
            assert detail.strip(), key
            source = url or (old[4] if old else "") or entry["sources"][0]
            if source=="https://www.loc.gov/item/13023487/":
                source=entry["sources"][0]
            if leaf and not url and not old and key not in SPECIAL:
                source = f"https://babel.hathitrust.org/cgi/pt?id=uc1.31210003349790;view=1up;seq={leaf}"
            where = "、".join(provinces)
            county_type = "堂区" if provinces[0]=="路易斯安那州" else "县"
            example = f"{provinces[0]}{county}{county_type}一带"
            geo = f"图示范围涉及今{where}，包括{example}。" if len(provinces)>1 else f"图示范围在今{example}。"
            if len(provinces)==1 and area>3000:
                geo = f"图示范围在今{where}，包括{county}{county_type}一带。"
            clauses = [f"{key} · {location or provinces[0]}。涉及{actor}。", detail.rstrip("。")+"。", geo,
                       f"按地图边界估算约{area_text}平方公里。"]
            earlier = sorted(e["date"] for e in feature["events"] if e["date"]<day and e["kind"]=="reserve")
            if earlier:
                clauses.append(f"同一地块在{earlier[-1]}已有保留地记录。")
            if len(keys)>1:
                clauses.append(f"同日另列{len(keys)-1}块，各有独立编号。")
            if key in DATES:
                clauses.append(f"区域场原索引日期为{entry['date']}，本事件按条约原文校正。")
            elif entry.get("variant"):
                clauses.append(f"研究表另记{entry['variant']}，与原表索引有出入。")
            elif entry.get("differentSchedule"):
                clauses.append("研究表与原表日期不一致，暂按研究表定位。")
            description = "".join(clauses)
            old_item = event("land-"+key.lower(), day, coords, 440 if old else 210,
                             f"{key} {headline}", description, source)
            if len(keys)>=4:
                old_item["groupTitle"]=group_titles.get(day, "同日土地记录")+" · {count}块"
            yield key, old_item


# DATA-044. The city field owns the starts and the town anchors. Do not
# generate an extra move on a change of government in the same building.
SEAT_COPY = {
    "1775-05-10": ("philadelphia-1775", "第二届大陆会议在费城开幕",
        "列克星敦与康科德交火后，各殖民地代表在宾夕法尼亚州议会大厦集会，商议如何共同应对战事。此时北美殖民地尚未宣布独立，费城成为大陆会议的驻地。"),
    "1776-12-20": ("baltimore", "大陆会议迁往巴尔的摩",
        "英军逼近费城，大陆会议决定南撤，以免代表落入英军之手。十二月二十日，代表们在马里兰的巴尔的摩重新集会，借用亨利·菲特的三层砖房议事。"),
    "1777-03-04": ("philadelphia-1777", "大陆会议从巴尔的摩返回费城",
        "在巴尔的摩度过两个多月后，大陆会议把会址迁回费城的宾夕法尼亚州议会大厦。原定三月四日复会，各地代表陆续抵达，直到三月十二日才凑齐法定人数。"),
    "1777-09-27": ("lancaster", "大陆会议在兰开斯特开会一天",
        "英军逼近费城时，代表们绕道撤往兰开斯特。九月二十七日，大陆会议在县法院开会，当天只讨论了军务。散会前，代表们决定渡过萨斯奎哈纳河，改到约克集会。"),
    "1777-09-30": ("york", "大陆会议迁往约克",
        "代表们渡过萨斯奎哈纳河，在约克县法院恢复议事。河流将新会址与英军隔开。约一个半月后，大陆会议在这里通过《邦联条例》，交由各州审议批准。"),
    "1778-07-02": ("philadelphia-1778", "英军撤离后大陆会议重返费城",
        "英军结束对费城近十个月的占领，大陆会议也离开约克，于七月二日回到原来的州议会大厦。一个多月后，法国首位驻美外交代表在这里向大陆会议递交国书。"),
    "1783-06-30": ("princeton", "邦联国会迁往普林斯顿",
        "宾夕法尼亚士兵为追讨欠饷，来到费城州议会大厦外抗议。国会认为州政府未能保护代表，决定离开费城。六月三十日，代表们在普林斯顿的拿骚厅重新集会。"),
    "1783-11-26": ("annapolis", "邦联国会迁往安纳波利斯",
        "邦联国会选定马里兰州议会大厦为新会址，原定十一月二十六日开会，直到十二月十三日才有足够代表议事。随后，华盛顿在这里向国会辞去大陆军总司令职务。"),
    "1784-11-01": ("trenton", "邦联国会迁往特伦顿",
        "离开安纳波利斯后，邦联国会在新泽西州的特伦顿召开新一届会议。代表们借用市中心的法国纹章酒馆议事。这次会期不到两个月，十二月二十四日便告结束。"),
    "1785-01-11": ("new-york", "邦联国会迁至纽约",
        "告别特伦顿的临时会址后，邦联国会在纽约市政厅开始新会期。此后数年国会一直留在纽约。新宪法施行后，第一届联邦国会也在这座改称联邦厅的建筑里开会。"),
    "1790-12-06": ("philadelphia-1790", "联邦首都从纽约迁回费城",
        "国会选定波托马克河沿岸作为永久首都所在地，新都建设期间由费城临时承担首都职能。十二月六日，联邦国会在由县法院改建的国会厅开会，开启在费城的十年。"),
    "1800-11-17": ("washington", "联邦国会迁入华盛顿",
        "费城担任临时首都的十年告一段落。十一月十七日，第六届联邦国会在波托马克河畔的新都华盛顿召开第二次会议，国会议员首次在这里的国会大厦集会。"),
}


def seat_events():
    assert set(SEAT_COPY) == {day for day, _, _ in SEATS}
    for day, until, name in SEATS:
        key, title, detail = SEAT_COPY[day]
        x, y, _ = SEAT_TOWNS[name]
        # Short-lived stays must disappear on departure, including Lancaster.
        days = min(90, (date.fromisoformat(until) - date.fromisoformat(day)).days)
        source = SEAT_SOURCES[1 if day >= "1790-12-06" else 0]
        yield event("seat-"+key, day, [x, y], days, title, detail, source)


def historical_events(parcels):
    yield from seat_events()
    for item in legacy():
        if item["id"].startswith(PREFIX+"land-"):
            key = item["id"].removeprefix(PREFIX+"land-")
            if key not in APPROVAL_IDS:
                continue
            item["id"] = APPROVAL_IDS[key]
        yield item
    for key, event_id in FEATURED.items():
        item = dict(parcels[key], id=event_id)
        item.pop("groupTitle", None)
        if key == "R1":
            item["source"] = "https://avalon.law.yale.edu/18th_century/six1784.asp"
        yield item


def validate(field, required, parcels):
    assert field["schemaVersion"] == 1
    events = field["events"]
    assert len(events) == len({e["id"] for e in events})
    assert len(required) == len({e["id"] for e in required}) == len(TERRITORY)-1+len(APPROVAL_IDS)+len(FEATURED)+len(SEATS)
    for e in required:
        assert e in events, e["id"]
        assert e["title"].strip() and e["description"].strip()
        assert urlparse(e["source"]).scheme == "https" and urlparse(e["source"]).netloc
        assert "1775-04-19" <= e["date"] <= "1900-12-31" and e["date"] < e["until"]
        x, y = e["coordinates"]
        assert -169 <= x <= -25 and 5 <= y <= 75
    seats = [e for e in events if e["id"].startswith(PREFIX+"seat-")]
    assert seats == list(seat_events())
    assert len(seats) == 12 and len({tuple(e["coordinates"]) for e in seats}) == 9
    assert next(e["until"] for e in seats if e["date"] == "1777-09-27") == "1777-09-28"
    featured = {e["id"]: e for e in required}
    assert featured["westward-treaty-greenville"]["date"] == "1795-08-03"
    assert "战争" in featured["westward-treaty-greenville"]["description"]
    assert len(parcels) == 420 and set(parcels) == set(PLACES)
    assert len({item["description"] for item in parcels.values()}) == 420
    for key, item in parcels.items():
        assert item["id"] == PREFIX+"land-"+key.lower()
        assert item["title"].startswith(key+" ") and "平方公里" in item["description"]
        assert item["source"].startswith("https://")
    assert sum(e["date"] == "1795-08-03" for e in parcels.values()) == 17
    assert not any(e["id"].startswith(PREFIX+"land-") for e in events)
    assert not any("groupTitle" in e or "平方公里" in e["description"] for e in required)
    assert sum(e["date"] == "1795-08-03" for e in required) == 1
    assert sum(e["date"] == "1896-06-10" for e in required) == 2


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write((json.dumps(value, ensure_ascii=False, indent=2)+"\n").encode())
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main(check):
    original = FIELD.read_bytes() if FIELD.exists() else None
    field = json.loads(original) if original else dict(schemaVersion=1, events=[])
    parcels = dict(parcel_records())
    required = list(historical_events(parcels))
    previous = {}
    for item in required:
        if item["id"] in EVENT_COPY:
            item["title"], item["description"] = EVENT_COPY[item["id"]]
        if item["id"] in FRONTIER_COPY:
            previous[item["id"]] = item.copy()
            item["title"], item["description"] = FRONTIER_COPY[item["id"]]
    catalogue = {"schemaVersion": 1, "events": [
        {k: v for k, v in row.items() if k != "groupTitle"} for row in parcels.values()
    ]}
    from historical_us_claims import build
    claims = build()
    target = DATA / "区域场/westward-frontiers.json"
    if check:
        assert json.loads(target.read_bytes()) == claims, "Stale frontier claims"
        validate(field, required, parcels)
        assert json.loads(PARCEL_FIELD.read_bytes()) == catalogue, "Stale parcel catalogue"
    else:
        # Migrate only matching DATA-033/034 records. Leave unrelated edits intact.
        old = {e["id"]: e for e in legacy()}
        old.update({row["id"]: row for row in parcels.values()})
        paris = event(*next(row for row in TERRITORY if row[0] == "paris-west"))
        old[paris["id"]] = paris
        by_id = {}
        for item in field["events"]:
            if old.get(item["id"]) == item or previous.get(item["id"]) == item:
                continue
            by_id[item["id"]] = item
        for item in required:
            if item["id"] in by_id and by_id[item["id"]] != item:
                raise ValueError("Existing event differs, review before merging: " + item["id"])
            by_id[item["id"]] = item
        field["events"] = sorted(by_id.values(), key=lambda e: e["date"])
        validate(field, required, parcels)
        if original is not None and FIELD.read_bytes() != original:
            raise RuntimeError("Event field changed during build")
        write_json(target, claims)
        write_json(PARCEL_FIELD, catalogue)
        write_json(FIELD, field)
    print(f"DATA-038 {len(required)} historical events, {len(field['events'])} total, {len(parcels)} searchable parcels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
