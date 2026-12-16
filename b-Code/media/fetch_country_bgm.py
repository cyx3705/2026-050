#!/usr/bin/env python3
"""Fetch, normalize, and index public-domain country BGM into b-Data/BGM/国家音乐/.

Sources (in priority order):
1. Wikimedia Commons audio files (National Anthems / U.S. Navy & Marine Band / Musopen / historical marches / folk).
2. Internet Archive (`archive.org`) public-domain audio items (fallback for marches, classical & folk).
3. `nationalanthems.info/{iso2}.mp3` (fallback for anthems under CC BY 3.0).

All tracks are transcoded to 44.1 kHz stereo 192 kbps MP3 with EBU R128 loudness
normalization (`loudnorm=I=-16:TP=-1.5:LRA=11`) and validated via `ffprobe` and
`volumedetect`. Output files are flatly organized under `b-Data/BGM/国家音乐/<国家>-<曲目>.mp3`
and indexed in `b-Data/BGM/国家音乐/index.json`.
"""
from __future__ import annotations

from project_paths import PROJECT_ROOT
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = PROJECT_ROOT
DATA_DIR = Path(os.getenv('NOMOS_DATA_DIR') or REPO_ROOT / 'b-Data')
OUTPUT_DIR = Path(os.getenv('NOMOS_BGM_DIR') or DATA_DIR / 'BGM') / '国家音乐'
TMP_DIR = OUTPUT_DIR / '.tmp'
INDEX_PATH = OUTPUT_DIR / 'index.json'

USER_AGENT = 'NomosBGMCataloger/1.0 (https://commons.wikimedia.org; public-domain-bgm-fetcher)'

ALLOWED_AUDIO_MIMES = {
    'audio/mpeg',
    'audio/mp3',
    'audio/ogg',
    'application/ogg',
    'audio/wav',
    'audio/x-wav',
    'audio/wave',
    'audio/flac',
    'audio/x-flac',
    'audio/opus',
    'audio/mp4',
    'audio/x-m4a',
    'audio/aac',
    'audio/webm',
}

REJECT_EXTENSIONS = ('.mid', '.midi', '.kar', '.pdf', '.svg', '.png', '.jpg', '.jpeg', '.ogv', '.txt')

WIKTIONARY_PREFIX_RE = re.compile(
    r'^(?:File:)?(?:De|En|Fr|Ru|Es|Pl|It|Nl|Sv|Zh|Ja|Ko|Ar|Cs|Hu|Sk|Pt|Ro|Bg|El|Sr|Hr|Uk|Be|Fi|No|Da|He|Fa|Hi|Tr|Vi|Th|Id|Ms|LL-Q\d+)-'
)

SPOKEN_REJECT_WORDS = (
    'pronunciation',
    'spoken',
    'speech',
    'interview',
    'lecture',
    'reading',
    'librivox',
    'audiobook',
    'podcast',
    'commentary',
    'anthem lyrics',
)

BAND_ORCHESTRA_BONUS_WORDS = (
    'navy band',
    'marine band',
    'army band',
    'air force band',
    'usmc band',
    'united states navy',
    'orchestra',
    'symphony',
    'philharmonic',
    'musopen',
    'brass band',
    'military band',
    'concerto',
    'philharmonia',
)

NULL_SINK = 'NUL' if os.name == 'nt' else '/dev/null'


def t(
    category: str,
    file_stem: str,
    title_zh: str,
    queries: list[str],
    must_any: list[str],
    reject_any: list[str] | None = None,
    archive_queries: list[str] | None = None,
) -> dict[str, Any]:
    return {
        'category': category,
        'file_stem': file_stem,
        'title_zh': title_zh,
        'queries': queries,
        'must_any': [m.lower() for m in must_any],
        'reject_any': [r.lower() for r in (reject_any or [])],
        'archive_queries': archive_queries or [],
    }


def c(iso3: str, iso2: str, zh: str, en: str, region: str, tracks: list[dict[str, Any]]) -> dict[str, Any]:
    return {'iso3': iso3, 'iso2': iso2, 'zh': zh, 'en': en, 'region': region, 'tracks': tracks}


COUNTRY_CATALOG: list[dict[str, Any]] = [
    # --- Europe (27) ---
    c('AUT', 'at', '奥地利', 'Austria', 'Europe', [
        t('anthem', '奥地利-国歌-群山之国大河之乡', '群山之国，大河之乡',
          ['Land der Berge Land am Strome', 'Austrian national anthem band'],
          ['land der berge', 'austria', 'austrian national anthem'],
          reject_any=['gott erhalte', 'kaiserhymne']),
        t('march', '奥地利-拉德茨基进行曲', '拉德茨基进行曲',
          ['Radetzky March Band', 'Radetzky-Marsch'],
          ['radetzky']),
        t('classical', '奥地利-蓝色多瑙河', '蓝色多瑙河',
          ['Blue Danube waltz Strauss', 'An der schoenen blauen Donau', 'Blue Danube Musopen'],
          ['blue danube', 'blauen donau', 'danubio']),
    ]),
    c('CZE', 'cz', '捷克', 'Czechia', 'Europe', [
        t('anthem', '捷克-国歌-何处是我家', '何处是我家',
          ['Kde domov muj anthem', 'Czech national anthem band'],
          ['kde domov', 'czech'],
          reject_any=['slovak', 'czechoslovak']),
        t('classical', '捷克-伏尔塔瓦河', '伏尔塔瓦河（我的祖国）',
          ['Smetana Vltava Moldau', 'Ma vlast Vltava'],
          ['vltava', 'moldau']),
        t('folk', '捷克-斯拉夫舞曲', '斯拉夫舞曲',
          ['Dvorak Slavonic Dances Op. 46', 'Slavonic Dance Dvorak'],
          ['slavonic dance', 'slovanske tance']),
    ]),
    c('HUN', 'hu', '匈牙利', 'Hungary', 'Europe', [
        t('anthem', '匈牙利-国歌-赞美诗', '赞美诗（上帝保佑匈牙利）',
          ['Himnusz Hungary national anthem', 'Hungarian national anthem band'],
          ['himnusz', 'hungary', 'hungarian national anthem']),
        t('march', '匈牙利-拉科齐进行曲', '拉科齐进行曲',
          ['Rakoczy March', 'Rakoczi March Berlioz'],
          ['rakoczi', 'rakoczy']),
        t('classical', '匈牙利-匈牙利舞曲第五号', '匈牙利舞曲第五号',
          ['Johannes Brahms Ungarischer Tanz 5', 'Hungarian Dances No. 5'],
          ['tanz 5', 'no. 5', 'no.5', 'dance 5']),
    ]),
    c('SVK', 'sk', '斯洛伐克', 'Slovakia', 'Europe', [
        t('anthem', '斯洛伐克-国歌-塔特拉山上电光闪闪', '塔特拉山上电光闪闪',
          ['Nad Tatrou sa blyska', 'Slovak national anthem'],
          ['nad tatrou', 'slovak', 'slovakia'],
          reject_any=['kde domov', 'czechoslovak']),
        t('folk', '斯洛伐克-赫伊斯拉夫人', '赫伊，斯拉夫人',
          ['Hej Slovaci', 'Hej, Slovaci anthem'],
          ['hej, slovaci', 'hej slovaci', 'slovaci']),
    ]),
    c('DEU', 'de', '德国', 'Germany', 'Europe', [
        t('anthem', '德国-国歌-德意志之歌', '德意志之歌',
          ['German national anthem Navy Band', 'Deutschlandlied anthem'],
          ['german national anthem', 'deutschlandlied', 'germany']),
        t('march', '德国-普鲁士的荣耀', '普鲁士的荣耀',
          ['Preussens Gloria', "Preußen's Gloria", 'Preussens Gloria march'],
          ['preussens gloria', 'preußens gloria', 'prussia']),
        t('march', '德国-约克军团进行曲', '约克军团进行曲',
          ['Yorckscher Marsch', 'Beethoven Yorckscher'],
          ['yorck']),
    ]),
    c('FRA', 'fr', '法国', 'France', 'Europe', [
        t('anthem', '法国-国歌-马赛曲', '马赛曲',
          ['La Marseillaise Navy Band', 'La Marseillaise instrumental'],
          ['marseillaise']),
        t('march', '法国-桑布尔与默兹进行曲', '桑布尔与默兹进行曲',
          ['Regiment de Sambre et Meuse', 'Sambre et Meuse'],
          ['sambre']),
        t('march', '法国-出征歌', '出征歌',
          ['Le Chant du Depart', 'Chant du depart'],
          ['chant du depart', 'chant du départ']),
    ]),
    c('GBR', 'gb', '英国', 'United Kingdom', 'Europe', [
        t('anthem', '英国-国歌-天佑国王', '天佑吾王',
          ['God Save the King anthem band', 'God Save the Queen Navy Band'],
          ['god save the']),
        t('march', '英国-不列颠掷弹兵', '不列颠掷弹兵进行曲',
          ['The British Grenadiers band', 'British Grenadiers'],
          ['british grenadiers', 'grenadiers']),
        t('march', '英国-威风堂堂进行曲', '威风堂堂进行曲第一号',
          ['Pomp and Circumstance March Elgar', 'Pomp and Circumstance No. 1'],
          ['pomp and circumstance']),
    ]),
    c('ITA', 'it', '意大利', 'Italy', 'Europe', [
        t('anthem', '意大利-国歌-马梅利之歌', '马梅利之歌',
          ['Il Canto degli Italiani Navy Band', 'Italian national anthem band'],
          ['italiani', 'italian national anthem', 'italy', 'mameli']),
        t('march', '意大利-凯旋进行曲', '凯旋进行曲（阿伊达）',
          ['Aida Triumphal March Verdi', 'Gloria all Egitto Verdi'],
          ['triumphal march', 'aida']),
        t('folk', '意大利-登山缆车', '登山缆车',
          ['Funiculi Funicula', 'Funiculì, funiculà'],
          ['funiculi', 'funiculì']),
    ]),
    c('ESP', 'es', '西班牙', 'Spain', 'Europe', [
        t('anthem', '西班牙-国歌-皇家进行曲', '皇家进行曲',
          ['Marcha Real Spain anthem', 'Spanish national anthem Navy Band'],
          ['marcha real', 'spanish national anthem', 'spain']),
        t('classical', '西班牙-卡门序曲', '卡门序曲（斗牛士之歌）',
          ['Carmen Overture Bizet', 'Bizet Toreador Carmen Musopen'],
          ['carmen', 'toreador']),
        t('classical', '西班牙-阿尔罕布拉宫的回忆', '阿尔罕布拉宫的回忆',
          ['Recuerdos de la Alhambra Tarrega', 'Recuerdos Alhambra guitar'],
          ['alhambra']),
    ]),
    c('PRT', 'pt', '葡萄牙', 'Portugal', 'Europe', [
        t('anthem', '葡萄牙-国歌-葡萄牙人之歌', '葡萄牙人之歌',
          ['A Portuguesa Navy Band', 'Portuguese national anthem'],
          ['portuguesa', 'portuguese national anthem', 'portugal']),
        t('march', '葡萄牙-宪章颂', '宪章颂（历史国歌）',
          ['Hymno da Carta', 'Hino da Carta Portugal'],
          ['carta', 'portugal']),
    ]),
    c('POL', 'pl', '波兰', 'Poland', 'Europe', [
        t('anthem', '波兰-国歌-波兰没有灭亡', '波兰没有灭亡',
          ['Mazurek Dabrowskiego Navy Band', 'Polish national anthem'],
          ['dabrowskiego', 'dąbrowskiego', 'polish national anthem', 'poland']),
        t('classical', '波兰-军队波兰舞曲', 'A大调军队波兰舞曲',
          ['Chopin Polonaise Military Op. 40', 'Polonaise in A major Op. 40 No. 1'],
          ['polonaise', '40']),
        t('march', '波兰-第一旅进行曲', '第一旅进行曲',
          ['My Pierwsza Brygada', 'Pierwsza Brygada'],
          ['brygada']),
    ]),
    c('RUS', 'ru', '俄罗斯', 'Russia', 'Europe', [
        t('anthem', '俄罗斯-国歌-俄罗斯联邦国歌', '俄罗斯联邦国歌',
          ['National anthem of Russia Navy Band', 'Gimn Rossiyskoy Federatsii'],
          ['russia', 'russian'],
          reject_any=['soviet', 'cccp', 'belarus', 'ukraine', 'anthem of the soviet']),
        t('march', '俄罗斯-斯拉夫女人的告别', '斯拉夫女人的告别',
          ['Farewell of Slavianka', 'Proshchanie Slavyanki'],
          ['slavianka', 'slavyanki', 'slavjanka']),
        t('folk', '俄罗斯-卡林卡', '卡林卡（雪球花）',
          ['Kalinka Russian folk song', 'Kalinka Red Army Choir'],
          ['kalinka']),
    ]),
    c('UKR', 'ua', '乌克兰', 'Ukraine', 'Europe', [
        t('anthem', '乌克兰-国歌-乌克兰仍在人间', '乌克兰仍在人间',
          ['Shche ne vmerla Ukrainy', 'Ukrainian national anthem Navy Band'],
          ['ukrain', 'shche ne vmerla']),
        t('march', '乌克兰-扎波罗热进行曲', '扎波罗热哥萨克进行曲',
          ['Zaporizhian March', 'Zaporozhian March', 'Kozak March Ukraine'],
          ['zaporizh', 'zaporozh', 'kozak', 'ukrain']),
        t('folk', '乌克兰-草地上的红荚蒾', '草地上的红荚蒾',
          ['Oi u luzi chervona kalyna', 'Chervona Kalyna'],
          ['kalyna']),
    ]),
    c('BLR', 'by', '白俄罗斯', 'Belarus', 'Europe', [
        t('anthem', '白俄罗斯-国歌-我们白俄罗斯人', '我们白俄罗斯人',
          ['My, belarusy', 'Belarus national anthem Navy Band'],
          ['belarus']),
        t('classical', '白俄罗斯-告别祖国波兰舞曲', '告别祖国波兰舞曲',
          ['Polonezz', 'Oginski Polonaise'],
          ['polonez', 'oginski', 'ogiński'],
          archive_queries=['Oginski Polonaise']),
    ]),
    c('NLD', 'nl', '荷兰', 'Netherlands', 'Europe', [
        t('anthem', '荷兰-国歌-威廉颂', '威廉颂',
          ['Wilhelmus van Nassouwe Navy Band', 'Dutch national anthem'],
          ['wilhelmus', 'dutch national anthem', 'netherlands']),
        t('folk', '荷兰-看啊多么坚强', '看啊，多么坚强（海盗赞美诗）',
          ['Merck toch hoe sterck', 'Valerius Nederlandtsche Gedenck-clanck'],
          ['merck', 'valerius']),
    ]),
    c('BEL', 'be', '比利时', 'Belgium', 'Europe', [
        t('anthem', '比利时-国歌-布拉班特之歌', '布拉班特之歌',
          ['La Brabanconne Navy Band', 'Belgian national anthem'],
          ['brabanconne', 'brabançonne', 'belgium', 'belgian national anthem']),
        t('march', '比利时-弗兰德斯雄狮', '弗兰德斯雄狮',
          ['Volkslied De Vlaamse Leeuw', 'Vlaamse Leeuw'],
          ['vlaamse leeuw']),
    ]),
    c('CHE', 'ch', '瑞士', 'Switzerland', 'Europe', [
        t('anthem', '瑞士-国歌-瑞士诗篇', '瑞士诗篇',
          ['Swiss Psalm anthem', 'Schweizerpsalm', 'Switzerland national anthem'],
          ['swiss', 'schweizerpsalm', 'switzerland']),
        t('classical', '瑞士-威廉退尔序曲', '威廉退尔序曲',
          ['William Tell Overture Rossini', 'William Tell Overture band'],
          ['william tell', 'guillaume tell']),
    ]),
    c('SWE', 'se', '瑞典', 'Sweden', 'Europe', [
        t('anthem', '瑞典-国歌-你古老你自由', '你古老，你自由',
          ['Du gamla Du fria Navy Band', 'Swedish national anthem'],
          ['du gamla', 'sweden', 'swedish national anthem']),
        t('march', '瑞典-国王之歌', '国王之歌',
          ['Kungssangen', 'Kungssången Sweden'],
          ['kungssangen', 'kungssången']),
        t('march', '瑞典-卡尔十二世进行曲', '卡尔十二世进行曲（传统军乐）',
          ['Karl XII-s brudmarsch', 'Karl XII march SVA'],
          ['karl xii', 'brudmarsch'],
          reject_any=['parading', 'll-q']),
    ]),
    c('NOR', 'no', '挪威', 'Norway', 'Europe', [
        t('anthem', '挪威-国歌-是的我们热爱这片土地', '是的，我们热爱这片土地',
          ['Ja, vi elsker dette landet Navy Band', 'Norwegian national anthem'],
          ['ja, vi elsker', 'ja vi elsker', 'norway', 'norwegian national anthem']),
        t('classical', '挪威-山魔王的宫殿', '山魔王的宫殿',
          ['In the Hall of the Mountain King Grieg', 'Peer Gynt Mountain King'],
          ['mountain king', 'bergkongens']),
        t('march', '挪威-瓦尔德雷斯进行曲', '瓦尔德雷斯进行曲',
          ['Valdres March', 'Valdresmarsj', 'Hanssen Valdres'],
          ['valdres']),
    ]),
    c('FIN', 'fi', '芬兰', 'Finland', 'Europe', [
        t('anthem', '芬兰-国歌-我们的国家', '我们的国家',
          ['United States Navy Band Maamme', 'Maamme Finland anthem'],
          ['maamme', 'finland', 'finnish national anthem'],
          reject_any=['estonia', 'mu isamaa', 'blinken', 'austin']),
        t('classical', '芬兰-芬兰颂', '芬兰颂（西贝柳斯）',
          ['Sibelius Finlandia', 'Finlandia Ormandy'],
          ['finlandia'],
          reject_any=['mikes', 'tempo campione', 'stazione'],
          archive_queries=['Sibelius Finlandia Philadelphia Orchestra']),
        t('folk', '芬兰-萨基亚尔维波尔卡', '萨基亚尔维波尔卡',
          ['Sakkijarven polkka', 'Säkkijärven polkka'],
          ['polkka', 'sakkijarven', 'säkkijärven']),
    ]),
    c('DNK', 'dk', '丹麦', 'Denmark', 'Europe', [
        t('anthem', '丹麦-国歌-有一处好地方', '有一处好地方',
          ['Der er et yndigt land', 'Danish national anthem Navy Band'],
          ['yndigt', 'denmark', 'danish national anthem']),
        t('march', '丹麦-克里斯蒂安国王', '克里斯蒂安国王站在高耸的桅杆旁',
          ['Kong Christian stod ved hojen mast', 'Kong Christian stod ved højen mast'],
          ['kong christian', 'christian']),
    ]),
    c('GRC', 'gr', '希腊', 'Greece', 'Europe', [
        t('anthem', '希腊-国歌-自由颂', '自由颂',
          ['Hymn to Liberty Greece', 'Greek national anthem Navy Band'],
          ['liberty', 'greece', 'greek national anthem', 'eleftheria']),
        t('folk', '希腊-卡拉马塔舞曲', '卡拉马塔舞曲（希腊传统舞曲）',
          ['Calamatiano 1924', 'Kalamatianos Greek', 'Greek folk Perpiniades'],
          ['calamatiano', 'kalamatianos', 'ellinopoula', 'fevgo']),
    ]),
    c('SRB', 'rs', '塞尔维亚', 'Serbia', 'Europe', [
        t('anthem', '塞尔维亚-国歌-正义的上帝', '正义的上帝',
          ['Boze pravde Serbia anthem', 'Serbian national anthem Navy Band'],
          ['boze pravde', 'bože pravde', 'serbia', 'serbian national anthem']),
        t('folk', '塞尔维亚-远方', '远方（一战名曲）',
          ['Tamo daleko', 'Tamo Daleko Serbia'],
          ['tamo daleko']),
    ]),
    c('HRV', 'hr', '克罗地亚', 'Croatia', 'Europe', [
        t('anthem', '克罗地亚-国歌-我们美丽的祖国', '我们美丽的祖国',
          ['Lijepa nasa domovino', 'Croatian national anthem Navy Band'],
          ['lijepa nasa', 'lijepa naša', 'croatia', 'croatian national anthem']),
        t('march', '克罗地亚-耶拉契奇进行曲', '耶拉契奇进行曲（Ban Jelačić）',
          ['Marsirala, marsirala Jelacica vojska', 'Jelacica vojska'],
          ['jelacica', 'vojska']),
    ]),
    c('ROU', 'ro', '罗马尼亚', 'Romania', 'Europe', [
        t('anthem', '罗马尼亚-国歌-醒来吧罗马尼亚人', '醒来吧，罗马尼亚人',
          ['Desteapta-te, romane', 'Romanian national anthem Navy Band'],
          ['desteapta', 'deșteaptă', 'romania', 'romanian national anthem']),
        t('classical', '罗马尼亚-罗马尼亚狂想曲', '罗马尼亚狂想曲',
          ['Enescu Romanian Rhapsody', 'Romanian Rhapsody No. 1'],
          ['romanian rhapsody', 'enescu']),
    ]),
    c('BGR', 'bg', '保加利亚', 'Bulgaria', 'Europe', [
        t('anthem', '保加利亚-国歌-亲爱的父母邦', '亲爱的父母邦',
          ['Mila Rodino anthem', 'Bulgarian national anthem Navy Band'],
          ['mila rodino', 'bulgaria', 'bulgarian national anthem']),
        t('march', '保加利亚-喧腾的马里查河', '喧腾的马里查河',
          ['Shumi Maritsa', 'Maritsa Bulgaria anthem'],
          ['maritsa', 'shumi']),
    ]),
    c('IRL', 'ie', '爱尔兰', 'Ireland', 'Europe', [
        t('anthem', '爱尔兰-国歌-战士之歌', '战士之歌',
          ['Amhran na bhFiann', 'Irish national anthem Navy Band'],
          ['bhfiann', 'ireland', 'irish national anthem']),
        t('march', '爱尔兰-加里欧文进行曲', '加里欧文进行曲',
          ['Garryowen march', 'Garryowen band'],
          ['garryowen']),
        t('folk', '爱尔兰-丹尼男孩', '丹尼男孩（伦敦德里小调）',
          ['Londonderry Air Danny Boy', 'Danny Boy instrumental'],
          ['danny boy', 'londonderry air']),
    ]),

    # --- Asia & Middle East (13) ---
    c('CHN', 'cn', '中国', 'China', 'Asia', [
        t('anthem', '中国-国歌-义勇军进行曲', '义勇军进行曲',
          ['March of the Volunteers China anthem', 'Chinese national anthem Navy Band'],
          ['volunteers', 'china', 'chinese national anthem', 'yiyongjun']),
        t('folk', '中国-茉莉花', '茉莉花',
          ['茉莉花-KS演示', '茉莉花-FM演示', 'Mo Li Hua'],
          ['茉莉花', 'mo li hua', 'jasmine'],
          reject_any=['baby einstein', 'world music']),
        t('folk', '中国-二泉映月', '二泉映月（二胡传统名曲）',
          ['二泉映月', '江河水', '雨打芭蕉'],
          ['二泉映月', '江河水', '雨打芭蕉']),
    ]),
    c('JPN', 'jp', '日本', 'Japan', 'Asia', [
        t('anthem', '日本-国歌-君之代', '君之代',
          ['Kimigayo Navy Band', 'Japanese national anthem'],
          ['kimigayo', 'japan', 'japanese national anthem']),
        t('folk', '日本-樱花古谣', '樱花古谣（筝曲）',
          ['Sakura Sakura koto', 'Sakura Japanese traditional'],
          ['sakura']),
        t('march', '日本-军舰进行曲', '军舰进行曲',
          ['Gunkan Koshinkyoku', 'Warship March Japan'],
          ['gunkan', 'warship march']),
    ]),
    c('KOR', 'kr', '韩国', 'South Korea', 'Asia', [
        t('anthem', '韩国-国歌-爱国歌', '爱国歌',
          ['National anthem of South Korea Navy Band', 'Aegukga South Korea'],
          ['south korea', 'aegukga', 'korean national anthem'],
          reject_any=['north korea', 'democratic people']),
        t('folk', '韩国-阿里郎', '阿里郎',
          ['Arirang Korean folk', 'Arirang instrumental'],
          ['arirang']),
    ]),
    c('PRK', 'kp', '朝鲜', 'North Korea', 'Asia', [
        t('anthem', '朝鲜-国歌-爱国歌', '爱国歌',
          ['Aegukka North Korea anthem', 'National anthem of North Korea'],
          ['north korea', 'aegukka'],
          reject_any=['south korea', 'republic of korea']),
        t('folk', '朝鲜-道拉吉民谣', '道拉吉（桔梗谣）',
          ['Doraji folk Korea', 'Toraji Korean folk'],
          ['doraji', 'toraji', 'bellflower'],
          archive_queries=['Doraji Korean folk']),
    ]),
    c('IND', 'in', '印度', 'India', 'Asia', [
        t('anthem', '印度-国歌-人民的意志', '人民的意志',
          ['Jana Gana Mana Navy Band', 'Indian national anthem'],
          ['jana gana mana', 'india', 'indian national anthem']),
        t('folk', '印度-西塔琴古典拉格', '西塔琴古典拉格（Raga Yaman）',
          ['RagaYaman', 'Raga Bhairava', 'Raga Adana sitar'],
          ['raga', 'sitar']),
        t('march', '印度-向母亲致敬', '向母亲致敬（Vande Mataram）',
          ['Vande Mataram instrumental', 'Vande Mataram India'],
          ['vande mataram', 'bande mataram']),
    ]),
    c('PAK', 'pk', '巴基斯坦', 'Pakistan', 'Asia', [
        t('anthem', '巴基斯坦-国歌-保佑神圣的土地', '保佑神圣的土地',
          ['Qaumi Taranah Pakistan', 'Pakistan national anthem Navy Band'],
          ['pakistan', 'qaumi taranah']),
        t('folk', '巴基斯坦-古典拉格莫尔孔斯', '古典拉格莫尔孔斯（南亚器乐）',
          ['Raga Malkounsa', 'Raga Sinhendra', 'Raga Tilanga'],
          ['raga', 'malkounsa', 'sinhendra', 'tilanga']),
    ]),
    c('VNM', 'vn', '越南', 'Vietnam', 'Asia', [
        t('anthem', '越南-国歌-进军歌', '进军歌',
          ['Tien Quan Ca Vietnam anthem', 'Vietnamese national anthem'],
          ['tien quan ca', 'tiến quân ca', 'vietnam']),
        t('folk', '越南-古典戏剧民乐', '越南古典戏曲器乐（Xử án Bàng Quí Phi 1928）',
          ['Xử án Bàng Quí Phi', 'Xu an Bang Qui Phi 1928'],
          ['bàng quí phi', 'bang qui phi']),
    ]),
    c('THA', 'th', '泰国', 'Thailand', 'Asia', [
        t('anthem', '泰国-国歌-泰王国国歌', '泰王国国歌',
          ['Phleng Chat Thai', 'Thai national anthem Navy Band'],
          ['phleng chat', 'thai', 'thailand']),
        t('folk', '泰国-传统皮帕特宫廷乐', '传统皮帕特（Piphat）宫廷乐',
          ['Piphat in Wat Khung Taphao', 'Thai classical music ranat'],
          ['piphat', 'khung taphao', 'thai']),
    ]),
    c('IDN', 'id', '印度尼西亚', 'Indonesia', 'Asia', [
        t('anthem', '印度尼西亚-国歌-伟大的印度尼西亚', '伟大的印度尼西亚',
          ['Indonesia Raya anthem', 'Indonesian national anthem Navy Band'],
          ['indonesia raya', 'indonesia']),
        t('folk', '印度尼西亚-甘美兰传统音乐', '甘美兰传统音乐',
          ['Javanese gamelan music', 'Balinese gamelan'],
          ['gamelan']),
    ]),
    c('TUR', 'tr', '土耳其', 'Turkey', 'MiddleEast', [
        t('anthem', '土耳其-国歌-独立进行曲', '独立进行曲',
          ['Istiklal Marsi Navy Band', 'Turkish national anthem'],
          ['istiklal', 'istiklâl', 'turkish national anthem', 'turkey'],
          reject_any=['mozart', 'rondo alla turca', 'alla turca']),
        t('march', '土耳其-奥斯曼梅赫特尔军乐', '奥斯曼梅赫特尔军乐（祖辈与父辈）',
          ['Ceddin Deden', 'Mehter march Ottoman', 'Mecidiye Marsi'],
          ['ceddin', 'mehter', 'ottoman', 'mecidiye']),
        t('classical', '土耳其-土耳其进行曲', '土耳其进行曲（莫扎特）',
          ['Rondo Alla Turca Mozart', 'Turkish March Mozart'],
          ['turca', 'turkish march']),
    ]),
    c('ISR', 'il', '以色列', 'Israel', 'MiddleEast', [
        t('anthem', '以色列-国歌-希望', '希望（Hatikvah）',
          ['Hatikvah Navy Band', 'Israeli national anthem'],
          ['hatikvah', 'hatikva', 'israel']),
        t('folk', '以色列-哈瓦那吉拉', '哈瓦那吉拉',
          ['Hava Nagila', 'Klezmer Hava Nagila'],
          ['hava nagila']),
    ]),
    c('IRN', 'ir', '伊朗', 'Iran', 'MiddleEast', [
        t('anthem', '伊朗-国歌-伊朗国歌', '伊朗伊斯兰共和国国歌',
          ['National anthem of Iran', 'Soroud-e Melli-e Jomhouri-e Eslami-e Iran'],
          ['iran']),
        t('folk', '伊朗-波斯桑图尔传统乐', '波斯桑图尔/塔尔传统乐',
          ['Santur Persian classical', 'Tar Persian classical music', 'Persian traditional music'],
          ['santur', 'santoor', 'persian', 'iran', 'setar', 'dastgah'],
          archive_queries=['Persian classical santur traditional']),
    ]),
    c('SAU', 'sa', '沙特阿拉伯', 'Saudi Arabia', 'MiddleEast', [
        t('anthem', '沙特阿拉伯-国歌-沙特王国国歌', '沙特王国国歌',
          ['As-Salam al-Malaki', 'Saudi Arabia national anthem', 'Aash Al Maleek'],
          ['saudi', 'maleek', 'salam al-malaki']),
        t('folk', '沙特阿拉伯-阿拉伯传统乐', '阿拉伯传统乐',
          ['Arabic oud', 'Maqam traditional', 'The Bedouin Edwin Kendall'],
          ['oud', 'arab', 'taqsim', 'maqam', 'bedouin'],
          archive_queries=['Arabic oud traditional taqsim']),
    ]),

    # --- Americas, Africa & Oceania (8) ---
    c('USA', 'us', '美国', 'United States', 'Americas', [
        t('anthem', '美国-国歌-星条旗永不落', '星条旗永不落',
          ['Star-Spangled Banner Navy Band', 'Star Spangled Banner Marine Band'],
          ['star-spangled', 'star spangled']),
        t('march', '美国-星条旗进行曲', '星条旗进行曲（苏萨）',
          ['Stars and Stripes Forever Sousa', 'Stars and Stripes Forever Marine Band'],
          ['stars and stripes forever']),
        t('march', '美国-共和国战歌', '共和国战歌',
          ['Battle Hymn of the Republic Navy Band', 'Battle Hymn of the Republic Marine Band'],
          ['battle hymn']),
    ]),
    c('CAN', 'ca', '加拿大', 'Canada', 'Americas', [
        t('anthem', '加拿大-国歌-啊加拿大', '啊，加拿大',
          ['O Canada Navy Band', 'Canadian national anthem'],
          ['o canada', 'canadian national anthem']),
        t('march', '加拿大-枫叶永存', '枫叶永存',
          ['Maple Leaf Forever', 'The Maple Leaf Forever band'],
          ['maple leaf forever']),
    ]),
    c('MEX', 'mx', '墨西哥', 'Mexico', 'Americas', [
        t('anthem', '墨西哥-国歌-墨西哥国歌', '墨西哥国歌',
          ['Himno Nacional Mexicano Navy Band', 'Mexican national anthem'],
          ['mexican', 'mexico']),
        t('march', '墨西哥-萨卡特卡斯进行曲', '萨卡特卡斯进行曲',
          ['Marcha de Zacatecas', 'Zacatecas March Navy Band'],
          ['zacatecas']),
        t('folk', '墨西哥-墨西哥帽子舞', '墨西哥帽子舞（Jarabe Tapatío）',
          ['Jarabe Tapatio', 'Mexican Hat Dance'],
          ['jarabe', 'hat dance', 'tapatio', 'tapatío']),
    ]),
    c('BRA', 'br', '巴西', 'Brazil', 'Americas', [
        t('anthem', '巴西-国歌-巴西国歌', '巴西国歌',
          ['Hino Nacional Brasileiro Navy Band', 'Brazilian national anthem'],
          ['brasileiro', 'brazil', 'brazilian national anthem']),
        t('march', '巴西-巴西独立颂', '巴西独立颂',
          ['Hino da Independencia', 'Hino da Independência do Brasil'],
          ['independencia', 'independência']),
        t('folk', '巴西-巴西传统民乐', '巴西传统肖罗/桑巴民乐',
          ['Tico-Tico no Fuba', 'Choro Brazilian music', 'Pixinguinha Choro'],
          ['tico', 'choro', 'brazil', 'pixinguinha'],
          archive_queries=['Brazilian choro instrumental']),
    ]),
    c('ARG', 'ar', '阿根廷', 'Argentina', 'Americas', [
        t('anthem', '阿根廷-国歌-阿根廷国歌', '阿根廷国歌',
          ['Himno Nacional Argentino Navy Band', 'Argentine national anthem'],
          ['argentin']),
        t('march', '阿根廷-圣洛伦索进行曲', '圣洛伦索进行曲',
          ['Marcha de San Lorenzo', 'San Lorenzo March Argentina'],
          ['san lorenzo']),
        t('folk', '阿根廷-玉米穗探戈', '玉米穗探戈（El Choclo）',
          ['El Choclo tango', 'La Cumparsita tango'],
          ['choclo', 'cumparsita', 'tango']),
    ]),
    c('EGY', 'eg', '埃及', 'Egypt', 'Africa', [
        t('anthem', '埃及-国歌-祖国啊我的祖国', '祖国啊，我的祖国',
          ['Bilady Bilady Bilady', 'Egyptian national anthem Navy Band'],
          ['bilady', 'egypt']),
        t('folk', '埃及-埃及乌德琴传统乐', '埃及卡农琴/乌德琴传统乐',
          ['Egyptian traditional music', 'Qanun Arabic music', 'Egyptian folk oud'],
          ['egypt', 'qanun', 'oud', 'maqam', 'ney'],
          archive_queries=['Egyptian traditional music instrumental']),
    ]),
    c('ZAF', 'za', '南非', 'South Africa', 'Africa', [
        t('anthem', '南非-国歌-南非国歌', '南非国歌',
          ['National anthem of South Africa Navy Band', 'Nkosi Sikelel iAfrika'],
          ['south africa', 'nkosi sikelel']),
        t('folk', '南非-上帝保佑非洲', '上帝保佑非洲（历史圣歌/民谣）',
          ['Nkosi Sikelel Africa choir', 'Sarie Marais South Africa'],
          ['nkosi', 'sarie marais', 'south africa']),
    ]),
    c('AUS', 'au', '澳大利亚', 'Australia', 'Oceania', [
        t('anthem', '澳大利亚-国歌-前进美丽的澳大利亚', '前进，美丽的澳大利亚',
          ['Advance Australia Fair Navy Band', 'Australian national anthem'],
          ['advance australia fair', 'australia']),
        t('folk', '澳大利亚-丛林流浪', '丛林流浪（Waltzing Matilda）',
          ['Waltzing Matilda', 'Waltzing Matilda band'],
          ['waltzing matilda', 'matilda']),
    ]),
]


def resolve_proxy(cli_proxy: str | None) -> str | None:
    if cli_proxy:
        low = cli_proxy.strip().lower()
        if low in ('none', 'direct', 'off'):
            return None
        return cli_proxy.strip()
    if sys.platform == 'win32':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Environment') as key:
                for var in ('HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy'):
                    try:
                        val, _ = winreg.QueryValueEx(key, var)
                        if isinstance(val, str) and val.strip():
                            return val.strip()
                    except FileNotFoundError:
                        continue
        except OSError:
            pass
    for var in ('HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy'):
        val = os.environ.get(var)
        if val and val.strip():
            return val.strip()
    return None


def make_opener(proxy_url: str | None) -> urllib.request.OpenerDirector:
    if proxy_url:
        return urllib.request.build_opener(urllib.request.ProxyHandler({'http': proxy_url, 'https': proxy_url}))
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class RateLimiter:
    def __init__(self, min_interval_sec: float = 0.25) -> None:
        self._lock = threading.Lock()
        self._min_interval = min_interval_sec
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait_sec = self._min_interval - (now - self._last)
            if wait_sec > 0:
                time.sleep(wait_sec)
            self._last = time.monotonic()


def strip_html(raw: str) -> str:
    if not raw:
        return ''
    text = re.sub(r'<[^>]+>', ' ', raw)
    return re.sub(r'\s+', ' ', html.unescape(text)).strip()


def http_get_json(opener: urllib.request.OpenerDirector, url: str, limiter: RateLimiter, timeout: float = 18.0) -> Any:
    last_err: Exception | None = None
    for attempt in range(4):
        limiter.wait()
        req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
        try:
            with opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode('utf-8', 'replace'))
        except urllib.error.HTTPError as err:
            last_err = err
            if err.code in (429, 500, 502, 503, 504) and attempt < 3:
                retry_after = err.headers.get('Retry-After') if err.headers else None
                ra = float(retry_after) if retry_after and retry_after.isdigit() else 0.0
                delay = max(ra, 5.0 * (attempt + 1))
                time.sleep(min(delay, 25.0))
                continue
            raise
        except Exception as err:
            last_err = err
            if attempt < 3:
                time.sleep(1.2 * (2 ** attempt))
                continue
            raise
    if last_err:
        raise last_err
    return None


def download_to_file(opener: urllib.request.OpenerDirector, url: str, dest: Path, limiter: RateLimiter, max_bytes: int = 120_000_000) -> int:
    last_err: Exception | None = None
    for attempt in range(4):
        limiter.wait()
        req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
        try:
            with opener.open(req, timeout=45.0) as resp:
                total = 0
                with dest.open('wb') as out:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(f'File exceeded max bytes limit ({max_bytes})')
                        out.write(chunk)
                return total
        except urllib.error.HTTPError as err:
            last_err = err
            if err.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(1.8 * (2 ** attempt))
                continue
            raise
        except Exception as err:
            last_err = err
            if attempt < 3:
                time.sleep(1.2 * (2 ** attempt))
                continue
            raise
    if last_err:
        raise last_err
    return 0


def score_commons_candidate(
    page: dict[str, Any],
    track: dict[str, Any],
    query: str,
) -> dict[str, Any] | None:
    title = str(page.get('title') or '')
    if not title or WIKTIONARY_PREFIX_RE.match(title):
        return None
    ii_list = page.get('imageinfo') or []
    if not ii_list:
        return None
    ii = ii_list[0]
    url = str(ii.get('url') or '')
    mime = str(ii.get('mime') or '').lower()
    size = int(ii.get('size') or 0)
    if not url:
        return None
    lower_url = url.lower().split('?')[0]
    if lower_url.endswith(REJECT_EXTENSIONS):
        return None
    if mime not in ALLOWED_AUDIO_MIMES and not mime.startswith('audio/'):
        return None
    if size < 60_000 or size > 120_000_000:
        return None

    em = ii.get('extmetadata') or {}
    lic_short = strip_html(str((em.get('LicenseShortName') or {}).get('value') or ''))
    usage_terms = strip_html(str((em.get('UsageTerms') or {}).get('value') or ''))
    artist = strip_html(str((em.get('Artist') or {}).get('value') or ''))
    desc = strip_html(str((em.get('ImageDescription') or {}).get('value') or ''))
    lic_combined = f'{lic_short} {usage_terms}'.lower()

    if any(bad in lic_combined for bad in ('fair use', 'all rights reserved', 'non-free')):
        return None
    if 'copyrighted' in lic_combined and 'cc' not in lic_combined and 'public domain' not in lic_combined:
        return None

    title_lower = title.lower()
    haystack = f'{title_lower} {desc.lower()} {artist.lower()} {lower_url}'

    if any(w in title_lower for w in SPOKEN_REJECT_WORDS):
        return None
    if track['must_any'] and not any(k in haystack for k in track['must_any']):
        return None
    if track['reject_any'] and any(r in haystack for r in track['reject_any']):
        return None

    score = 0
    if any(k in lic_combined for k in ('public domain', 'pd-usgov', 'cc0', 'no restrictions')):
        score += 45
    elif 'cc-by-sa' in lic_combined or 'cc by-sa' in lic_combined or 'cc-by' in lic_combined or 'cc by' in lic_combined:
        score += 25
    if 'nc' in lic_combined.split('-') or 'non-commercial' in lic_combined or 'noncommercial' in lic_combined:
        score -= 25

    if any(w in haystack for w in BAND_ORCHESTRA_BONUS_WORDS):
        score += 35
    if any(w in haystack for w in ('instrumental', 'orchestral')):
        score += 22

    for tok in re.findall(r'[a-z0-9]{3,}', query.lower()):
        if tok in title_lower:
            score += 12

    if any(w in haystack for w in ('synth', 'synthesized', 'synthesizer', 'timidity', 'chiptune', 'midi')):
        score -= 28
    if track['category'] == 'anthem' and any(w in haystack for w in ('vocal', 'sung', 'choir', 'chorus', 'lyrics')):
        score -= 14
    if any(w in haystack for w in ('edison', 'cylinder', '78rpm', '78 rpm', '1900', '1905', '1910', '1915')):
        score -= 22

    # Prefer modern MP3/OGG/Opus/FLAC sizes cleanly
    if lower_url.endswith(('.ogg', '.oga', '.mp3', '.opus', '.flac', '.wav')):
        score += 5

    return {
        'score': score,
        'source': 'Wikimedia Commons',
        'sourceTitle': title.removeprefix('File:'),
        'sourceUrl': url,
        'license': lic_short or usage_terms or 'Public domain / Free license',
        'artist': artist,
    }


def search_commons_candidates(
    opener: urllib.request.OpenerDirector,
    track: dict[str, Any],
    limiter: RateLimiter,
) -> list[dict[str, Any]]:
    by_url: dict[str, dict[str, Any]] = {}
    for q in track['queries']:
        params = urllib.parse.urlencode({
            'action': 'query',
            'generator': 'search',
            'gsrsearch': f'{q} filetype:audio',
            'gsrnamespace': '6',
            'gsrlimit': '12',
            'prop': 'imageinfo',
            'iiprop': 'url|size|mime|mediatype|extmetadata',
            'format': 'json',
        })
        url = f'https://commons.wikimedia.org/w/api.php?{params}'
        try:
            data = http_get_json(opener, url, limiter)
        except Exception:
            continue
        pages = (data or {}).get('query', {}).get('pages', {})
        for page in pages.values():
            cand = score_commons_candidate(page, track, q)
            if cand is None:
                continue
            prev = by_url.get(cand['sourceUrl'])
            if prev is None or cand['score'] > prev['score']:
                by_url[cand['sourceUrl']] = cand
        # Fast exit if we already have strong band/orchestral candidates
        top_score = max((c_['score'] for c_ in by_url.values()), default=-999)
        if top_score >= 90 and len(by_url) >= 3:
            break
    return sorted(by_url.values(), key=lambda x: x['score'], reverse=True)


def search_archive_candidates(
    opener: urllib.request.OpenerDirector,
    track: dict[str, Any],
    limiter: RateLimiter,
) -> list[dict[str, Any]]:
    queries = list(track.get('archive_queries') or [])
    if not queries and track['queries']:
        queries.append(track['queries'][0])
    out: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for q in queries[:2]:
        params = urllib.parse.urlencode({
            'q': f'({q}) AND mediatype:audio',
            'fl[]': ['identifier', 'title', 'creator', 'licenseurl'],
            'rows': '5',
            'output': 'json',
        }, doseq=True)
        url = f'https://archive.org/advancedsearch.php?{params}'
        try:
            data = http_get_json(opener, url, limiter)
        except Exception:
            continue
        docs = (data or {}).get('response', {}).get('docs', [])
        for doc in docs:
            ident = doc.get('identifier')
            if not ident:
                continue
            item_title = str(doc.get('title') or ident)
            creator = str(doc.get('creator') or '')
            lic = str(doc.get('licenseurl') or 'Internet Archive Public Domain / Free Audio')
            try:
                meta = http_get_json(opener, f'https://archive.org/metadata/{urllib.parse.quote(ident)}', limiter)
            except Exception:
                continue
            for f in (meta or {}).get('files', []):
                name = str(f.get('name') or '')
                fmt = str(f.get('format') or '')
                try:
                    size = int(f.get('size') or 0)
                except ValueError:
                    size = 0
                low_name = name.lower()
                if not low_name.endswith(('.mp3', '.ogg', '.flac', '.wav', '.opus')):
                    continue
                if size < 80_000 or size > 90_000_000:
                    continue
                haystack = f'{item_title} {low_name} {creator}'.lower()
                if any(w in haystack for w in SPOKEN_REJECT_WORDS):
                    continue
                if track['must_any'] and not any(k in haystack for k in track['must_any']):
                    continue
                if track['reject_any'] and any(r in haystack for r in track['reject_any']):
                    continue
                dl_url = f'https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(name)}'
                if dl_url in seen_urls:
                    continue
                seen_urls.add(dl_url)
                score = 20
                if fmt in ('VBR MP3', 'MP3', 'FLAC', 'Ogg Vorbis'):
                    score += 10
                if any(w in haystack for w in BAND_ORCHESTRA_BONUS_WORDS):
                    score += 20
                out.append({
                    'score': score,
                    'source': 'Internet Archive',
                    'sourceTitle': f'{item_title} / {name}',
                    'sourceUrl': dl_url,
                    'license': lic,
                    'artist': creator,
                })
                break
        if out:
            break
    return sorted(out, key=lambda x: x['score'], reverse=True)


def probe_and_validate_mp3(path: Path, category: str) -> tuple[bool, float, str]:
    try:
        probe = subprocess.run(
            [
                'ffprobe', '-v', 'error',
                '-select_streams', 'a:0',
                '-show_entries', 'stream=codec_name',
                '-show_entries', 'format=duration,size',
                '-of', 'json',
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=20,
        )
        if probe.returncode != 0:
            return False, 0.0, f'ffprobe failed: {probe.stderr.strip()}'
        info = json.loads(probe.stdout)
        streams = info.get('streams') or []
        if not streams:
            return False, 0.0, 'no audio stream'
        dur = float((info.get('format') or {}).get('duration') or 0.0)
        min_dur = 18.0 if category == 'anthem' else 25.0
        if dur < min_dur or dur > 1800.0:
            return False, dur, f'duration out of range ({dur:.1f}s, need {min_dur:.0f}..1800s)'

        vol = subprocess.run(
            ['ffmpeg', '-hide_banner', '-i', str(path), '-af', 'volumedetect', '-f', 'null', NULL_SINK],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=30,
        )
        stderr = vol.stderr or ''
        m_mean = re.search(r'mean_volume:\s*([-0-9.]+)\s*dB', stderr)
        m_max = re.search(r'max_volume:\s*([-0-9.]+)\s*dB', stderr)
        if not m_mean or not m_max:
            return False, dur, 'volumedetect missing metrics'
        mean_db = float(m_mean.group(1))
        max_db = float(m_max.group(1))
        if mean_db <= -45.0 or max_db <= -20.0:
            return False, dur, f'audio nearly silent (mean={mean_db}dB, max={max_db}dB)'
        return True, dur, 'ok'
    except Exception as exc:
        return False, 0.0, str(exc)


def transcode_to_mp3(src_path: Path, dst_mp3: Path, category: str) -> tuple[bool, float, str]:
    proc = subprocess.run(
        [
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
            '-i', str(src_path),
            '-vn',
            '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11',
            '-c:a', 'libmp3lame', '-b:a', '192k', '-ar', '44100', '-ac', '2',
            str(dst_mp3),
        ],
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=180,
    )
    if proc.returncode != 0:
        return False, 0.0, f'ffmpeg transcode error: {proc.stderr.strip()[:160]}'
    return probe_and_validate_mp3(dst_mp3, category)


def fetch_track(
    country: dict[str, Any],
    track: dict[str, Any],
    opener: urllib.request.OpenerDirector,
    commons_limiter: RateLimiter,
    archive_limiter: RateLimiter,
    used_urls: set[str],
    url_lock: threading.Lock,
    existing_index_by_file: dict[str, dict[str, Any]],
    force: bool,
    dry_run: bool,
    worker_tag: str,
) -> tuple[dict[str, Any] | None, str | None]:
    filename = f"{track['file_stem']}.mp3"
    final_path = OUTPUT_DIR / filename

    if final_path.is_file() and not force:
        ok, dur, reason = probe_and_validate_mp3(final_path, track['category'])
        if ok:
            prev = existing_index_by_file.get(filename) or {}
            src_url = str(prev.get('sourceUrl') or '')
            if src_url:
                with url_lock:
                    used_urls.add(src_url)
            entry = {
                'file': filename,
                'iso3': country['iso3'],
                'countryZh': country['zh'],
                'countryEn': country['en'],
                'category': track['category'],
                'titleZh': track['title_zh'],
                'durationSec': round(dur, 2),
                'sizeBytes': final_path.stat().st_size,
                'source': prev.get('source') or 'existing-local',
                'sourceTitle': prev.get('sourceTitle') or filename,
                'sourceUrl': src_url,
                'license': prev.get('license') or 'Public domain / Free license',
                'artist': prev.get('artist') or '',
            }
            return entry, None

    candidates = search_commons_candidates(opener, track, commons_limiter)
    if not candidates or track['archive_queries']:
        # Query Archive if Wikimedia came back empty or only low score (< 20)
        if not candidates or candidates[0]['score'] < 20:
            candidates.extend(search_archive_candidates(opener, track, archive_limiter))

    if track['category'] == 'anthem':
        iso2 = country['iso2'].lower()
        na_url = f'https://nationalanthems.info/{iso2}.mp3'
        candidates.append({
            'score': -50,
            'source': 'nationalanthems.info',
            'sourceTitle': f"{country['en']} National Anthem ({iso2}.mp3)",
            'sourceUrl': na_url,
            'license': 'CC BY 3.0 (nationalanthems.info)',
            'artist': 'nationalanthems.info',
        })

    if dry_run:
        top = candidates[0] if candidates else None
        if top:
            print(f"[DRY-RUN] {filename} -> {top['source']} | {top['sourceTitle']} (score={top['score']})")
            return {'file': filename, 'iso3': country['iso3'], 'sourceUrl': top['sourceUrl']}, None
        return None, f'{filename}: no candidates found'

    errors: list[str] = []
    tried = 0
    for cand in candidates:
        if tried >= 4:
            break
        src_url = cand['sourceUrl']
        with url_lock:
            if src_url in used_urls:
                continue
            used_urls.add(src_url)
        tried += 1

        ext = Path(urllib.parse.urlparse(src_url).path).suffix.lower()
        if not ext or len(ext) > 6:
            ext = '.bin'
        raw_tmp = TMP_DIR / f'{country["iso3"]}_{worker_tag}_{tried}.src{ext}'
        out_tmp = TMP_DIR / f'{country["iso3"]}_{worker_tag}_{tried}.mp3'
        try:
            limiter = archive_limiter if cand['source'] != 'Wikimedia Commons' else commons_limiter
            download_to_file(opener, src_url, raw_tmp, limiter)
            ok, dur, reason = transcode_to_mp3(raw_tmp, out_tmp, track['category'])
            if not ok:
                errors.append(f"{cand['sourceTitle']}: {reason}")
                with url_lock:
                    used_urls.discard(src_url)
                continue
            os.replace(out_tmp, final_path)
            entry = {
                'file': filename,
                'iso3': country['iso3'],
                'countryZh': country['zh'],
                'countryEn': country['en'],
                'category': track['category'],
                'titleZh': track['title_zh'],
                'durationSec': round(dur, 2),
                'sizeBytes': final_path.stat().st_size,
                'source': cand['source'],
                'sourceTitle': cand['sourceTitle'],
                'sourceUrl': src_url,
                'license': cand['license'],
                'artist': cand['artist'],
            }
            return entry, None
        except Exception as exc:
            errors.append(f"{cand['sourceTitle']}: {exc}")
            with url_lock:
                used_urls.discard(src_url)
        finally:
            for p in (raw_tmp, out_tmp):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass

    return None, f"{filename}: no working candidate ({'; '.join(errors[:2]) or 'empty search'})"


def main() -> int:
    parser = argparse.ArgumentParser(description='Download and normalize public-domain country BGM into b-Data/BGM/国家音乐/.')
    parser.add_argument('--proxy', help='HTTP/HTTPS proxy URL (or "direct" to disable proxy). Defaults to Windows User proxy or env.')
    parser.add_argument('--countries', help='Comma-separated ISO3 codes to process (e.g. AUT,DEU,CHN).')
    parser.add_argument('--workers', type=int, default=3, help='Parallel country download workers (default: 3).')
    parser.add_argument('--force', action='store_true', help='Re-download even if valid MP3 already exists.')
    parser.add_argument('--dry-run', action='store_true', help='Search candidates without downloading or writing files.')
    args = parser.parse_args()

    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        print('ERROR: ffmpeg and ffprobe must be available on PATH.', file=sys.stderr)
        return 2

    proxy_url = resolve_proxy(args.proxy)
    opener = make_opener(proxy_url)
    print(f'Using proxy: {proxy_url or "(direct)"}')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        TMP_DIR.mkdir(parents=True, exist_ok=True)

    existing_index_by_file: dict[str, dict[str, Any]] = {}
    if INDEX_PATH.is_file():
        try:
            old = json.loads(INDEX_PATH.read_text(encoding='utf-8'))
            for item in old.get('tracks', []):
                if item.get('file'):
                    existing_index_by_file[item['file']] = item
        except Exception:
            pass

    selected_isos = {s.strip().upper() for s in args.countries.split(',') if s.strip()} if args.countries else None
    target_countries = [
        country for country in COUNTRY_CATALOG
        if selected_isos is None or country['iso3'] in selected_isos
    ]
    if not target_countries:
        print('ERROR: no matching countries in catalog.', file=sys.stderr)
        return 2

    used_urls: set[str] = set()
    url_lock = threading.Lock()
    # Reserve sourceUrls from untouched countries when running a partial filter
    if selected_isos is not None:
        for fname, item in existing_index_by_file.items():
            if item.get('iso3') not in selected_isos and item.get('sourceUrl'):
                used_urls.add(item['sourceUrl'])

    commons_limiter = RateLimiter(0.85)
    archive_limiter = RateLimiter(0.35)

    results_by_file: dict[str, dict[str, Any]] = {}
    if selected_isos is not None:
        for fname, item in existing_index_by_file.items():
            if item.get('iso3') not in selected_isos and (OUTPUT_DIR / fname).is_file():
                results_by_file[fname] = item

    failures: list[str] = []

    def process_country(country: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]]:
        ok_tracks: list[dict[str, Any]] = []
        errs: list[str] = []
        for idx, track in enumerate(country['tracks']):
            entry, err = fetch_track(
                country=country,
                track=track,
                opener=opener,
                commons_limiter=commons_limiter,
                archive_limiter=archive_limiter,
                used_urls=used_urls,
                url_lock=url_lock,
                existing_index_by_file=existing_index_by_file,
                force=args.force,
                dry_run=args.dry_run,
                worker_tag=f't{idx}',
            )
            if entry is not None:
                ok_tracks.append(entry)
                if not args.dry_run:
                    print(f"[OK] {entry['file']} ({entry['durationSec']}s, {entry['source']} | {entry['license']})")
            if err is not None:
                errs.append(err)
                print(f"[FAIL] {err}", file=sys.stderr)
        return country['iso3'], ok_tracks, errs

    workers = max(1, min(args.workers, 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_country, country): country['iso3'] for country in target_countries}
        for fut in as_completed(futures):
            _iso3, ok_tracks, errs = fut.result()
            for entry in ok_tracks:
                results_by_file[entry['file']] = entry
            failures.extend(errs)

    if not args.dry_run:
        shutil.rmtree(TMP_DIR, ignore_errors=True)
        tracks_sorted = sorted(results_by_file.values(), key=lambda x: x['file'])
        by_country: dict[str, dict[str, Any]] = {}
        country_meta_map = {c_['iso3']: c_ for c_ in COUNTRY_CATALOG}
        for entry in tracks_sorted:
            iso3 = entry['iso3']
            meta = country_meta_map.get(iso3, {})
            bucket = by_country.setdefault(
                iso3,
                {
                    'iso3': iso3,
                    'iso2': meta.get('iso2', ''),
                    'zh': entry['countryZh'],
                    'en': entry['countryEn'],
                    'region': meta.get('region', ''),
                    'tracks': [],
                },
            )
            bucket['tracks'].append(entry['file'])

        index_doc = {
            'schemaVersion': 1,
            'generatedAt': datetime.now(timezone.utc).isoformat(),
            'countryCount': len(by_country),
            'trackCount': len(tracks_sorted),
            'byCountry': dict(sorted(by_country.items())),
            'tracks': tracks_sorted,
        }
        tmp_index = INDEX_PATH.with_suffix('.json.tmp')
        tmp_index.write_text(json.dumps(index_doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
        os.replace(tmp_index, INDEX_PATH)
        print(f"\nCompleted: {len(by_country)} countries, {len(tracks_sorted)} tracks indexed at {INDEX_PATH}")

    if failures:
        print(f"\nFailed tracks ({len(failures)}):", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1 if args.dry_run else 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
