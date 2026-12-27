"""NOMOS-PARTY-001. Validate the independent party tables without opening map data."""
import csv
import unittest
from collections import defaultdict
from datetime import date
from itertools import combinations, product

from project_paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / 'b-政党库'


def rows(path, *key):
    result = {}
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if None in row or None in row.values():
                raise ValueError(f'{path}: malformed row {row}')
            identity = tuple(row[k] for k in key)
            if not identity[0] or identity in result:
                raise ValueError(f'{path}: empty or duplicate key {identity}')
            result[identity] = row
    return list(result.values())


class PartyLibraryTests(unittest.TestCase):
    def test_party_preflight(self):
        elections = {r['election_id']: r['jurisdiction'] for r in rows('选举.csv', 'election_id')}
        for eid, expected in [('BE_CH_2024', 12), ('LU_CH_2023', 7), ('GB_HC_2024', 7)]:
            self.assertEqual(elections[eid], eid[:2])
            versions = {r['source_id']: r for r in rows(eid + '/纲领版本.csv', 'source_id')}
            lists = {r['list_id'] for r in rows(eid + '/参选名单.csv', 'list_id')}
            self.assertEqual(len(lists), expected)
            self.assertEqual({r['list_id'] for r in versions.values()}, lists)
            for r in rows(eid + '/主张标注.csv', 'list_id', 'issue_id', 'integration_target'):
                if r['status'] != 'coded':
                    continue
                v = versions[r['source_ids']]
                self.assertEqual(v['list_id'], r['list_id'])
                self.assertTrue(v['date_reference'] and v['date_basis'])
                if v['pdf_pages']:
                    self.assertRegex(v['sha256'], r'^[0-9a-f]{64}$')
                    if r['page_section'].startswith('PDF '):
                        pages = r['page_section'][4:].replace('-', ',').split(',')
                        self.assertTrue(all(1 <= int(p) <= int(v['pdf_pages']) for p in pages))
        keys = ('list_id', 'issue_id', 'integration_target')
        original = {tuple(r[k] for k in keys): r['position'] for r in rows('NL_TK_2023/主张标注.csv', *keys)}
        for r in rows('NL_TK_2023/推演排除.csv', *keys):
            self.assertTrue(r['reason'])
            self.assertEqual(original[tuple(r[k] for k in keys)], r['position'])

    def test_library(self):
        parties = {p['party_id']: p for p in rows('政党.csv', 'party_id')}
        for p in parties.values():
            self.assertTrue(p['name'] and p['jurisdiction'] and p['source_url'])
        issues = {a['issue_id']: a['issue_name'] for a in rows('主张维度.csv', 'issue_id')}
        self.assertEqual(issues['integration'], '一体化')
        elections = rows('选举.csv', 'election_id')
        self.assertIn('NL_TK_2023', {e['election_id'] for e in elections})
        self.assertIn('SE_RD_2022', {e['election_id'] for e in elections})
        for e in elections:
            eid = e['election_id']
            with self.subTest(election=eid):
                self.assertRegex(eid, r'^[A-Za-z0-9_-]+$')
                folder = ROOT / eid
                ballots = rows(folder / '参选名单.csv', 'list_id')
                self.assertTrue(ballots)
                self.assertEqual(len({int(b['list_no']) for b in ballots}), len(ballots))
                members = {b['list_id']: set() for b in ballots}
                for link in rows(folder / '名单成员.csv', 'list_id', 'party_id'):
                    party = link['party_id']
                    self.assertEqual(parties[party]['jurisdiction'], e['jurisdiction'])
                    members[link['list_id']].add(party)
                self.assertTrue(all(members.values()))
                sources = rows(folder / '纲领.csv', 'list_id', 'party_id', 'program_url')
                for src in sources:
                    group = members[src['list_id']]
                    if src['party_id']:
                        self.assertIn(src['party_id'], group)
                    self.assertRegex(src['program_url'], r'^https?://[^/]+/')
                if eid == 'NL_TK_2023':
                    self.assertEqual(len(ballots), 26)
                    self.assertEqual(len(set.union(*members.values())), 28)
                    self.assertEqual(members[eid + '_L03'], {'NL_GL', 'NL_PVDA'})
                    self.assertEqual(members[eid + '_L17'], {'NL_PIRATENPARTIJ_NEDERLAND', 'NL_DE_GROENEN'})
                    self.assertEqual({s['list_id'] for s in sources}, set(members))
                labels = rows(folder / '主张标注.csv', 'list_id', 'issue_id', 'integration_target')
                if eid == 'SE_RD_2022':
                    codes = {'M': '0001', 'S': '0002', 'L': '0003', 'C': '0004',
                             'V': '0005', 'MP': '0055', 'KD': '0068', 'SD': '0110'}
                    self.assertEqual({b['list_id']: b['list_no'] for b in ballots},
                                     {f'{eid}_{k}': code for k, code in codes.items()})
                    for k in codes:
                        self.assertEqual(members[f'{eid}_{k}'], {f'SE_{k}'})
                    self.assertEqual({s['list_id'] for s in sources}, set(members))
                self.assertEqual({(a['list_id'], a['issue_id']) for a in labels},
                                 {(lid, k) for lid in members for k in issues})
                for a in labels:
                    with self.subTest(ballot=a['list_id'], issue=a['issue_id']):
                        self.check_label(a, date.fromisoformat(e['election_date']))

    def test_manifesto_references(self):
        for eid in ('NL_TK_2023', 'SE_RD_2022'):
            folder = ROOT / eid
            versions = {v['source_id']: v for v in rows(folder / '纲领版本.csv', 'source_id')}
            for v in versions.values():
                self.assertRegex(v['sha256'], r'^[0-9a-f]{64}$')
                self.assertGreater(int(v['pdf_pages']), 0)
                self.assertTrue(v['date_basis'] and v['date_reference'])
            for a in rows(folder / '主张标注.csv', 'list_id', 'issue_id', 'integration_target'):
                with self.subTest(ballot=a['list_id'], issue=a['issue_id']):
                    ids = a['source_ids'].split('|')
                    urls = [a['evidence_url']]
                    if a['additional_evidence_url']:
                        urls.append(a['additional_evidence_url'])
                    sections = a['page_section'].split(' / ')
                    self.assertEqual(len(ids), len(urls))
                    self.assertEqual(len(ids), len(sections))
                    self.assertTrue(a['summary'] and a['date_basis'])
                    for sid, url, section in zip(ids, urls, sections):
                        v = versions[sid]
                        self.assertEqual(v['list_id'], a['list_id'])
                        pages = section.split('PDF ')[1].replace('-', ',').split(',')
                        self.assertEqual(url, v['document_url'] + '#page=' + pages[0])
                        self.assertTrue(all(1 <= int(n) <= int(v['pdf_pages']) for n in pages))

    def test_german_elections(self):
        # The roster covers parliamentary candidacies, not just second-vote lists.
        elections = {e['election_id']: e for e in rows('选举.csv', 'election_id')}
        for year, total, state_lists in ((2017, 42, 34), (2021, 47, 40), (2025, 29, 29)):
            eid = f'DE_BT_{year}'
            folder = ROOT / eid
            ballots = {b['list_id'] for b in rows(folder / '参选名单.csv', 'list_id')}
            cross = rows(folder / '票表对照.csv', 'list_id')
            self.assertEqual(len(cross), total)
            self.assertEqual({c['list_id'] for c in cross}, ballots)
            self.assertEqual(len({c['party_id'] for c in cross}), total)
            self.assertEqual({(c['list_id'], c['party_id']) for c in cross},
                             {(r['list_id'], r['party_id']) for r in rows(folder / '名单成员.csv', 'list_id')})
            self.assertEqual(sum(c['scope'] == 'state_list' for c in cross), state_lists)
            self.assertEqual(len({c['official_group'] for c in cross}), total)
            versions = {v['list_id']: v for v in rows(folder / '纲领版本.csv', 'source_id')}
            programs = {v['list_id']: v['program_url'] for v in rows(folder / '纲领.csv', 'list_id')}
            self.assertEqual(programs, {k: v['document_url'] for k, v in versions.items()})
            audit = {s['list_id']: s for s in rows(folder / '来源核查.csv', 'list_id')}
            self.assertEqual(set(audit), ballots)
            self.assertEqual(set(versions), {k for k, s in audit.items() if s['document_status'] != 'missing_document'})
            groups = defaultdict(set)
            for c in cross:
                lid = c['list_id']
                self.assertEqual(c['list_source'], elections[eid]['list_source'])
                self.assertIn(c['scope'], ('state_list', 'constituency_only'))
                self.assertEqual(c['vote_list_id'], eid + '_' + c['official_group'] if c['scope'] == 'state_list' else '')
                groups[c['program_id']].add(lid)
                self.assertEqual(audit[lid]['program_id'], c['program_id'])
                self.assertTrue(audit[lid]['verification_note'] and audit[lid]['search_index'])
                self.assertEqual(audit[lid]['source_id'], versions.get(lid, {}).get('source_id', ''))
            self.assertEqual([g for g in groups.values() if len(g) > 1], [{eid + '_CDU', eid + '_CSU'}])
            codes = defaultdict(dict)
            for a in rows(folder / '主张标注.csv', 'list_id', 'issue_id'):
                lid = a['list_id']
                self.assertEqual(a['status'] == 'missing_document', lid not in versions)
                self.assertNotEqual(a['status'], 'pending')
                self.assertTrue(a['summary'])
                if lid not in versions:
                    for field in ('source_ids', 'public_date', 'evidence_url', 'page_section', 'position', 'salience'):
                        self.assertFalse(a[field])
                    continue
                v, s = versions[lid], audit[lid]
                self.assertEqual(a['source_ids'], v['source_id'])
                self.assertEqual((a['public_date'], a['date_basis']), (v['public_by'], v['date_basis']))
                self.assertTrue(v['date_reference'] and v['version_note'])
                if v['public_by']:
                    self.assertLess(date.fromisoformat(v['public_by']), date.fromisoformat(elections[eid]['election_date']))
                else:
                    self.assertEqual(v['date_basis'], 'election_edition_only')
                    self.assertEqual(a['review_state'], 'unreviewed')
                    self.assertTrue(a['uncertainty'])
                if s['document_status'] == 'partial':
                    self.assertIn(a['status'], ('ambiguous', 'coded'))
                    self.assertEqual(a['review_state'], 'unreviewed')
                else:
                    self.assertRegex(v['sha256'], r'^[0-9a-f]{64}$')
                pdf = s['document_format'] == 'pdf'
                prefix = 'PDF ' if pdf else '网页段 '
                self.assertTrue(a['page_section'].startswith(prefix))
                location, _, keyword = a['page_section'][len(prefix):].partition(' · ')
                if not pdf and a['status'] == 'coded':
                    self.assertTrue(keyword)
                units = location.replace('-', ',').split(',')
                self.assertTrue(all(1 <= int(n) <= int(s['unit_count']) for n in units))
                self.assertEqual(v['pdf_pages'], s['unit_count'] if pdf else '')
                self.assertEqual(a['evidence_url'], v['document_url'] + ('#page=' + units[0] if pdf else ''))
                codes[lid][a['issue_id']] = {k: val for k, val in a.items() if k not in ('list_id', 'source_ids')}
            self.assertEqual(codes[eid + '_CDU'], codes[eid + '_CSU'])

    def test_canada_and_norway(self):
        elections = {e['election_id']: e for e in rows('选举.csv', 'election_id')}
        for eid, count, votes, areas in (
            ('CA_HC_2019', 1, 8367, 338),
            ('CA_HC_2021', 6, 16043755, 338),
            ('NO_ST_2021', 14, 2945776, 356),
        ):
            folder = ROOT / eid
            e = elections[eid]
            ballots = {b['list_id']: b['list_no'] for b in rows(folder / '参选名单.csv', 'list_id')}
            cross = rows(folder / '票表对照.csv', 'list_id')
            self.assertEqual(len(cross), count)
            self.assertEqual({r['list_id'] for r in cross}, set(ballots))
            self.assertEqual(sum(int(r['valid_votes']) for r in cross), votes)
            self.assertEqual(len({r['official_group'] for r in cross}), count)
            self.assertEqual(len({r['vote_list_id'] for r in cross}), count)
            self.assertEqual({(r['list_id'], r['party_id']) for r in cross},
                             {(r['list_id'], r['party_id']) for r in rows(folder / '名单成员.csv', 'list_id')})
            for r in cross:
                self.assertEqual(r['list_id'], r['program_id'])
                self.assertEqual(r['list_source'], e['list_source'])
                self.assertEqual(r['input_election'], e['jurisdiction'] + eid[-2:])
                self.assertEqual(r['vote_list_id'], eid + '_' + r['input_party_id'])
                self.assertTrue(0 < int(r['area_count']) <= areas)
                self.assertTrue(0 < int(r['valid_votes']) <= int(r['area_valid']))
                if e['jurisdiction'] == 'NO':
                    self.assertEqual(r['scope'], 'municipality')
                    self.assertEqual(r['official_group'], ballots[r['list_id']])
                    self.assertEqual(r['input_party_id'], r['official_group'])
                else:
                    self.assertEqual(r['scope'], 'electoral_district')
                    self.assertEqual(r['list_id'], r['vote_list_id'])
            audit = {v['list_id']: v for v in rows(folder / '来源核查.csv', 'list_id')}
            versions = {v['list_id']: v for v in rows(folder / '纲领版本.csv', 'source_id')}
            self.assertEqual(set(audit), set(ballots))
            self.assertEqual(set(versions), set(ballots))
            self.assertEqual({v['list_id']: v['program_url'] for v in rows(folder / '纲领.csv', 'list_id')},
                             {lid: v['document_url'] for lid, v in versions.items()})
            for lid, v in versions.items():
                self.assertEqual(v['source_id'], audit[lid]['source_id'])
                self.assertEqual(audit[lid]['program_id'], lid)
                self.assertEqual(v['pdf_pages'], audit[lid]['unit_count'])
                self.assertTrue(v['version_note'] and v['date_reference'] and audit[lid]['verification_note'])
                self.assertRegex(v['sha256'], r'^[0-9a-f]{64}$')
                if v['public_by']:
                    self.assertLess(date.fromisoformat(v['public_by']), date.fromisoformat(e['election_date']))
                else:
                    self.assertEqual(v['date_basis'], 'election_edition_only')
            labels = rows(folder / '主张标注.csv', 'list_id', 'issue_id', 'integration_target')
            for a in labels:
                v = versions[a['list_id']]
                self.assertEqual(a['source_ids'], v['source_id'])
                self.assertEqual((a['public_date'], a['date_basis']), (v['public_by'], v['date_basis']))
                self.assertTrue(a['summary'] and a['annotator'])
                self.assertRegex(a['page_section'], r'^PDF [0-9]+(,[0-9]+)*$')
                pages = a['page_section'][4:].split(',')
                self.assertTrue(all(1 <= int(p) <= int(v['pdf_pages']) for p in pages))
                self.assertEqual(a['evidence_url'], v['document_url'] + '#page=' + pages[0])
                if not v['public_by'] or a['status'] == 'ambiguous':
                    self.assertTrue(a['uncertainty'])
                if not v['public_by']:
                    self.assertEqual(a['review_state'], 'unreviewed')
            if eid.startswith('CA_'):
                target = next(r for r in cross if r['party_id'] == 'CA_LBT')
                self.assertEqual(target['input_party_id'], 'LBT')
                self.assertEqual(int(target['area_count']), 24 if eid.endswith('2019') else 13)
                positions = {a['issue_id']: a for a in labels if a['list_id'] == target['list_id']}
                self.assertEqual(positions['asylum']['status'], 'ambiguous')
                self.assertLess(int(positions['climate']['position']), 0)

    def test_three_country_coverage(self):
        self.check_coverage('荷兰瑞典德国-主张覆盖.md',
                            ('NL_TK_2023', 'SE_RD_2022', 'DE_BT_2017', 'DE_BT_2021', 'DE_BT_2025'))

    def test_five_country_coverage(self):
        self.check_coverage('五国-主张覆盖.md',
                            ('NL_TK_2023', 'SE_RD_2022', 'DE_BT_2017', 'DE_BT_2021', 'DE_BT_2025',
                             'CA_HC_2019', 'CA_HC_2021', 'NO_ST_2021'))

    def check_coverage(self, filename, elections):
        """Recompute the published tables by issue and by joint campaign programme."""
        issues = [r['issue_id'] for r in rows('主张维度.csv', 'issue_id')]
        names = ('收入再分配', '个人自主', '庇护准入', '一体化', '气候减排', '地方分权')
        report = (ROOT / filename).read_text(encoding='utf-8-sig')
        table = defaultdict(list)
        for line in report.splitlines():
            if line.startswith('| '):
                cells = [v.strip().replace(' ★', '') for v in line.strip('|').split('|')]
                if cells[1].isdigit():
                    table[cells[0]].append(cells[1:])
        units = defaultdict(dict)
        for eid in elections:
            folder = ROOT / eid
            mapping = {}
            if (folder / '票表对照.csv').exists():
                mapping = {r['list_id']: r['program_id'] for r in rows(folder / '票表对照.csv', 'list_id')}
            for a in rows(folder / '主张标注.csv', 'list_id', 'issue_id', 'integration_target'):
                if a['integration_target'] == '荷比卢':
                    continue
                if a['issue_id'] == 'integration' and a['status'] == 'coded' and not eid.startswith('CA_'):
                    self.assertEqual(a['integration_target'], '欧盟')
                lid, key = a['list_id'], a['issue_id']
                unit = units[mapping.get(lid, lid)]
                val = int(a['position']) if a['status'] == 'coded' else None
                # Different cooperation targets can disagree. A party still counts only once.
                if eid.startswith('CA_') and key == 'integration' and key in unit:
                    if unit[key] != val:
                        unit[key] = None
                else:
                    self.assertEqual(unit.setdefault(key, val), val)
        for key, name in zip(issues, names):
            counts = [sum(u[key] == v for u in units.values()) for v in (-2, -1, 0, 1, 2, None)]
            self.assertEqual(table[name], [list(map(str, counts))])
        for i, j in combinations(range(len(issues)), 2):
            counts = [sum((u[issues[i]] or 0) * a > 0 and (u[issues[j]] or 0) * b > 0
                          for u in units.values()) for a, b in product((-1, 1), repeat=2)]
            self.assertEqual(table[f'{names[i]} × {names[j]}'], [list(map(str, counts))])
        def sign(value):
            return None if value is None else (value > 0) - (value < 0)

        for a, name in enumerate(('放宽', '维持', '收紧'), start=-1):
            counts = [sum(sign(u['asylum']) == a and sign(u['climate']) == b
                          for u in units.values()) for b in (-1, 0, 1)]
            self.assertEqual(table[name], [list(map(str, counts))])
        patterns = defaultdict(int)
        for u in units.values():
            if all(u[k] for k in issues):
                patterns[''.join('+' if u[k] > 0 else '−' for k in issues)] += 1
        for pattern, count in patterns.items():
            self.assertEqual(table[f'`{pattern}`'][0][0], str(count))
        self.assertEqual(sum(key.startswith('`') for key in table), len(patterns))

    def check_label(self, a, election_date):
        self.assertIn(a['review_state'], ('unreviewed', 'reviewed'))
        self.assertIn(a['status'], ('pending', 'coded', 'not_mentioned', 'ambiguous', 'missing_document'))
        if a['issue_id'] != 'integration':
            self.assertFalse(a['integration_target'])
        if a['status'] != 'coded':
            self.assertFalse(a['position'])
            self.assertIn(a['salience'], ('', '0') if a['status'] == 'not_mentioned' else ('',))
            if a['status'] == 'pending':
                self.assertEqual(a['review_state'], 'unreviewed')
            return
        if a['issue_id'] == 'integration':
            self.assertTrue(a['integration_target'].strip())
        self.assertIn(a['position'], ('-2', '-1', '0', '1', '2'))
        self.assertIn(a['salience'], ('0', '1', '2'))
        if a['date_basis'] == 'election_edition_only':
            self.assertTrue(a['list_id'].startswith(('DE_BT_', 'NO_ST_')) and a['uncertainty'])
            self.assertFalse(a['public_date'])
            self.assertEqual(a['review_state'], 'unreviewed')
        else:
            self.assertLess(date.fromisoformat(a['public_date']), election_date)
        for k in ('evidence_url', 'page_section', 'summary', 'annotator'):
            self.assertTrue(a[k].strip(), k)


if __name__ == '__main__':
    unittest.main()
