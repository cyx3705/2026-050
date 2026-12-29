"""DATA-ATLANTIC-006. Non-destructive source, date and parcel checks."""
from unittest import TestCase,main
import numpy as np
from north_america import atlantic_events as ae, atlantic_transfers as at
from north_america.atlantic_ledger import evidence
from north_america import atlantic_coasts as ac, atlantic_review as review
from north_america import atlantic_revision as revision
from storage.point_migration import POINT_V2


class Atlantic(TestCase):
    def test_review_coverage(self):
        refs=ae.evidence()
        old=review.load(refs).values()
        pending={r['n'] for r in old if r['status']=='证据不足'}
        dates={r['n'] for r in old if r['status']=='分期偏差'}
        self.assertEqual((len(pending),len(dates)),(225,44))
        results=revision.follow(refs)
        self.assertEqual({r['n'] for r in results},pending|dates)
        more={r['n'] for r in results if r['n'] in pending and r['status']=='分期偏差'}
        self.assertEqual(more,{67,124})
        damaged=set(revision.ZERO+revision.CROSS)
        self.assertEqual(dates&damaged,{79})
        self.assertEqual(set(revision.ACTIONS),damaged|dates|more)
        self.assertEqual(len(revision.ACTIONS),73)

    def test_crossing_on_storage_grid(self):
        g=revision.sh.Polygon([(0,0),(4,4),(0,4),(4,0)])
        fixed=revision.grid(g)
        self.assertTrue(fixed.is_valid)
        self.assertEqual(fixed.area,8)
        self.assertTrue(revision.grid(fixed).equals(fixed))

    def test_four_separate_islands(self):
        refs=ae.evidence()
        periods=list(ac.periods(refs))
        self.assertEqual(len(periods),26)
        for k in ac.ADDRESS:
            cursor=ac.LO
            for key,a,b,i in periods:
                if k!=key:continue
                self.assertEqual(cursor,a)
                self.assertLess(a,b)
                cursor=b
            self.assertEqual(cursor,ac.HI)
        def british(d):
            return {k for k,a,b,i in periods if a<=ac.day(d)<b and i in (523,525)}
        self.assertEqual(british('1794-07-05'),{ac.MARIE,ac.BASSE,ac.MARTIN})
        self.assertEqual(british('1794-11-27'),{ac.BASSE,ac.MARTIN})
        self.assertEqual(british('1802-09-13'),{ac.MARTIN})
        self.assertFalse(british('1802-09-14'))
        self.assertEqual(british('1808-03-02'),{ac.MARIE})
        self.assertEqual(british('1814-12-08'),{ac.MARIE})
        self.assertFalse(british('1814-12-09'))
        self.assertEqual(british('1815-07-18'),{ac.MARIE})
        self.assertFalse(british('1816-07-25'))
        refs['guadeloupe-out-1816']['date']='1816-07'
        with self.assertRaises(ValueError):list(ac.periods(refs))

    def test_endpoint_identities(self):
        refs=ae.evidence()
        rows=list(review.load(refs).values())
        self.assertEqual(len(rows),448)
        self.assertEqual(len({r['face'] for r in rows}),289)
        self.assertEqual(len({r['finding'] for r in rows}),448)
        for change in (dict(face=rows[0]['face']+'0'),dict(n=2),dict(sources=[]),
                       dict(refs=['unknown']),dict(when='1720-02-30')):
            with self.assertRaises(ValueError):review.checked([dict(rows[0],**change),*rows[1:]],refs)

    def test_separate_occupation_and_treaty(self):
        refs=ae.evidence()
        self.assertEqual(refs['north-saint-pierre-1783']['date'],'1783-09-03')
        self.assertEqual(refs['north-saint-pierre-return-1783']['date'],'1783-07-28')
        self.assertEqual(refs['north-saint-pierre-1802']['date'],'1802-08-20')
        self.assertEqual(refs['north-saint-pierre-1803']['date'],'1803-03-20')
        self.assertNotEqual(refs['amiens-1802']['date'],refs['martinique-out-1802']['date'])
        self.assertNotIn(523,{k[0] for k in at.RETIME})
        self.assertNotIn(525,{k[0] for k in at.RETIME})

    def test_calendar(self):
        pair,old,expected=at.ISLANDS[0]
        a=at.day(old[0])
        new=sorted((x,y,owner) for (owner,_,_),dates in at.RETIME.items() for x,y in dates)
        self.assertEqual([at.stamp(x) for x,_,_ in new],[old[0],*expected])
        for j,(x,y,owner) in enumerate(new):
            self.assertEqual(x,a)
            self.assertLess(x,y)
            self.assertEqual(owner,pair[j%2])
            a=y
        self.assertEqual(a,at.day(old[-1]))

    def test_minimal_points_and_reject_mismatch(self):
        pts=np.zeros(len(at.RETIME)+1,dtype=POINT_V2)
        for row,(owner,a,b) in zip(pts,at.RETIME):
            row['id'],row['start'],row['end']=owner,a,b
        pts[-1]['id']=525
        changed=at.retime_points(pts)
        self.assertEqual(changed[-1].tobytes(),pts[-1].tobytes())
        self.assertEqual(len(changed),len(pts)+2)
        with self.assertRaises(ValueError):at.retime_points(pts[1:])
        pts[1]['xy'][0]=2
        with self.assertRaises(ValueError):at.retime_points(pts)

    def test_precision(self):
        refs=ae.evidence()
        data={'schemaVersion':1,'events':[dict(id='ca-hbc',date='1670-01-01',precision='year')]}
        subset={k:refs[k] for k in ('north-hbc-charter-1670','amiens-1802','ninety-six-out-1781')}
        result=ae.merge(data,subset)
        self.assertEqual(len(result['events']),2)
        self.assertEqual(result['events'][0]['date'],'1670-05-02')
        self.assertEqual(result,ae.merge(result,subset))
        self.assertEqual(data['events'][0]['date'],'1670-01-01')
        weak=dict(refs['amiens-1802'],sources=['https://www.rulers.org/'])
        self.assertFalse(ae.publishable(weak))
        for field in (dict(date='1802-02-29'),dict(sources=[]),dict(mapDates=['1776-02'])):
            with self.assertRaises(ValueError):ae.validate(dict(weak,**field))

    def test_no_date_only_join(self):
        ref=ae.evidence()['mobile-1763']
        t=ref['date']
        res=evidence(t,477,-62,45,(-63,44,-61,47),{'m':ref},{t:['m']},None)
        self.assertEqual(res,('待查',[]))
        self.assertEqual(evidence('1854-06-30',485,-94,48,(),{},{},None),('美方底图换版',[]))


if __name__=='__main__':main()
