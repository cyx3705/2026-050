"""DATA-ATLANTIC-006. Non-destructive source, date and parcel checks."""
from unittest import TestCase,main
import numpy as np
from north_america import atlantic_events as ae, atlantic_transfers as at
from north_america.atlantic_ledger import evidence
from storage.point_migration import POINT_V2


class Atlantic(TestCase):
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
