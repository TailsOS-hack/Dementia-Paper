"""The larger-box comparison may alter only formerly missing estimates."""
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from cortex import anatomy
from cortex.study import volume_measure as measured, volume_buffer
from cortex.study.cache import write_json
from cortex.study.prepare import digest


class Compare(unittest.TestCase):
    def test_cannot_replace_original(self):
        old=dict(name='example',accepted=True)
        newer=dict(old,extension=True)
        self.assertIs(old,measured.relevant(1,old,{2:newer}))
        for val in (old,dict(old,accepted=False,failure='registration'),
                    dict(old,accepted=False,failure='segmentation',name='test')):
            with self.assertRaises(ValueError):
                measured.relevant(1,val,{1:newer})
        self.assertIs(newer,measured.relevant(1,dict(old,accepted=False,failure='segmentation'),{1:newer}))

    def test_sizes(self):
        def item(shape):
            return dict(accepted=True,shape=shape,quality=False,
                        profile=volume_buffer.footprint(shape,*anatomy._layout(shape),len(anatomy._IDS)))
        cases={0:item((151,139,129)),1:item((226,273,351)),2:dict(accepted=False)}
        q=measured.engineering([0],[1,2],cases)
        self.assertEqual(q['extension']['total'],2)
        self.assertEqual(q['extension']['succeeded'],1)
        self.assertEqual(q['extension']['quality'],0)
        self.assertLess(q['extension']['ratio'],1.)
        self.assertIsNone(measured.engineering([0,1],[2],cases)['extension']['ratio'])
        with self.assertRaises(ValueError):
            measured.engineering([2],[0,1],cases)
        with self.assertRaises(ValueError):
            measured.engineering([0,1],[1,2],cases)
        cases[1]['profile']['rolling']-=1
        with self.assertRaises(ValueError):
            measured.engineering([0],[1,2],cases)

    def test_frozen_source(self):
        with TemporaryDirectory() as d:
            dest=Path(d)
            write_json(dest/'method.json',dict(step=1))
            old=dict(key='case',method=digest(dest/'method.json'),item=dict(estimate=False))
            write_json(dest/'case.json',old)
            receipt=dict(records=dict(case=digest(dest/'case.json')))
            self.assertEqual(measured.baseline(dest,receipt,'case'),old['item'])
            write_json(dest/'case.json',dict(old,item=dict(estimate=True)))
            with self.assertRaises(ValueError):
                measured.baseline(dest,receipt,'case')
            receipt['records']['case']=digest(dest/'case.json')
            write_json(dest/'method.json',dict(step=2))
            with self.assertRaises(ValueError):
                measured.baseline(dest,receipt,'case')
