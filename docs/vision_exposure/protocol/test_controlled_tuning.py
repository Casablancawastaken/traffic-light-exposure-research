import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import run_controlled_tuning as m

class ControlledTests(unittest.TestCase):
    def test_limit_no_gt_dependency_and_ten_phases(self):
        p=[{'class':c,'score':i/20,'box':[i,0,i+5,10]} for c in m.CLASSES for i in range(10)]
        q=m.limit_predictions(p,3)
        self.assertEqual(len(q),9)
        self.assertEqual([x['score'] for x in q if x['class']=='car'],[.45,.4,.35])
        self.assertEqual(m.limit_predictions(list(reversed(p)),3),q)
        gt=[]; im=np.zeros((640,640,3),np.uint8)
        a,_=m.evaluate(im,gt,p); b,_=m.evaluate(im,gt,q)
        ar=m.empty_counts(); br=m.empty_counts(); m.add(ar,a,10);m.add(br,b,10)
        self.assertTrue(m.over_cap(ar));self.assertEqual(m.over_cap(br),[])
        self.assertEqual(m.totals(br)['car']['fp'],30)

    def test_groups_and_color_denominator(self):
        rgb,alpha,box,em=m.light_patch(700,'red',(500,155))
        layer={'class':'traffic light','size':'small','box':box,'color':'red','depth':45,'rgb':rgb,'alpha':alpha,'emission':em}
        im,gt,_=m.render((np.zeros((640,640,3),np.float32),[layer]))
        pred=[{'class':'traffic light','score':.9,'box':box}]
        a,_=m.evaluate(im,gt,pred); d=m.metrics(m.totals(a)['traffic light'])
        self.assertEqual(d['tp'],1);self.assertEqual(d['color_error_denominator'],1);self.assertEqual(d['color_errors'],0)
        a,_=m.evaluate(im,gt,[]);d=m.metrics(m.totals(a)['traffic light'])
        self.assertEqual(d['fn'],1);self.assertEqual(d['color_error_denominator'],0);self.assertIsNone(d['color_error_rate'])

    def test_render_size_and_phase(self):
        for a,s in zip((700,3600,11000),m.SIZES):
            rgb,alpha,box,em=m.light_patch(a,'green',(500,155));self.assertEqual(m.size_group(box),s)
            layer={'class':'traffic light','size':s,'box':box,'color':'green','depth':25,'rgb':rgb,'alpha':alpha,'emission':em}
            im,gt,blur=m.render((np.zeros((640,640,3),np.float32),[layer]),30,8,100,.2,.3,16,True)
            self.assertEqual(im.shape,(640,640,3));self.assertEqual(gt[0]['size'],s);self.assertGreater(blur,0)

    def test_real_crop_sizes(self):
        im=np.ones((280,200,3),np.uint8)*125
        for a,s in zip((700,3600,11000),m.SIZES):
            for box,center in [([20,20,70,260],(140,455)),([10,30,190,110],(452,445))]:
                _,_,b,_=m.patch_object(im,box,a,center);self.assertEqual(m.size_group(b),s)

if __name__=='__main__': unittest.main()
