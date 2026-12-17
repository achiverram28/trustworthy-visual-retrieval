"""Tests for scoring, interventions and the numerical claims in the paper."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from methods import kernels as k
from methods.evidence import region_masks, overlap

ROOT = Path(__file__).resolve().parents[1]

class Methods(unittest.TestCase):
    def setUp(self):
        self.m = dict(grid_h=2, grid_w=2, visual_rows=[0,1,2,3], length=5)

    def test_maxsim_and_replacement(self):
        sim=np.array([[1,1,.2,0,-1],[1,.1,.2,0,.75]])
        score,ids=k.maxsim(np.eye(2),sim.T)
        self.assertEqual(score,2)
        t=k.replacement(sim,self.m,[0],2)
        np.testing.assert_allclose(t["loss"],[0,.25])
        self.assertEqual(t["substitute_visual"],[True,False])

    def test_area(self):
        np.testing.assert_allclose(overlap(47,40).sum(1),1)
        masks=region_masks(np.eye(5),self.m)
        for mask in masks.values():
            self.assertEqual(len(set(mask)),320)

    def test_selector(self):
        gram=np.eye(4,dtype=np.float32)
        chosen=k.subsets(gram,self.m,"page",[.25,.5])
        self.assertEqual(len(chosen),12)
        for name,ix in chosen.items():
            self.assertIn(4,ix)
            self.assertEqual(len(ix),2 if name.endswith("_25") else 3)
        self.assertEqual(len(set(k.order_by_regret(np.ones((3,4)),4))),4)

    def test_pixel_control(self):
        self.assertAlmostEqual(k.pixel_contrast(4,[6,8],3),1)

    def test_swap(self):
        rng=np.random.default_rng(43)
        self.assertTrue((k.derange([0,1],rng)==[1,0]).all())
        with self.assertRaises(ValueError):
            k.derange([0],rng)
        full=np.array([[2.,1.],[1.,2.]])
        constant=np.ones_like(full)
        np.testing.assert_array_equal(k.swap(full,constant,[1,0]),full)
        meta={"query_ids":["a","b"],"doc_ids":["x","y"],"qrels":{"a":{"x":1},"b":{"y":1}}}
        qm={"token_ids":[1,2],"groups":{"structural":[0],"prefix":[0],"suffix":[],
                                         "expansion":[],"content":[1]}}
        rows,out=k.compare(meta,{"a":{"meta":qm},"b":{"meta":qm}},
            {"all":full,"content":full-constant,"structural":constant},"test","test")
        self.assertEqual(out["ndcg_drop"],0)
        self.assertEqual(out["matched"],2)

    def test_opposite_queries(self):
        doc=[{"signs":[a,b]} for a in [1,-1] for b in [1,-1]]
        qs=[{"panel":p,"sign":s} for p in [0,1] for s in [1,-1]]
        scores=np.array([[q["sign"]*d["signs"][q["panel"]] for d in doc] for q in qs])
        result=list(k.describe({"queries":qs,"docs":doc},scores))
        self.assertTrue(all(t["both"]==1 and t["strict"]==1 for t in result))

class Paper(unittest.TestCase):
    def table(self,name):
        return pd.read_csv(ROOT/"tables"/(name+".csv"))

    def test_main_numbers(self):
        t=self.table("01_native")
        np.testing.assert_allclose(t["mean"],[.6348,.6551,.6209,.6393],atol=.00005)
        t=self.table("02_structural").query("intervention=='joint_ndcg_drop'")
        np.testing.assert_allclose(t["drop"],[-.0002,.0004,.0132,.0361],atol=.00005)
        self.assertTrue(self.table("03_same_page").queries.eq(940).all())
        self.assertTrue(self.table("04_strict")["sum"].eq(0).all())
        t=self.table("04_twins").query("task=='route' and view=='graphic'").set_index("model")
        self.assertEqual(t.same_page.to_dict(),{"pplx06":86,"nemotron4":87})
        t=self.table("05_grades").set_index("model")
        self.assertEqual(t.changed.to_dict(),{"pplx06":370,"nemotron4":460})
        self.assertTrue(t.lower_grade.eq(113).all())

    def test_pixel_results(self):
        t=self.table("pixel_contrasts").query("metric=='adj' and domain=='all'").set_index("model")
        self.assertEqual(t.n.to_dict(),{"pplx06":159,"nemotron4":168})
        self.assertTrue(t.lo.gt(0).all())
        t=self.table("substitution").set_index("model")
        self.assertEqual(t.top5_larger.to_dict(),{"pplx06":155,"nemotron4":164})
        self.assertTrue(t.coverage_mse_reduction.lt(0).all())
        np.testing.assert_allclose(t.loc[["pplx06","nemotron4"],"substitution_mse_reduction"],
                                   [.268,.072],atol=.0005)

if __name__=="__main__":
    unittest.main()
