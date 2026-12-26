"""Run from the repository root with python -m unittest discover -s tests."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from temp import pipeline_v11 as pipeline
from temp.verifier import apply_decisions


class GuardTest(unittest.TestCase):
    def decode(self, gap, scores=(0.9, 0.9), drop=0.30, votes=3, guard=0.70,
               leading_fp=False, **kwargs):
        p = np.full(200, 0.1)
        p[50:70], p[70+gap:90+gap] = scores
        d = dict(ref=np.zeros((5, 3, 200)), dur=2.0, short=False)
        events = [dict(onset=0.5, offset=0.7),
                  dict(onset=(70+gap)/100, offset=(90+gap)/100)]
        span = [dict(onset=0.5, offset=events[-1]["offset"])]
        voters = [span] * votes + [events] * (5-votes)
        if leading_fp:
            # A weak, unsupported event is filtered before the verifier sees the pair.
            events = [dict(onset=0.1, offset=0.2)] + events
        fp, pca, verifier = Mock(), Mock(), Mock()
        fp.predict_proba.side_effect = lambda x: np.tile([1., 0.], (len(x), 1))
        verifier.predict_proba.side_effect = lambda x: np.tile([1-drop, drop], (len(x), 1))
        pca.transform.side_effect = lambda x: x
        rows = lambda data, i, ev: [([0.], [0.]) for _ in ev]
        data = dict(L=[0], P=[0], E=[0])
        with patch.object(pipeline, "base_prob", return_value=p), \
             patch.object(pipeline.v6, "to_events", return_value=events), \
             patch.object(pipeline, "refiner_events", side_effect=voters), \
             patch.object(pipeline.fpf, "features", return_value=[0.]), \
             patch.object(pipeline.vf, "event_rows", side_effect=rows), \
             patch.object(pipeline.vf, "pair_rows", return_value=[]), \
             patch.multiple(pipeline, VDROP=0.25, FPTHR=0.20, P1_VOTES=None, V3=None,
                            VR=None, V5=None, SEBB_DROP=None, LONG_DICE=None):
            return pipeline.final_events(d, data, 0, 0.7, (fp, pca, pca, verifier, None),
                                         {}, no_gate=True, guard=guard, **kwargs)

    def test_opt_in_and_boundaries(self):
        restored = [(0.5, 0.7), (0.84, 1.04)]
        self.assertEqual(self.decode(14), [])
        self.assertEqual(self.decode(14, restore_guarded=True), restored)
        self.assertEqual(self.decode(14, leading_fp=True, restore_guarded=True), restored)
        self.assertEqual(self.decode(14, votes=2, restore_guarded=True), restored)
        self.assertEqual(self.decode(13, restore_guarded=True), [(0.5, 1.03)])
        for drop in (0.025, 0.25):
            self.assertEqual(self.decode(14, drop=drop, restore_guarded=True), [(0.5, 1.04)])

    def test_mixed_confidence(self):
        self.assertEqual(self.decode(14, (0.9, 0.5), restore_guarded=True), [(0.5, 0.7)])
        self.assertEqual(self.decode(14, (0.5, 0.5), restore_guarded=True), [])
        self.assertEqual(self.decode(14, guard=None, restore_guarded=True), [])

    def test_pair_chain_takes_precedence(self):
        base = [[(0, 1), (2, 3), (4, 5)], [(0, 1)]]
        drop = {(0, 1), (0, 2), (1, 0)}
        fallback = {k: [(0, 0.5)] for k in drop}
        self.assertEqual(apply_decisions(base, drop, {(0, 0), (0, 1)}, fallback=fallback),
                         [[(0, 5)], [(0, 0.5)]])


if __name__ == "__main__":
    unittest.main()
