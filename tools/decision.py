"""How scores become an answer. App/Sources/Classifier.swift mirrors this file;
the fixtures written by build_model.py keep the two in step."""
import numpy as np


class Hierarchy:
    def __init__(self, labels):
        self.depth = np.array([l["depth"] for l in labels])
        pairs = [(i, a) for i, l in enumerate(labels) for a in l["ancestors"]]
        self.child, self.parent = np.array(pairs).T
        self.lineage = [set(l["ancestors"]) | {i} for i, l in enumerate(labels)]

    def mass(self, cosines, scale):
        """Probability that the thing is each label *or any more specific kind of it*."""
        z = cosines * scale
        p = np.exp(z - z.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        out = p.copy()
        for row, src in zip(np.atleast_2d(out), np.atleast_2d(p)):
            np.add.at(row, self.parent, src[self.child])
        return out

    def choose(self, mass, threshold):
        """The most specific label whose mass clears the threshold, or None."""
        ok = np.flatnonzero(mass >= threshold)
        if not len(ok):
            return None
        return int(ok[np.lexsort((-mass[ok], -self.depth[ok]))[0]])
